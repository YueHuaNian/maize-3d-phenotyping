"""串联数据发现、逐株拟合、质量检查与结果导出。

Batch modeling pipeline with empirical prior calibration and export."""
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
import json
import numpy as np
import scipy
from .batch import digest, hash_files, model_signature, read_report
from .geometry import fit_stem_centerline
from .io import discover, load_pair, sha256_file, write_csv, write_json, write_obj, write_ply
from .morphology import MaizeShapePrior, calibrate_prior_from_leaves, extract_width_profile, fit_dornbusch_blade
from .surface import COLORS, REGIONS, ModelConfig, fit_leaf, geometry_frame, prepare_geometry
from .viz import ensure_plotly_js, export_index_html, export_leaf_html, export_plant_html, save_static_plot


def _load_plant(name, txt, csv_path):
    plant = load_pair(name, txt, csv_path)
    if not np.any(plant.labels == 0):
        raise ValueError(f"{name}: missing stem points (semantic=0)")
    if not np.any(plant.labels > 0):
        raise ValueError(f"{name}: missing leaf points (semantic>0)")
    return plant


def calibrate_dataset_prior(pairs, *, prepared=None, selected_plant=None, selected_leaf=None, audit=None):
    """按株收集候选。原始点数、支撑覆盖和末端收窄条件只在此筛选一次。"""
    intact_blades = {}
    stages = dict(total=0, point_screen=0, bilateral_complete=0, terminal_screen=0)
    for name, txt, csv_path in pairs:
        plant = _load_plant(name, txt, csv_path)
        stem, _ = fit_stem_centerline(plant.xyz[plant.labels == 0])
        for lid in sorted(int(x) for x in set(plant.labels) if x > 0):
            pts = plant.xyz[plant.labels == lid]
            stages["total"] += 1
            if len(pts) < 800:
                continue
            stages["point_screen"] += 1
            nrm = plant.normals[plant.labels == lid] if plant.normals is not None else None
            cache = {}
            seed = ModelConfig.seed
            pts, _ = prepare_geometry(pts, stem, nrm, cache, seed)
            key = ("geodesic" if ("geodesic", seed) in cache else "initial", seed)
            midrib, l_obs, s_proj, _, _ = cache[key]
            frame = geometry_frame(cache, key)
            if (prepared is not None and selected_plant in (None, name)
                    and selected_leaf in (None, lid)):
                prepared[name, lid] = cache
            _, b_p, _ = frame.evaluate(s_proj)
            lat = np.sum((pts - midrib(s_proj)) * b_p, axis=1)
            prof = extract_width_profile(s_proj, lat, l_obs)
            if len(prof["s"]) != len(prof["bin_counts"]) or np.any(prof["one_sided"]):
                continue
            stages["bilateral_complete"] += 1
            w_max = float(np.quantile(prof["w_obs"], 0.95))
            if w_max <= 0 or np.median(prof["w_obs"][-2:]) / w_max >= .22:
                continue
            stages["terminal_screen"] += 1
            blade = fit_dornbusch_blade(prof["s"], prof["w_obs"], l_obs,
                                        allow_tip_completion=False, regularize=False)
            info = blade.fit_info
            if info["success"] and not info["bounds"] and info["data_rank"] == 5:
                intact_blades.setdefault(name, []).append(blade)
    prior, report = calibrate_prior_from_leaves(intact_blades)
    report["stages"] = stages
    if audit is not None:
        audit.update(report)
    return prior, (report["eligible_leaves"] if report["source"] != "fallback" else 0)


def _dataset_prior(pairs, input_hash, cache_dir, prepared, plant_name, leaf_id, audit=None):
    """缓存共享先验参数。点或实现变化时重算，绝不反序列化可执行对象。"""
    report = {} if audit is None else audit
    path = None
    if cache_dir is not None:
        source = hash_files(Path(__file__).parent, (
            "geometry.py", "io.py", "morphology.py", "surface.py", "pipeline.py"))
        key = digest([input_hash, source, np.__version__, scipy.__version__])
        path = Path(cache_dir) / f"{key}.json"
        try:
            saved = read_report(path)
            if saved and saved["checksum"] == digest([key, saved["prior"], saved["count"], saved["audit"]]):
                report.update(saved["audit"])
                return MaizeShapePrior(**saved["prior"]), saved["count"], "hit"
        except (KeyError, ValueError, TypeError):
            pass  # 损坏或不完整的条目按未命中处理。
    prior, count = calibrate_dataset_prior(pairs, prepared=prepared, selected_plant=plant_name,
                                           selected_leaf=leaf_id, audit=report)
    if path is None:
        return prior, count, "disabled"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"prior": asdict(prior), "count": count, "audit": report,
              "checksum": digest([key, asdict(prior), count, report])}
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        json.dump(record, tmp)
    Path(tmp.name).replace(path)
    return prior, count, "miss"


def export_leaf(folder, plant, leaf_id, result):
    """导出单叶模型、网格、点云与质量记录。"""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    key = f"leaf_{leaf_id:02d}"
    m, v, f, reg = result["model"], result["vertices"], result["faces"], result["regions"]
    result["traits"]["plant"] = plant.name

    write_ply(folder / f"{key}_points.ply", result["points"], colors=plant.rgb[plant.labels == leaf_id])
    write_ply(folder / f"{key}_surface.ply", v, f, COLORS[reg], reg, result["face_regions"], np.full(len(v), leaf_id))
    write_obj(folder / f"{key}_surface.obj", v, f, result["face_regions"], REGIONS, COLORS)
    m.save(folder / f"{key}_model.npz")
    write_json(folder / f"{key}_midrib.json", {"s": result["s"].tolist(), "xyz": result["midrib"].tolist()})
    write_json(folder / f"{key}_blade.json", result["blade"].to_dict())
    write_json(folder / f"{key}_traits.json", result["traits"])
    if "quality" in result:
        write_json(folder / f"{key}_quality.json", result["quality"])

    png = folder / f"{key}_visualization.png"
    save_static_plot(png, result["points"], [result], title=f"Plant {plant.name} / Leaf {leaf_id}")
    export_leaf_html(folder / f"{key}_visualization.html", plant.name, leaf_id, result, png.name)


def export_plant(folder, plant, stem, results):
    """拼接整株结果并导出汇总表及查看页面。"""
    folder = Path(folder)
    verts = np.vstack([r["vertices"] for r in results.values()])
    offsets = np.cumsum([0] + [len(r["vertices"]) for r in results.values()])[:-1]
    faces = np.vstack([r["faces"] + off for r, off in zip(results.values(), offsets)])
    regions = np.concatenate([r["regions"] for r in results.values()])
    freg = np.concatenate([r["face_regions"] for r in results.values()])
    ids = np.concatenate([np.full(len(r["vertices"]), lid) for lid, r in results.items()])

    write_ply(folder / "whole_plant_mesh.ply", verts, faces, COLORS[regions], regions, freg, ids)
    write_obj(folder / "whole_plant_mesh.obj", verts, faces, freg, REGIONS, COLORS)
    write_ply(folder / "stem_centerline.ply", stem)
    save_static_plot(folder / "whole_plant.png", plant.xyz, list(results.values()), stem=stem, title=f"Plant {plant.name}")
    export_plant_html(folder / "whole_plant.html", plant, stem, results)


def run(input_root, output, plant_name=None, leaf_id=None, cfg=None, calibrate_prior=True,
        prior_cache_dir=None):
    """发现输入并逐株重建，导出模型、质量报告与结果索引。"""
    cfg = cfg or ModelConfig()
    out = Path(output)
    all_pairs = discover(input_root)
    pairs = [p for p in all_pairs if not plant_name or p[0] == plant_name]
    if not pairs:
        raise FileNotFoundError(f"No paired TXT/CSV for {plant_name or 'any plant'} under {input_root}")
    if leaf_id is not None and leaf_id <= 0:
        raise ValueError("Leaf IDs must be positive")
    prepared = {}
    use_prior = calibrate_prior and len(all_pairs) > 1
    inputs = [(name, sha256_file(txt), sha256_file(csv)) for name, txt, csv in (all_pairs if use_prior else pairs)]
    input_hash = digest(inputs)
    previous = read_report(out / "model_manifest.json")
    if previous and (previous.get("plant"), previous.get("leaf")) != (plant_name, leaf_id):
        raise ValueError("Reconstruction selection changed. Choose a new output directory.")
    if previous.get("inputs_sha256") != input_hash and any(out.glob("plant_*/leaves/*_model.npz")):
        # 旧批次可能多出整株或单叶。在写入第一片叶之前检查，保留原有可用结果。
        expected = set()
        for name, txt, csv_path in pairs:
            labels = _load_plant(name, txt, csv_path).labels
            for lid in np.unique(labels[labels > 0]):
                if leaf_id is None or leaf_id == lid:
                    expected.add(out / f"plant_{name}/leaves/leaf_{lid:02d}_model.npz")
        if set(out.glob("plant_*/leaves/*_model.npz")) - expected:
            raise ValueError("Output contains other leaves. Choose a new output directory.")
    prior_audit = {}
    if use_prior:
        prior, n_cal, cache_status = _dataset_prior(all_pairs, input_hash, prior_cache_dir, prepared,
                                                    plant_name, leaf_id, audit=prior_audit)
    else:
        prior_audit.update(source="fallback", reason="disabled" if not calibrate_prior else "single_plant")
        prior, n_cal, cache_status = MaizeShapePrior(), 0, "skipped"
    manifest = dict(state="running", inputs_sha256=input_hash, config=asdict(cfg),
                    plant=plant_name, leaf=leaf_id, prior_cache=cache_status,
                    prepared_leaves=len(prepared), calibrated_from_intact_leaves=n_cal)
    print(f"Prior cache={cache_status}, reusable geometry={len(prepared)}", flush=True)
    plants, all_traits = [], []

    for name, txt, csv_path in pairs:
        plant = _load_plant(name, txt, csv_path)
        if leaf_id is not None and not np.any(plant.labels == leaf_id):
            raise ValueError(f"{name}: no points for leaf {leaf_id}")
        leaf_ids = [leaf_id] if leaf_id is not None else sorted(int(x) for x in set(plant.labels) if x > 0)
        if not plants:
            out.mkdir(parents=True, exist_ok=True)
            write_json(out / "model_manifest.json", manifest)
            ensure_plotly_js(out)
            write_json(out / "species_prior.json", {"calibrated_from_intact_leaves": n_cal, **asdict(prior), "calibration": prior_audit})
        folder = out / f"plant_{name}"
        folder.mkdir(parents=True, exist_ok=True)

        stem, stem_json = fit_stem_centerline(plant.xyz[plant.labels == 0])
        write_json(folder / "stem_centerline.json", stem_json)

        results = {}
        for lid in leaf_ids:
            print(f"Modeling {name} leaf {lid}", flush=True)
            pts = plant.xyz[plant.labels == lid]
            nrm = plant.normals[plant.labels == lid] if plant.normals is not None else None
            res = fit_leaf(pts, stem, normals=nrm, prior=prior, cfg=cfg, leaf_id=lid,
                           _geometry_cache=prepared.pop((name, lid), None))
            export_leaf(folder / "leaves", plant, lid, res)
            results[lid] = res
            all_traits.append(res["traits"])

        export_plant(folder, plant, stem, results)
        plants.append({"plant": name, "leaf_count": len(results)})

    fields = [
        "plant", "leaf_id", "raw_points", "observed_length", "completed_length",
        "tip_completion_length", "max_width", "xm_rel_pos", "k_lig", "c1", "c2",
        "form_factor_alpha", "surface_area", "observed", "interpolated", "extrapolated",
        "completion_ratio", "base_inclination_deg", "fit_rmse", "tps_gcv_lambda", "tps_edf",
        "parameter_observed_length", "parameter_completed_length", "geometry_method",
        "selection_loss", "selection_runner", "selection_margin", "selection_review_required",
        "orientation_reversed_fraction", "scan_distance_median", "scan_distance_p95", "quality_passed",
        "surface_support_mean", "tps_training_points", "tip_completion_status",
        "width_one_sided_count", "width_review_required", "width_fit_success", "width_fit_bounds",
        "support_far_area_fraction", "support_review_required", "midrib_gap_fraction", "midrib_review_required",
    ]
    rows = ({**{k: t.get(k) for k in fields}, **t["area_fractions"]} for t in all_traits)
    write_csv(out / "traits.csv", rows, fields)

    export_index_html(out / "index.html", plants, all_traits)
    if len(list(out.glob("plant_*/leaves/leaf_*_model.npz"))) != len(all_traits):
        raise ValueError("Output contains stale leaves. Choose a new output directory.")
    manifest.update(state="complete", models_sha256=model_signature(out, check=False),
                    n_plants=len(plants), n_leaves=len(all_traits))
    write_json(out / "model_manifest.json", manifest)
    print(f"DONE {out.resolve()} | plants={len(plants)}, leaves={len(all_traits)}, prior_cal={n_cal}", flush=True)
    return out
