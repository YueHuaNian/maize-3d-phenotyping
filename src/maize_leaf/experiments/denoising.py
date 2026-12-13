"""Shared reconstruction and evaluation for the two denoising experiments."""

from concurrent.futures import ProcessPoolExecutor
import time

import numpy as np
from scipy.spatial import cKDTree

from maize_leaf.quality import surface_support_diagnostics
from maize_leaf.surface import fit_leaf


def f1_mcc(tp, fp, tn, fn):
    """由混淆计数计算去噪的 F1 和 MCC 指标。"""
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
    denom = float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / np.sqrt(denom) if denom > 0 else 0.0
    return prec, rec, f1, float(mcc)


def fit_filtered_leaf(points, stem, normals, prior, cfg, leaf_id):
    """Reuse the experiment's filtered points across all geometry candidates."""
    result = fit_leaf(
        points, stem, normals=normals, prior=prior, cfg=cfg, leaf_id=leaf_id,
        _geometry_cache={"clean": (points, normals)},
    )
    return result, points


def _surface_tree(model):
    sv, _ = model.mesh_grid(220, 61)
    return cKDTree(model.evaluate(sv))


def evaluate_perturbed(label, res, clean_pts, ref_len, ref_wid, ref_area):
    model = res["model"]
    d_to_surf = _surface_tree(model).query(clean_pts)[0]
    return (
        label, True,
        float(np.quantile(d_to_surf, 0.95)),
        float(np.sqrt(np.mean(d_to_surf ** 2))),
        surface_support_diagnostics(model, clean_pts)["mean"],
        100.0 * abs(res["traits"]["completed_length"] - ref_len) / max(ref_len, 1e-9),
        100.0 * abs(res["traits"]["max_width"] - ref_wid) / max(ref_wid, 1e-9),
        100.0 * abs(res["traits"]["surface_area"] - ref_area) / max(ref_area, 1e-9),
        None,
    )


def scan_metrics(model, raw_pts, clean_ref):
    tree = _surface_tree(model)
    d_raw = tree.query(raw_pts)[0]
    d_clean = tree.query(clean_ref)[0]
    return (
        float(np.quantile(d_raw, 0.95)),
        float(np.quantile(d_clean, 0.95)),
        float(np.median(d_clean)),
        surface_support_diagnostics(model, clean_ref)["mean"],
    )


def _medians(rows, start, fields):
    return {
        field: float(np.median([r[i] for r in rows])) if rows else None
        for i, field in enumerate(fields, start)
    }


def summarize_perturbed(results):
    ok = [r for r in results if r[1]]
    fields = (
        "med_clean_p95", "med_clean_rmse", "med_support_mean",
        "med_length_err_pct", "med_width_err_pct", "med_area_err_pct",
    )
    return {
        "n_leaves": len(results),
        "passed": len(ok),
        "failed": len(results) - len(ok),
        **_medians(ok, 2, fields),
        "p95_area_err_pct": float(np.quantile([r[7] for r in ok], 0.95)) if ok else None,
    }


def summarize_scans(results, *, include_cluster_stats=False):
    ok = [r for r in results if r[3]]
    errors = [f"{r[1]}_L{r[2]}: {r[-1]}" for r in results if not r[3]]
    fields = [
        "med_raw_p95", "med_clean_p95", "med_clean_median",
        "med_support_clean", "med_obs_length",
    ]
    if include_cluster_stats:
        fields.append("med_comp_length")
    fields.extend(("med_max_width", "med_surface_area"))
    summary = {
        "n_leaves": len(results),
        "passed": len(ok),
        "failed": len(errors),
        "failed_details": errors[:5],
        **_medians(ok, 4, fields),
    }
    if include_cluster_stats:
        summary["total_kept_points"] = int(sum(r[12] for r in ok))
    return summary


def representative_leaves(leaves, size):
    """Select one largest leaf per plant, keeping the first leaf in a tie."""
    by_plant = {}
    for leaf in leaves:
        by_plant.setdefault(leaf["plant"], []).append(leaf)
    return [max(by_plant[plant], key=size) for plant in sorted(by_plant)]


def run_perturbed(ref_jobs, noisy_inputs, candidates, fields, fit_reference, evaluate, workers, *, label_width):
    """Fit each reference once and reuse its traits for every candidate."""
    start = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        refs = dict(pool.map(fit_reference, ref_jobs))
    print(f"  Computed {len(refs)} clean reference fits in {time.time() - start:.1f}s", flush=True)

    inputs = []
    for key, clean, _, stem, leaf_id, prior, cfg in ref_jobs:
        ref = refs[key]
        inputs.append((
            *noisy_inputs[key], stem, leaf_id, clean,
            ref["length"], ref["max_width"], ref["area"], prior, cfg,
        ))

    summary = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for candidate in candidates:
            start = time.time()
            jobs = [(*candidate, *args) for args in inputs]
            results = list(pool.map(evaluate, jobs))
            rec = dict(zip(fields, candidate, strict=True))
            rec.update(summarize_perturbed(results))
            rec["elapsed_s"] = round(time.time() - start, 2)
            summary.append(rec)
            print(
                f"  [L3A] {rec['label']:{label_width}s}: pass={rec['passed']:2d}/{rec['n_leaves']}, "
                f"rmse={rec['med_clean_rmse']:.5f}, p95={rec['med_clean_p95']:.5f}, "
                f"supp={rec['med_support_mean']:.5f}, "
                f"len={rec['med_length_err_pct']:.2f}%, wid={rec['med_width_err_pct']:.2f}%, "
                f"area={rec['med_area_err_pct']:.2f}% (p95={rec['p95_area_err_pct']:.2f}%) [{rec['elapsed_s']}s]",
                flush=True,
            )
    return summary


def run_scans(inputs, finalists, fields, evaluate, workers, *, include_cluster_stats=False):
    """Audit the finalists and retain per-leaf comparisons for clustering."""
    summary = []
    per_leaf_map = {}
    label_width, length_name = (28, "obsL") if include_cluster_stats else (20, "len")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for candidate in finalists:
            start = time.time()
            jobs = [(*candidate, *args) for args in inputs]
            results = list(pool.map(evaluate, jobs))
            rec = dict(zip(fields, candidate, strict=True))
            if include_cluster_stats:
                per_leaf_map[rec["label"]] = {(r[1], r[2]): r for r in results if r[3]}
            rec.update(summarize_scans(results, include_cluster_stats=include_cluster_stats))
            rec["elapsed_s"] = round(time.time() - start, 2)
            summary.append(rec)
            print(
                f"  [L3B 90-leaf] {rec['label']:{label_width}s}: pass={rec['passed']:2d}/90, "
                f"raw_p95={rec['med_raw_p95']:.6f}, clean_p95={rec['med_clean_p95']:.6f}, "
                f"supp={rec['med_support_clean']:.6f}, {length_name}={rec['med_obs_length']:.5f}, "
                f"area={rec['med_surface_area']:.6f} [{rec['elapsed_s']}s]",
                flush=True,
            )
    return summary, per_leaf_map
