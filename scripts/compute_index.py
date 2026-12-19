"""按同批表型和叶姿类别计算株型指数 I_A、叶形指数 I_L 和综合排名。

--run-dir 指向包含 traits/ 与 classes/ 的批次目录，结果写入 index/。
可用 --phenotypes-dir 和 --classification-csv 指定另外保存的输入表。
只有独立分类表时固定标签做扰动检验。有模型报告时还会重新判类。
按株重拟合 LDA 需要通过 --manual-labels 提供原训练标签。

先看 plant_ideotype_index.csv 的分项和排名，再用 leaf_review.csv 定位单叶。
index_report.json 保存参数和验证结果，index_analysis.html 可离线查看。

示例
    python scripts/compute_index.py --run-dir outputs/run_a
    python scripts/compute_index.py --run-dir outputs/run_a --n-trials 200 --n-boot 500
"""
from __future__ import annotations

import argparse
from html import escape
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.pycache_prefix = str(ROOT / ".cache" / "python")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / ".vendor")]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import numpy as np
import scipy

from maize_leaf.batch import check_digest, classification_metadata, hash_files, stage_path, traits_metadata
from maize_leaf.classification import CLASS_NAMES, PRIMARY_FEATURES
from maize_leaf.pose_validation import reclassifiers
from maize_leaf.io import read_csv, sha256_file, write_csv
from maize_leaf.ideotype import (
    DEFAULT_ALPHA,
    DEFAULT_ARCH_TARGETS,
    DEFAULT_ARCH_WEIGHTS,
    DEFAULT_LEAF_TARGETS,
    DEFAULT_LEAF_WEIGHTS,
    INDEX_SCHEMA_VERSION,
    compute_leaf_ideotype_scores,
    compute_plant_ideotype_scores,
    run_bootstrap_validation,
    run_monotonicity_validation,
    run_perturbation_validation,
    run_sensitivity_validation,
)


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    """按固定字段顺序写出 CSV。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(path, rows, fieldnames, encoding="utf-8", extrasaction="ignore")


CLASS_FIELDS = ("cluster_lda", "lopo_switched", "lda_lopo_switched", "classifier_disagreement",
                "classification_review_required", "ambiguous_r080", "endpoint_sensitive")


def load_joined_inputs(phenotypes_dir: Path, classification_csv: Path):
    """按植株和叶号逐一对齐表型与分类，检查来源、行键和所选类别。"""
    leaf_traits_path = phenotypes_dir / "leaf_traits.csv"
    plant_traits_path = phenotypes_dir / "plant_traits.csv"
    envelopes_path = phenotypes_dir / "plant_envelopes.csv"
    for p in (leaf_traits_path, plant_traits_path, envelopes_path, classification_csv):
        if not p.is_file():
            raise FileNotFoundError(f"Required input file not found: {p}")

    meta = traits_metadata(leaf_traits_path)
    report = classification_metadata(classification_csv)
    check_digest(report.get("traits_sha256"), sha256_file(leaf_traits_path), "traits and classification")
    if report.get("models_sha256") and meta.get("models_sha256"):
        check_digest(report["models_sha256"], meta["models_sha256"], "models and traits")
    leaf_traits = read_csv(leaf_traits_path)
    plant_traits = read_csv(plant_traits_path)
    envelopes = read_csv(envelopes_path)
    cls_rows = read_csv(classification_csv)

    if not leaf_traits or not plant_traits:
        raise ValueError("Leaf and plant trait tables must contain data")
    plant_ids = {r["plant_id"] for r in plant_traits}
    if len(plant_ids) != len(plant_traits):
        raise ValueError("Duplicate plant_id in plant_traits.csv")
    if {r["plant_id"] for r in envelopes} != plant_ids:
        raise ValueError("Plant IDs in plant_envelopes.csv and plant_traits.csv do not match")
    if {r["plant_id"] for r in leaf_traits} != plant_ids:
        raise ValueError("Plant IDs in leaf_traits.csv and plant_traits.csv do not match")

    cls_map = {}
    for r in cls_rows:
        key = (str(r["plant_id"]).strip(), int(r["leaf_id"]))
        if key in cls_map:
            raise ValueError(f"Duplicate classification key: {key}")
        cls_map[key] = r

    joined_leaves = []
    seen = set()
    for r in leaf_traits:
        key = (str(r["plant_id"]).strip(), int(r["leaf_id"]))
        if key in seen:
            raise ValueError(f"Duplicate leaf trait key: {key}")
        seen.add(key)
        if key not in cls_map:
            raise ValueError(f"Missing classification record for leaf {key}")
        merged = dict(r)
        crec = cls_map[key]
        merged["cluster_kmeans"] = crec.get("cluster_kmeans", "").strip()
        if merged["cluster_kmeans"] not in CLASS_NAMES:
            raise ValueError(f"Unknown cluster_kmeans for leaf {key}: {merged['cluster_kmeans']!r}")
        merged["relative_height"] = r.get("stem_rel_height") or r.get("norm_base_height") or crec.get("relative_height")
        for name in PRIMARY_FEATURES:
            if (crec.get(name) and merged.get(name)
                    and not np.isclose(float(crec[name]), float(merged[name]), rtol=1e-8, atol=1e-10)):
                raise ValueError(f"Batch mismatch for {name} on leaf {key}")
        if not merged.get("far_dz_norm") and crec.get("far_dz_norm"):
            merged["far_dz_norm"] = crec["far_dz_norm"]
        merged.update({name: crec.get(name) for name in CLASS_FIELDS})
        method = crec.get("pose_method") or "kmeans"
        if method not in ("kmeans", "lda") or method != report.get("pose_method", method):
            raise ValueError(f"Inconsistent pose method for leaf {key}")
        selected = merged[f"cluster_{method}"]
        if selected not in CLASS_NAMES or (report and crec.get("pose_class", selected) != selected):
            raise ValueError(f"Inconsistent pose class for leaf {key}")
        merged.update(pose_method=method, pose_class=selected)
        joined_leaves.append(merged)
    if set(cls_map) - seen:
        raise ValueError(f"Unexpected classification keys: {sorted(set(cls_map) - seen)[:3]}")
    if len({row["pose_method"] for row in joined_leaves}) != 1:
        raise ValueError("Mixed pose methods in classification table")

    hashes = {
        "leaf_traits.csv": sha256_file(leaf_traits_path),
        "plant_traits.csv": sha256_file(plant_traits_path),
        "plant_envelopes.csv": sha256_file(envelopes_path),
        "leaf_classifications.csv": sha256_file(classification_csv),
    }
    return plant_traits, envelopes, joined_leaves, hashes


def annotate_review(leaf_rows, leaf_scores, plant_scores, pert, boot):
    """表格与查看器默认展示冻结参数、扰动后重新判类的结果。"""
    scenarios = pert["rank_scenarios"]
    mode = "reclassify" if "reclassify" in scenarios else "fixed"
    omitted = boot["leave_one_leaf_out"]["most_influential_leaf"]
    rates = {name: {(r["plant_id"], r["leaf_id"]): r["rate"] for r in data["leaf_switch_rates"]}
             for name, data in scenarios.items() if name != "fixed"}
    for raw, leaf in zip(leaf_rows, leaf_scores, strict=True):
        leaf.update({k: raw.get(k) for k in (*CLASS_FIELDS, "pose_method", "midrib_gap_fraction",
                                              "support_far_area_fraction")})
        key = leaf["plant_id"], leaf["leaf_id"]
        leaf["class_switch_rate"] = rates.get("reclassify", {}).get(key)
        leaf["refit_switch_rate"] = rates.get("refit", {}).get(key)
        reasons = [label for flag, label in (
            ("midrib_review_required", "中脉缺口"), ("support_review_required", "叶面支撑"),
            ("classifier_disagreement", "两法分歧"), ("lopo_switched", "K-means 留株换类"),
            ("lda_lopo_switched", "LDA 留株换类"), ("ambiguous_r080", "原型距离接近"),
            ("endpoint_sensitive", "端点阈值敏感"),
        ) if str(leaf.get(flag)).lower() in ("1", "true", "yes")]
        if leaf["class_switch_rate"]:
            reasons.append("测量扰动换类")
        if leaf["refit_switch_rate"]:
            reasons.append("重拟合换类")
        leaf["review_reasons"] = "、".join(reasons)
        leaf["review_required"] = bool(reasons)
    for plant in plant_scores:
        pid = plant["plant_id"]
        plant.update(scenarios[mode]["plants"][pid])
        plant["pose_method"] = leaf_rows[0]["pose_method"]
        influence = omitted.get(pid, {})
        plant.update(rank_scenario=mode, most_influential_leaf=influence.get("leaf_id"),
                     score_delta_without_leaf=influence.get("score_delta"),
                     rank_without_leaf=influence.get("rank_without_leaf"))
    return mode


def write_analysis_html(out_path: Path, plant_scores: list[dict], report: dict) -> None:
    """生成可离线打开的整株排名和四项验证汇总网页。"""
    n_plants, n_leaves = report["n_plants"], report["n_leaves"]
    alpha = report["parameters"]["alpha"]
    sorted_plants = sorted(plant_scores, key=lambda r: r["rank"])
    rows_html = []
    for r in sorted_plants:
        gap_count = r["midrib_review_leaf_count"] if r["midrib_review_leaf_count"] is not None else "未测"
        influence = (f"叶 {r['most_influential_leaf']}（{r['score_delta_without_leaf']:+.2f} 分）"
                     if r.get("most_influential_leaf") is not None else "—")
        rows_html.append(
            f"<tr><td>#{r['rank']}</td><td><b>{escape(r['plant_id'])}</b></td><td>{r['leaf_count']}</td>"
            f"<td><b>{r['composite_index_i']:.2f}</b></td>"
            f"<td>{r['arch_index_ia']:.2f}</td><td>{r['leaf_index_il']:.2f}</td>"
            f"<td>{100*r['s_envelope']:.1f}</td><td>{100*r['s_light']:.1f}</td><td>{100*r['s_composition']:.1f}</td>"
            f"<td>{100*r['mean_s_angle']:.1f} / {100*r['mean_s_proj']:.1f} / {100*r['mean_s_entropy']:.1f} / {100*r['mean_s_far_dz']:.1f}</td>"
            f"<td>{r['support_review_leaf_count']} / {gap_count}</td>"
            f"<td>{r['rank_p025']}–{r['rank_p975']}</td><td>{r['top3_frequency']:.1%}</td>"
            f"<td>{r['top1_frequency']:.1%}</td><td>{influence}</td></tr>"
        )

    mono = report["validations"]["monotonicity"]
    pert = report["validations"]["perturbation"]
    boot = report["validations"]["bootstrap"]
    sens = report["validations"]["sensitivity"]
    modes = {"fixed": "固定标签", "reclassify": "固定模型重新判类", "refit": "重拟合后判类"}
    mode_rows = "".join(
        f"<tr><td>{modes[mode]}</td><td>{result['spearman_i_median']:.4f}</td>"
        f"<td>{result['switched_leaves_median']:g}</td><td>{result['winner_retention']:.1%}</td>"
        f"<td>{result['top3_set_retention']:.1%}</td></tr>"
        for mode, result in pert["rank_scenarios"].items()
    )

    alpha_rows = "".join(
        f"<tr><td>{a['alpha']:.2f}</td><td>{a['spearman_vs_primary']:.3f}</td>"
        f"<td>{a['kendall_vs_primary']:.3f}</td><td>{a['top3_overlap']:.2f}</td>"
        f"<td>{a['bottom3_overlap']:.2f}</td><td>{a['mean_i']:.2f} ± {a['std_i']:.2f}</td></tr>"
        for a in sens["alpha_sweep"]
    )
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>玉米株型符合度与排名稳定性</title>
<style>
body{{margin:0;background:#f4f7f5;color:#17352b;font:14px/1.6 system-ui,'Microsoft YaHei',sans-serif}}
header{{background:#123f33;color:#fff;padding:20px 26px}}
h1{{margin:0;font-size:22px}}h2{{font-size:16px;margin:0 0 10px}}
main{{max-width:1180px;margin:auto;padding:22px}}
.card{{background:#fff;border:1px solid #d9e4de;border-radius:12px;padding:18px;margin-bottom:18px;overflow-x:auto}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin-bottom:14px}}
.metric{{background:#f7faf8;border:1px solid #e1ebe5;border-radius:10px;padding:12px}}
.metric b{{display:block;font-size:20px;color:#14523d}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
th,td{{padding:9px 10px;border-bottom:1px solid #e5ece8;text-align:left}}
th{{background:#f6faf7;font-size:13px;white-space:nowrap}}
@media(max-width:650px){{main{{padding:12px}}header{{padding:16px}}h1{{font-size:18px}}.card{{padding:12px}}}}
.note{{font-size:12px;color:#556b60}}
</style></head><body>
<header>
<h1>玉米理想株型结构符合度指数（I_A / I_L / I）与四项方法学检验</h1>
<div>叶姿分类 {report['pose_method'].upper()} · {n_plants} 株 / {n_leaves} 片叶 · 株型权重 α = {alpha:g}</div>
</header>
<main>
<div class="grid">
<div class="metric"><span>综合指数 I 中位数 (范围)</span><b>{report['summary']['composite_i_median']:.2f} ({report['summary']['composite_i_min']:.1f}–{report['summary']['composite_i_max']:.1f})</b></div>
<div class="metric"><span>1. 单调性检验</span><b>{'全部通过' if mono['passed'] else '未通过'} ({mono['n_steps']} 步)</b></div>
<div class="metric"><span>2. 固定标签扰动 ({pert['n_trials']} 次)</span><b>ρ = {pert['monte_carlo']['spearman_i_median']:.3f} (min {pert['monte_carlo']['spearman_i_min']:.3f})</b></div>
<div class="metric"><span>3. 株内叶片 Bootstrap</span><b>ρ = {boot['within_plant_leaf_bootstrap']['spearman_i_median']:.3f} (LOLO min {boot['leave_one_leaf_out']['spearman_i_min']:.3f})</b></div>
<div class="metric"><span>4. Dirichlet 权重扰动</span><b>ρ = {sens['dirichlet_random_weights']['spearman_i_median']:.3f} (min {sens['dirichlet_random_weights']['spearman_i_min']:.3f})</b></div>
</div>
<div class="card">
<h2>测量误差会改变哪些名次？</h2>
<table><tr><th>判类方式</th><th>排名 ρ 中位数</th><th>换类叶数中位数</th><th>第一名保留率</th><th>前三名成员不变</th></tr>
{mode_rows}</table>
<p class="note">各行共用 {pert['n_trials']} 组扰动。下表按“{modes[report['rank_scenario']]}”列出名次的 2.5% 与 97.5% 分位数和入围频率。复核清单按扰动换类频率排序，共 <a href="leaf_review.csv">{report['n_review']} 片叶</a>。</p>
</div>
<div class="card">
<h2>{n_plants} 株排名与分项符合度（0–100）</h2>
<table>
<tr><th>排名</th><th>植株</th><th>叶数</th><th>综合 I</th><th>构型 I_A</th><th>叶形 I_L</th><th>包络</th><th>受光</th><th>类别比例</th><th>单叶四分项 (θ/P/H/Δz)</th><th>叶面 / 中脉待查</th><th>名次区间</th><th>进入前三</th><th>排名第一</th><th>移除后影响最大的叶片</th></tr>
{''.join(rows_html)}
</table>
<p class="note">I = {alpha:g} I_A + {1 - alpha:g} I_L。每片叶按着生高度匹配参考值，表中依次列出茎叶角、相对投影面积、俯仰熵和归一化远端高差的株内平均符合度。逐叶留一时固定包络和受光，括号内为去掉该叶后综合分的变化。</p>
</div>
<div class="card">
<h2>主权重 α 敏感性扫描</h2>
<table>
<tr><th>α (I_A 权重)</th><th>Spearman ρ</th><th>Kendall τ</th><th>Top-3 重合</th><th>Bottom-3 重合</th><th>I 均值 ± 标准差</th></tr>
{alpha_rows}
</table>
</div>
<div class="card">
<h2>改变叶片权重与样本后，排名有多稳定？</h2>
<ul>
<li>按面积加权后，综合排名的 Spearman ρ 为 {pert['structural_comparisons']['aggregation_area']['spearman_i']:.3f}，最大分值差为 {pert['structural_comparisons']['aggregation_area']['max_abs_diff_i']:.2f}。</li>
<li>按质量加权后，综合排名的 Spearman ρ 为 {pert['structural_comparisons']['aggregation_quality']['spearman_i']:.3f}，最大分值差为 {pert['structural_comparisons']['aggregation_quality']['max_abs_diff_i']:.2f}。</li>
<li>仅剔除叶面支撑待查的 {pert['structural_comparisons']['exclude_support_review_leaves']['excluded_leaves']} 片叶后，综合排名的 Spearman ρ 为 {pert['structural_comparisons']['exclude_support_review_leaves']['spearman_i']:.3f}，最大分值差为 {pert['structural_comparisons']['exclude_support_review_leaves']['max_abs_diff_i']:.2f}。</li>
<li>以 {n_plants} 株为样本进行 {boot['n_boot']} 次植株级重抽样，综合指数均值的 95% 置信区间为 [{boot['plant_level_bootstrap']['mean_i_ci95'][0]:.2f}, {boot['plant_level_bootstrap']['mean_i_ci95'][1]:.2f}]，中位数的 95% 置信区间为 [{boot['plant_level_bootstrap']['median_i_ci95'][0]:.2f}, {boot['plant_level_bootstrap']['median_i_ci95'][1]:.2f}]。</li>
</ul>
</div>
</main></body></html>"""
    out_path.write_text(html, encoding="utf-8")


def main():
    """命令行入口：执行指数计算、四项检验并落盘结果。"""
    t0 = time.perf_counter()
    p = argparse.ArgumentParser(description="Compute five-factor linked ideotype conformity indices (I_A, I_L, I) and 4 validations")
    p.add_argument("--run-dir", type=Path, help="批次目录，读取 traits 和 classes，写入 index")
    p.add_argument("--phenotypes-dir", type=Path)
    p.add_argument("--classification-csv", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--manual-labels", type=Path, help="提供原训练标签时，附加 LDA 按折重拟合试验")
    p.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    p.add_argument("--n-trials", type=int, default=200, help="Monte Carlo perturbation trials")
    p.add_argument("--n-boot", type=int, default=500, help="Bootstrap resamples")
    p.add_argument("--n-dirichlet", type=int, default=100, help="Random Dirichlet weight draws")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--save-snapshot", type=Path, help="Optional validation snapshot JSON path (e.g. docs/validation/ideotype_index_2026-11-26.json)")
    args = p.parse_args()
    legacy = ROOT / "outputs"
    args.phenotypes_dir = stage_path(args.run_dir, args.phenotypes_dir, "traits", legacy / "phenotypes_v2")
    args.classification_csv = stage_path(args.run_dir, args.classification_csv, "classes/leaf_classifications.csv",
                                         legacy / "classification_v2/leaf_classifications.csv")
    args.output = stage_path(args.run_dir, args.output, "index", legacy / "index_v2")
    if min(args.n_trials, args.n_boot, args.n_dirichlet) < 1:
        p.error("--n-trials, --n-boot and --n-dirichlet must be positive")

    plant_rows, env_rows, leaf_rows, input_hashes = load_joined_inputs(args.phenotypes_dir, args.classification_csv)
    cls_report = classification_metadata(args.classification_csv)
    predictors = reclassifiers(cls_report, leaf_rows, args.manual_labels)

    leaf_scores = compute_leaf_ideotype_scores(leaf_rows, leaf_targets=DEFAULT_LEAF_TARGETS, leaf_weights=DEFAULT_LEAF_WEIGHTS)
    plant_scores = compute_plant_ideotype_scores(
        plant_rows, env_rows, leaf_scores,
        arch_targets=DEFAULT_ARCH_TARGETS, arch_weights=DEFAULT_ARCH_WEIGHTS,
        alpha=args.alpha, aggregation="equal",
    )

    mono = run_monotonicity_validation(
        leaf_targets=DEFAULT_LEAF_TARGETS, arch_targets=DEFAULT_ARCH_TARGETS,
        leaf_weights=DEFAULT_LEAF_WEIGHTS, arch_weights=DEFAULT_ARCH_WEIGHTS, alpha=args.alpha,
    )
    pert = run_perturbation_validation(
        plant_rows, env_rows, leaf_rows,
        leaf_targets=DEFAULT_LEAF_TARGETS, arch_targets=DEFAULT_ARCH_TARGETS,
        leaf_weights=DEFAULT_LEAF_WEIGHTS, arch_weights=DEFAULT_ARCH_WEIGHTS,
        alpha=args.alpha, n_trials=args.n_trials, seed=args.seed, reclassifiers=predictors,
    )
    boot = run_bootstrap_validation(
        plant_rows, env_rows, leaf_rows,
        leaf_targets=DEFAULT_LEAF_TARGETS, arch_targets=DEFAULT_ARCH_TARGETS,
        leaf_weights=DEFAULT_LEAF_WEIGHTS, arch_weights=DEFAULT_ARCH_WEIGHTS,
        alpha=args.alpha, n_boot=args.n_boot, seed=args.seed,
    )
    sens = run_sensitivity_validation(
        plant_rows, env_rows, leaf_rows,
        leaf_targets=DEFAULT_LEAF_TARGETS, arch_targets=DEFAULT_ARCH_TARGETS,
        leaf_weights=DEFAULT_LEAF_WEIGHTS, arch_weights=DEFAULT_ARCH_WEIGHTS,
        alpha=args.alpha, n_dirichlet=args.n_dirichlet, seed=args.seed,
    )

    rank_mode = annotate_review(leaf_rows, leaf_scores, plant_scores, pert, boot)
    args.output.mkdir(parents=True, exist_ok=True)
    leaf_fields = [
        "plant_id", "leaf_id", "cluster_kmeans", "relative_height",
        "stem_leaf_angle_deg", "rel_projected_area", "pitch_entropy_b12",
        "far_end_height_diff", "observed_length", "far_dz_norm",
        "theta_target_deg", "proj_target", "entropy_target", "far_dz_norm_target",
        "s_angle", "s_proj", "s_entropy", "s_far_dz", "leaf_index_il",
        "surface_area", "quality_weight", "support_review_required",
        "support_far_area_fraction", "midrib_gap_fraction", "midrib_review_required",
        "pose_method", "pose_class", *CLASS_FIELDS,
        "class_switch_rate", "refit_switch_rate", "review_required", "review_reasons",
    ]
    plant_fields = [
        "rank", "plant_id", "leaf_count", "support_review_leaf_count",
        "composite_index_i", "arch_index_ia", "leaf_index_il",
        "leaf_index_il_equal", "leaf_index_il_area", "leaf_index_il_quality",
        "s_envelope", "s_light", "s_composition",
        "envelope_l1_error", "envelope_valid_bins",
        "light_non_overlap", "light_slant_retention",
        "composition_tv_distance", "frac_convergent", "frac_expanded", "frac_drooping",
        "mean_s_angle", "mean_s_proj", "mean_s_entropy", "mean_s_far_dz",
        "midrib_review_leaf_count", "pose_method", "rank_scenario", "rank_p025", "rank_p975",
        "top1_frequency", "top3_frequency", "most_influential_leaf", "score_delta_without_leaf", "rank_without_leaf",
    ]
    _write_csv(args.output / "leaf_ideotype_index.csv", leaf_scores, leaf_fields)
    review_rows = sorted((r for r in leaf_scores if r["review_required"]),
                         key=lambda r: (-(r["class_switch_rate"] or 0), -(r["refit_switch_rate"] or 0),
                                        r["plant_id"], r["leaf_id"]))
    _write_csv(args.output / "leaf_review.csv", review_rows, [
        "plant_id", "leaf_id", "review_reasons", "pose_method", "pose_class", "cluster_kmeans",
        "cluster_lda", "class_switch_rate", "refit_switch_rate", "midrib_gap_fraction", "support_far_area_fraction",
    ])
    _write_csv(args.output / "plant_ideotype_index.csv", sorted(plant_scores, key=lambda r: r["rank"]), plant_fields)

    i_arr = np.array([r["composite_index_i"] for r in plant_scores], dtype=float)
    ia_arr = np.array([r["arch_index_ia"] for r in plant_scores], dtype=float)
    il_arr = np.array([r["leaf_index_il"] for r in plant_scores], dtype=float)
    leaf_il_arr = np.array([r["leaf_index_il"] for r in leaf_scores], dtype=float)

    report = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "models_sha256": traits_metadata(args.phenotypes_dir / "leaf_traits.csv").get("models_sha256")
                         or cls_report.get("models_sha256"),
        "output_sha256": hash_files(args.output, ("plant_ideotype_index.csv", "leaf_ideotype_index.csv", "leaf_review.csv")),
        "pose_method": leaf_rows[0]["pose_method"], "rank_scenario": rank_mode,
        "n_review": len(review_rows),
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "n_plants": len(plant_scores),
        "n_leaves": len(leaf_scores),
        "seed": int(args.seed),
        "input_paths": {
            "phenotypes_dir": str(args.phenotypes_dir),
            "classification_csv": str(args.classification_csv),
        },
        "input_sha256": input_hashes,
        "source_sha256": {
            "src/maize_leaf/pose_validation.py": sha256_file(ROOT / "src/maize_leaf/pose_validation.py"),
            "src/maize_leaf/classification.py": sha256_file(ROOT / "src/maize_leaf/classification.py"),
            "src/maize_leaf/supervised.py": sha256_file(ROOT / "src/maize_leaf/supervised.py"),
            "src/maize_leaf/ideotype.py": sha256_file(ROOT / "src" / "maize_leaf" / "ideotype.py"),
            "scripts/compute_index.py": sha256_file(ROOT / "scripts" / "compute_index.py"),
        },
        "parameters": {
            "alpha": float(args.alpha),
            "leaf_aggregation": "equal",
            "leaf_targets": DEFAULT_LEAF_TARGETS,
            "leaf_weights": DEFAULT_LEAF_WEIGHTS,
            "arch_targets": DEFAULT_ARCH_TARGETS,
            "arch_weights": DEFAULT_ARCH_WEIGHTS,
        },
        "summary": {
            "composite_i_mean": float(np.mean(i_arr)),
            "composite_i_std": float(np.std(i_arr)),
            "composite_i_median": float(np.median(i_arr)),
            "composite_i_min": float(np.min(i_arr)),
            "composite_i_max": float(np.max(i_arr)),
            "arch_ia_median": float(np.median(ia_arr)),
            "arch_ia_min": float(np.min(ia_arr)),
            "arch_ia_max": float(np.max(ia_arr)),
            "plant_il_median": float(np.median(il_arr)),
            "plant_il_min": float(np.min(il_arr)),
            "plant_il_max": float(np.max(il_arr)),
            "leaf_il_median": float(np.median(leaf_il_arr)),
            "leaf_il_q25": float(np.quantile(leaf_il_arr, 0.25)),
            "leaf_il_q75": float(np.quantile(leaf_il_arr, 0.75)),
            "top3_plants": [r["plant_id"] for r in sorted(plant_scores, key=lambda r: r["rank"])[:3]],
            "bottom3_plants": [r["plant_id"] for r in sorted(plant_scores, key=lambda r: r["rank"])[-3:]],
        },
        "plant_rankings": sorted(plant_scores, key=lambda r: r["rank"]),
        "validations": {
            "monotonicity": mono,
            "perturbation": pert,
            "bootstrap": boot,
            "sensitivity": sens,
        },
        "interpretation_boundaries": [
            "Indices measure conformity to the height-dependent geometric targets and weights recorded in parameters.",
            "far_end_height_diff is normalized by observed_length (far_dz / L_obs) so I_L is invariant to global coordinate scaling.",
            f"Plant-level bootstrap uses {len(plant_scores)} plants with {len(leaf_scores)} leaves nested within them.",
        ],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    (args.output / "index_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_analysis_html(args.output / "index_analysis.html", plant_scores, report)

    if args.save_snapshot:
        # 精简快照（去掉大数组 trajectory/samples）写入验证快照路径
        snap = json.loads(json.dumps(report))
        snap["validations"]["monotonicity"].pop("trajectory", None)
        snap["validations"]["perturbation"]["monte_carlo"].pop("spearman_i_samples", None)
        snap["validations"]["sensitivity"]["dirichlet_random_weights"].pop("spearman_i_samples", None)
        args.save_snapshot.parent.mkdir(parents=True, exist_ok=True)
        args.save_snapshot.write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"DONE {args.output} | plants={len(plant_scores)}, leaves={len(leaf_scores)} | "
        f"I med={report['summary']['composite_i_median']:.2f} ({report['summary']['composite_i_min']:.1f}-{report['summary']['composite_i_max']:.1f}) | "
        f"mono={'PASS' if mono['passed'] else 'FAIL'} | "
        f"pert_rho={pert['monte_carlo']['spearman_i_median']:.3f} | "
        f"leaf_boot_rho={boot['within_plant_leaf_bootstrap']['spearman_i_median']:.3f} | "
        f"dirichlet_rho={sens['dirichlet_random_weights']['spearman_i_median']:.3f} | "
        f"elapsed={report['elapsed_s']:.2f}s"
    )


if __name__ == "__main__":
    main()
