"""阶段 3 按株验证叶姿分类，保留五因素 K-means 基线，可选四因素收缩 LDA。

--manual-labels 接受整批人工标签，按株嵌套交叉验证并保存模型。
--model-report 复用训练报告，支持只有一株的新批次。
--classifier 选择传给评分和查看器的分类，默认 kmeans。
"""
import argparse
from html import escape
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
# 将运行生成的字节码集中到缓存区，源码目录保持整洁。
sys.pycache_prefix = str(ROOT / ".cache" / "python")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / ".vendor")]

import numpy as np
import scipy
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from maize_leaf.classification import (
    ABLATION_MODELS, CLASS_NAMES, DEFAULT_FAR_HEIGHT_DIFF_WEIGHT, DEFAULT_HEIGHT_WEIGHT,
    DEFAULT_POSE_POLICY, PRIMARY_FEATURES, adjusted_rand_index, lopo_validate,
    contextual_predict, feature_matrix, KMeansModel, predict_prototypes,
)
from maize_leaf.batch import read_report, recorded_path, stage_path, traits_metadata
from maize_leaf.supervised import apply_lda, load_labels, metrics, paired_holdout, train_lda
from maize_leaf.io import read_csv, sha256_file, write_csv, write_json
from maize_leaf.viz import ensure_plotly_js

COLORS = ["#1f77b4", "#1b9e77", "#d95f02"]
HEIGHT_DEFINITION = "clip((leaf_base_z - stem_min_z) / (stem_max_z - stem_min_z), 0, 1)"
FAR_HEIGHT_DIFF_DEFINITION = "clip((z_far - z_base) / max(observed_length, 1e-6), -1, 1), dimensionless and coordinate-scale invariant"


def load_traits(path):
    """读取并校验阶段 2 表型 CSV：检查重复键、数值有限性及相对茎高 [0, 1] 边界。"""
    rows = read_csv(path)
    if not rows:
        raise ValueError("Trait table is empty")
    seen = set()
    for row in rows:
        key = (row["plant_id"], int(row["leaf_id"]))
        if key in seen:
            raise ValueError(f"Duplicate plant/leaf key: {key}")
        seen.add(key)
        row["relative_height"] = float(row["stem_rel_height"])
        if "far_dz_norm" not in row or row["far_dz_norm"] in (None, ""):
            obs_len = max(float(row["observed_length"]), 1e-6)
            row["far_dz_norm"] = float(np.clip(float(row["far_end_height_diff"]) / obs_len, -1.0, 1.0))
        else:
            row["far_dz_norm"] = float(row["far_dz_norm"])
        for name in PRIMARY_FEATURES:
            if not np.isfinite(float(row[name])):
                raise ValueError(f"Non-finite {name} for {key}")
        if not 0 <= row["relative_height"] <= 1:
            raise ValueError(f"Relative height outside [0, 1] for {key}")
    return rows


def height_distribution(labels, heights):
    """按相对高度三等分统计各类别占比（纯描述统计：高度已参与聚类，不作独立验证）。"""
    result = {}
    for name, lo, hi in [("lower", 0, 1/3), ("middle", 1/3, 2/3), ("upper", 2/3, 1.000001)]:
        mask = (heights >= lo) & (heights < hi)
        result[name] = {
            "n_leaves": int(mask.sum()),
            **{CLASS_NAMES[c]: float(np.mean(labels[mask] == c)) if mask.any() else None for c in range(3)},
        }
    return result


def make_diagnostics(primary, ablations, sensitivity, rows):
    """生成交互式四联诊断 HTML（PCA 仅用于二维可视化投影，不参与聚类距离计算）。"""
    fig = make_subplots(rows=2, cols=2, subplot_titles=(
        "Weighted feature space (PCA display)", "Cluster centroids (weighted robust scale)",
        "Feature ablation: partition stability", "Height weight sensitivity (not accuracy)",
    ), vertical_spacing=0.18, horizontal_spacing=0.12)
    Z = primary["Z_full"]
    centered = Z - Z.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    pcs = centered @ vt[:2].T
    for c, name in enumerate(CLASS_NAMES):
        mask = primary["full_labels"] == c
        ids = np.flatnonzero(mask)
        hover = [f"{rows[i]['plant_id']} / L{rows[i]['leaf_id']}<br>h={float(rows[i]['relative_height']):.3f}" for i in ids]
        fig.add_trace(go.Scatter(x=pcs[mask, 0], y=pcs[mask, 1], mode="markers", name=name,
                                text=hover, hovertemplate="%{text}<extra>%{fullData.name}</extra>",
                                marker=dict(color=COLORS[c], size=8)), row=1, col=1)
        fig.add_trace(go.Bar(x=["Angle", "Projection", "Entropy", "Height", "Far Δz"],
                            y=primary["centers_scaled"][c], name=name, marker_color=COLORS[c],
                            showlegend=False), row=1, col=2)
    keys = list(ablations)
    for metric, title, color in [("lopo_oof_ari", "Held-out predictions vs full partition", "#1f77b4"),
                                  ("silhouette", "Silhouette", "#1b9e77")]:
        fig.add_trace(go.Scatter(x=keys, y=[ablations[k][metric] for k in keys], mode="lines+markers",
                                name=title, line=dict(color=color)), row=2, col=1)
    fig.add_trace(go.Scatter(x=[r["height_weight"] for r in sensitivity],
                            y=[r["lopo_oof_ari"] for r in sensitivity], mode="lines+markers",
                            name="Height sweep: OOF ARI", line=dict(color="#d95f02")), row=2, col=2)
    fig.update_layout(template="plotly_white", height=800, width=1200, barmode="group",
                      margin=dict(t=85, b=100), title="K-means · 五因素原型与敏感性",
                      legend=dict(orientation="h", y=-0.14))
    fig.update_xaxes(title_text="Squared-distance height weight", row=2, col=2)
    return fig.to_html(full_html=False, include_plotlyjs="assets/plotly.min.js")


def fit_kmeans(rows, plants, seed, height_weight, far_height_diff_weight):
    """拟合五因素原型并生成消融与敏感性对照。"""
    if not np.isfinite(height_weight) or height_weight < 0:
        raise ValueError("Height weight must be finite and nonnegative")
    if not np.isfinite(far_height_diff_weight) or far_height_diff_weight < 0:
        raise ValueError("Far-end height difference weight must be finite and nonnegative")
    def fit(features, weight=height_weight, far_weight=far_height_diff_weight):
        # 仅主模型使用显式顶部幼叶/端点语义规则，消融对照使用原始原型聚类
        """按指定特征与高度/远端高差权重拟合全局原型并应用统一语义规则。"""
        X = feature_matrix(rows, features)
        weights = [
            weight if name == "relative_height"
            else (far_weight if name in ("far_dz_norm", "far_end_height_diff") else 1.0)
            for name in features
        ]
        return lopo_validate(X, plants, features, seed=seed, feature_weights=weights,
                             decision_policy=DEFAULT_POSE_POLICY if features == PRIMARY_FEATURES else None)

    # 2. 运行 M1–M6 消融及不同高度权重（0、0.25、0.5、1、2）敏感性扫描
    outcomes = {}
    for name, features in ABLATION_MODELS.items():
        outcomes[name] = fit(features)
        metrics = outcomes[name]["metrics"]
        print(f"{name}: OOF ARI={metrics['lopo_oof_ari']:.4f}; "
              f"switch={metrics['lopo_oof_switch_rate_pct']:.1f}%; counts={metrics['class_counts']}", flush=True)
    primary = outcomes["M6_primary"]
    primary["morphology"] = outcomes["M3_morphology"]["full_labels"]
    sensitivity = []
    for weight in sorted({0.0, 0.25, 0.5, 1.0, 2.0, float(height_weight)}):
        trial = primary if weight == height_weight else fit(PRIMARY_FEATURES, weight)
        if weight == 0:
            primary["zero_height"] = trial["full_labels"]
        sensitivity.append({"height_weight": weight, **trial["metrics"],
                            "ari_vs_primary": adjusted_rand_index(primary["full_labels"], trial["full_labels"])})

    centroids = {
        name: {"n_leaves": int(np.sum(primary["full_labels"] == c)),
               "prototype_raw": dict(zip(PRIMARY_FEATURES, primary["centers_raw"][c].tolist())),
               "final_class_mean": {f: float(np.mean([float(rows[i][f]) for i in np.flatnonzero(primary["full_labels"] == c)])) if np.any(primary["full_labels"] == c) else None for f in PRIMARY_FEATURES}}
        for c, name in enumerate(CLASS_NAMES)
    }
    prototype_model = KMeansModel()
    prototype_model.centers_ = primary["centers_scaled"]
    policy_sensitivity = []
    primary["endpoint_sensitive"] = np.zeros(len(rows), dtype=bool)
    x = feature_matrix(rows)
    for ratio in (0.5, 0.6, 2/3, 0.7, 0.8):
        labels, _, _ = contextual_predict(
            prototype_model, primary["Z_full"],
            x, plants,
            PRIMARY_FEATURES, {**DEFAULT_POSE_POLICY, "endpoint_distance_ratio": ratio})
        primary["endpoint_sensitive"] |= labels != primary["full_labels"]
        policy_sensitivity.append({"endpoint_distance_ratio": ratio,
                                   "class_counts": {CLASS_NAMES[c]: int(np.sum(labels == c)) for c in range(3)}})
    report = {
        "primary_model": {
            "scheme": "five_factor_apical_young", "features": PRIMARY_FEATURES,
            "algorithm": "kmeans++ with explicit apical-young endpoint policy",
            "decision_policy": DEFAULT_POSE_POLICY,
            "per_plant_class_quota": None, "n_clusters": 3, "n_init": 50, "max_iter": 500,
            "scaler": "training-fold median/IQR, then multiply by sqrt(distance weight)",
            "height_excluded_from_clustering": False, "height_source_column": "stem_rel_height",
            "height_definition": HEIGHT_DEFINITION, "height_weight": height_weight,
            "far_height_diff_definition": FAR_HEIGHT_DIFF_DEFINITION,
            "far_height_diff_weight": far_height_diff_weight,
            "feature_distance_weights": primary["feature_weights"].tolist(),
            "weight_selection": "Fixed initial weights; sensitivity sweep does not change the primary choice",
            "semantic_labels": "Small apical candidates may be compact; confident drooping endpoints remain drooping; transitions are expanded",
            "scaler_median": primary["scaler_median"].tolist(), "scaler_iqr": primary["scaler_iqr"].tolist(),
            "centers_weighted_scaled": primary["centers_scaled"].tolist(),
        },
        "primary_metrics": primary["metrics"], "primary_centroid_profiles": centroids,
        "ablation": {k: v["metrics"] for k, v in outcomes.items()},
        "height_weight_sensitivity": sensitivity,
        "decision_policy_sensitivity": policy_sensitivity,
        "interpretation": {
            "stability": "LOPO OOF ARI compares held-out predictions with the full-data partition; K-means stability only",
            "height": "Height is an input. Its class distribution is descriptive, not independent biological validation",
            "far_height_diff": "Signed vertical offset z_far - z_base (input coordinate units) from leaf base to the leaf-surface point farthest from the stem centerline; distinguishes upward vs downward overall lift",
            "projection": "Element horizontal projection / maximum element projection in the same plant; retains relative leaf size; relative geometry proxy",
            "entropy": "Area-weighted longitudinal tangent pitch entropy, 12 fixed bins; not a signed droop measure",
            "development_policy": "Apical small-leaf limits and distance margin are expert-guided initial settings, not validated biological constants; no forced class counts",
            "ablation": "Only the full-feature primary uses the explicit endpoint policy; ablations are raw prototype clustering and are not controlled policy-effect estimates",
            "comparison_flag": "changed_by_height compares contextual labels with raw no-height clustering; it includes policy differences and is not an isolated height effect",
            "height_weight_effect": "changed_by_height_weight sets only the height distance weight to zero, retaining the endpoint policy",
        },
    }
    return primary, report


def class_records(rows, primary, lda, method):
    """同时保留两种判类及各自的复核依据，评分只读选定的一列。"""
    if lda:
        x = feature_matrix(rows, lda["features"])
        plants = [row["plant_id"] for row in rows]
        probabilities = apply_lda(x, plants, lda)
        lda_labels = probabilities.argmax(axis=1)
        full = apply_lda(x, plants, lda, full=True).argmax(axis=1)
    records = []
    for i, row in enumerate(rows):
        lbl = int(primary["full_labels"][i])
        has_folds = "oof_labels" in primary
        oof = int(primary["oof_labels"][i]) if has_folds else None
        supervised = int(lda_labels[i]) if lda else None
        held_out = bool(lda and row["plant_id"].removeprefix("plant_") in lda["folds"])
        ambiguous = bool(primary["distance_ratio"][i] > .80)
        switched = bool(lbl != oof) if has_folds else None
        endpoint = bool(primary["endpoint_sensitive"][i]) if has_folds else None
        disagreement = bool(lbl != supervised) if lda else None
        lda_switch = bool(supervised != full[i]) if held_out else None
        record = {"plant_id": row["plant_id"], "leaf_id": int(row["leaf_id"])}
        for name in ["stem_leaf_angle_deg", "projection_ratio", "rel_projected_area", "pitch_entropy_b12", "relative_height",
                     "stem_rel_height", "norm_base_height", "far_end_height_diff", "far_dz_norm", "far_end_stem_dist",
                     "projected_area_element", "surface_area",
                     "quality_weight", "coverage_observed", "coverage_extrapolated", "tip_gain", "droop_ratio"]:
            record[name] = float(row[name])
        for name in ("support_far_area_fraction", "support_review_required",
                     "midrib_gap_fraction", "midrib_review_required"):
            record[name] = row.get(name)
        record.update(
            cluster_kmeans=CLASS_NAMES[lbl], cluster_kmeans_id=lbl,
            cluster_kmeans_lopo_oof=CLASS_NAMES[oof] if has_folds else None,
            lopo_switched=switched, distance_ratio_r=float(primary["distance_ratio"][i]),
            ambiguous_r080=ambiguous, endpoint_sensitive=endpoint,
            cluster_raw_kmeans=CLASS_NAMES[int(primary["raw_labels"][i])],
            semantic_reassigned=bool(lbl != primary["raw_labels"][i]),
            cluster_without_height=CLASS_NAMES[primary["morphology"][i]] if has_folds else None,
            changed_by_height=bool(lbl != primary["morphology"][i]) if has_folds else None,
            changed_by_height_weight=bool(lbl != primary["zero_height"][i]) if has_folds else None,
            cluster_lda=CLASS_NAMES[supervised] if lda else None,
            lda_prediction=("held_out" if held_out else "full") if lda else None,
            lda_max_probability=float(probabilities[i].max()) if lda else None,
            lda_lopo_switched=lda_switch, classifier_disagreement=disagreement,
            classification_review_required=any((switched, ambiguous, endpoint, disagreement, lda_switch)),
            pose_method=method, pose_class=CLASS_NAMES[supervised if method == "lda" else lbl],
        )
        records.append(record)
    return records


def write_results(output, records, report, chart):
    output.mkdir(parents=True, exist_ok=True)
    cls = output / "leaf_classifications.csv"
    write_csv(cls, records)
    plant_rows = []
    for plant in sorted({r["plant_id"] for r in records}):
        sub = [r for r in records if r["plant_id"] == plant]
        counts = {c: sum(r["pose_class"] == c for r in sub) for c in CLASS_NAMES}
        plant_rows.append({
            "plant_id": plant, "leaf_count": len(sub), "pose_method": report["pose_method"],
            **{f"n_{c}": n for c, n in counts.items()},
            "n_ambiguous": sum(r["ambiguous_r080"] for r in sub),
            "n_lopo_switched": sum(bool(r["lopo_switched"]) for r in sub),
            "n_changed_by_height": sum(bool(r["changed_by_height"]) for r in sub),
            "n_changed_by_height_weight": sum(bool(r["changed_by_height_weight"]) for r in sub),
            "n_disagreement": sum(bool(r["classifier_disagreement"]) for r in sub),
            "n_review": sum(r["classification_review_required"] for r in sub),
            **{f"class_fraction_{c}": n / len(sub) for c, n in counts.items()},
        })
    write_csv(output / "plant_class_fractions.csv", plant_rows)
    report["classification_sha256"] = sha256_file(cls)
    report["n_review"] = sum(p["n_review"] for p in plant_rows)
    report["n_disagreement"] = sum(p["n_disagreement"] for p in plant_rows) if report.get("lda") else None
    write_json(output / "classification_report.json", report)
    method = "四因素收缩 LDA" if report["pose_method"] == "lda" else "五因素 K-means"
    header = (f"<h1>叶姿分类 · {method}</h1>"
              f"<p>{len(plant_rows)} 株，{len(records)} 片叶，分类待复核 {report['n_review']} 片。</p>")
    if report.get("lda"):
        header += (f"<p>逐叶表中，K-means 与 LDA 的分类有 {report['n_disagreement']} 片不同。"
                   "这里采用整个训练批次拟合的 K-means 原型。</p>")
    if report.get("manual_comparison"):
        header += "<h2>整株留出预测与人工标签对照</h2>"
        for name, result in report["manual_comparison"].items():
            header += (f"<p>{name} · 与人工标注一致 {result['correct']} / {len(records)}"
                       f" · Macro F1 {result['macro_f1']:.4f} · 平衡准确率 {result['balanced_accuracy']:.4f}</p>")
        paired = report["paired_holdout"]
        header += (f"<p>同一片叶上，两法均与人工标注一致 {paired['both_match']} 片，"
                   f"仅 K-means 一致 {paired['kmeans_only']} 片，仅 LDA 一致 {paired['lda_only']} 片，"
                   f"两法均不一致 {paired['neither_match']} 片。</p>")
        if paired["unmatched_leaves"]:
            keys = "、".join(f"{escape(r['plant_id'])} 叶 {r['leaf_id']}" for r in paired["unmatched_leaves"])
            header += f"<p>两法均与人工标注不符的叶片为 {keys}。</p>"
    if chart:
        ensure_plotly_js(output)
    (output / "classification_analysis.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>叶姿分类</title>'
        '<body style="font:16px system-ui;margin:3%">' + header + chart + '</body></html>', encoding="utf-8")


def run(traits_csv, output, seed=42, height_weight=DEFAULT_HEIGHT_WEIGHT,
        far_height_diff_weight=DEFAULT_FAR_HEIGHT_DIFF_WEIGHT, *, classifier="kmeans",
        manual_labels=None, model_report=None):
    """默认保留 K-means 分类，可选训练或复用四因素收缩 LDA。"""
    if classifier not in ("kmeans", "lda") or (manual_labels and model_report):
        raise ValueError("Choose one classifier and at most one source of training data")
    if classifier == "lda" and not (manual_labels or model_report):
        raise ValueError("--classifier lda requires --manual-labels or --model-report")
    t0 = time.time()
    meta = traits_metadata(traits_csv)
    rows = load_traits(traits_csv)
    plants = np.array([r["plant_id"] for r in rows])
    chart = ""
    if model_report:
        saved = read_report(model_report)
        if not saved.get("primary_model") or (classifier == "lda" and not saved.get("lda")):
            raise ValueError("Training report is missing the requested model")
        primary_model = saved["primary_model"]
        labels, raw, ratio = predict_prototypes(feature_matrix(rows), plants, primary_model)
        primary = {"full_labels": labels, "raw_labels": raw, "distance_ratio": ratio}
        report = {"primary_model": primary_model, "lda": saved.get("lda"),
                  "model_report_sha256": sha256_file(model_report)}
        seed = saved.get("seed", seed)
    else:
        y = load_labels(rows, manual_labels) if manual_labels else None
        primary, report = fit_kmeans(rows, plants, seed, height_weight, far_height_diff_weight)
        chart = make_diagnostics(primary, report["ablation"], report["height_weight_sensitivity"], rows)
        if manual_labels:
            report["lda"] = train_lda(rows, y, manual_labels)
            report["manual_comparison"] = {}
            for name, result in (("K-means", metrics(y, np.eye(3)[primary["oof_labels"]])),
                                 ("LDA", report["lda"]["oof_metrics"])):
                report["manual_comparison"][name] = {
                    "correct": int(np.trace(result["confusion_matrix"])),
                    **{k: result[k] for k in ("accuracy", "macro_f1", "balanced_accuracy", "confusion_matrix")},
                }
    records = class_records(rows, primary, report.get("lda"), classifier)
    if manual_labels:
        report["paired_holdout"] = paired_holdout(records, y)
    sources = ["src/maize_leaf/classification.py", "src/maize_leaf/supervised.py",
               "scripts/classify_leaf_pose.py"]
    selected = np.array([CLASS_NAMES.index(r["pose_class"]) for r in records])
    report.update({
        "schema_version": "leaf_pose_v5", "pose_method": classifier,
        "traits_csv": recorded_path(traits_csv, ROOT),
        "traits_sha256": sha256_file(traits_csv), "models_sha256": meta.get("models_sha256"),
        "source_sha256": {s: sha256_file(ROOT / s) for s in sources},
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__},
        "seed": seed, "n_plants": len(set(plants)), "n_leaves": len(rows),
        "height_distribution_descriptive": height_distribution(selected, np.array([r["relative_height"] for r in rows])),
        "elapsed_s": round(time.time() - t0, 2),
    })
    write_results(Path(output), records, report, chart)
    print(f"Saved {len(rows)} leaves / {len(set(plants))} plants to {output} ({classifier})", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="批次目录，读取 traits，写入 classes")
    parser.add_argument("--traits-csv", type=Path, help="阶段 2 逐叶表型 CSV")
    parser.add_argument("--output", type=Path, help="分类输出目录")
    parser.add_argument("--classifier", choices=("kmeans", "lda"), default="kmeans")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--manual-labels", type=Path, help="整批人工标签 CSV，启用 LDA 对照")
    source.add_argument("--model-report", type=Path, help="复用已保存的 classification_report.json 预测新批次")
    parser.add_argument("--seed", type=int, default=42, help="K-means++ 与置换检验随机种子")
    parser.add_argument("--height-weight", type=float, default=DEFAULT_HEIGHT_WEIGHT,
                        help="标准化后相对着生高度的平方距离权重（设为 0 表示屏蔽高度特征）")
    parser.add_argument("--far-height-diff-weight", type=float, default=DEFAULT_FAR_HEIGHT_DIFF_WEIGHT,
                        help="标准化后离茎最远端相对叶基高度差的平方距离权重（设为 0 表示屏蔽该特征）")
    args = parser.parse_args()
    traits = stage_path(args.run_dir, args.traits_csv, "traits/leaf_traits.csv", ROOT / "outputs/phenotypes_v2/leaf_traits.csv")
    output = stage_path(args.run_dir, args.output, "classes", ROOT / "outputs/classification_v2")
    run(traits, output, args.seed, args.height_weight, args.far_height_diff_weight,
        classifier=args.classifier, manual_labels=args.manual_labels, model_report=args.model_report)


if __name__ == "__main__":
    main()
