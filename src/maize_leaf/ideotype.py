"""计算玉米株型、叶形和综合指数。

叶形指数 I_L 将茎叶角、相对投影面积、俯仰熵和归一化远端高差
与同一着生高度的参考值比较。先算单叶四项符合度，再按株汇总。

株型指数 I_A 等权汇总冠层包络、几何受光和叶姿组成。包络默认分 25 层，
受光优先读取 46 方向加权结果，旧表缺少这些字段时使用顶视和四个斜视方向。
组成项按 pose_class 统计紧缩、舒展、下垂三类占比，旧表沿用 cluster_kmeans。

综合指数 I = alpha * I_A + (1 - alpha) * I_L，默认 alpha = 0.5。
"""
from __future__ import annotations

from collections import defaultdict
import math
import numpy as np

from .classification import CLASS_NAMES


INDEX_SCHEMA_VERSION = "ideotype_index_v3"

DEFAULT_ALPHA = 0.5

DEFAULT_LEAF_TARGETS = {
    # 茎叶角目标：上紧下展，theta*(h) = 60 - 40*h (h=1 -> 20 deg, h=0 -> 60 deg)
    "angle_base_deg": 60.0,
    "angle_slope_deg": -40.0,
    "angle_sigma_deg": 25.0,
    # 同株相对水平投影面积目标：顶部小叶紧凑、中层主叶舒展、底层适中
    "proj_floor": 0.30,
    "proj_amp": 0.55,
    "proj_peak_h": 0.55,
    "proj_peak_width": 0.25,
    "proj_sigma": 0.35,
    # 俯仰角信息熵目标：上层方向一致低熵、中下层允许适度拱曲
    "entropy_base": 0.75,
    "entropy_slope": -0.30,
    "entropy_sigma": 0.20,
    # 无量纲远端高差目标：far_dz / observed_length，上层显著上举、下层不剧烈下垂
    "far_dz_base": 0.05,
    "far_dz_slope": 0.65,
    "far_dz_sigma": 0.35,
}

DEFAULT_LEAF_WEIGHTS = {
    "s_angle": 0.25,
    "s_proj": 0.25,
    "s_entropy": 0.25,
    "s_far_dz": 0.25,
}

DEFAULT_ARCH_TARGETS = {
    # 25 层归一化径向包络目标 R*(h) = floor + (1 - floor) * exp(-(h - peak_h)^2 / (2 * width^2))
    # peak_h = 0.46 精确对齐 25 层离散中点网格（第 11 层 0.44-0.48），保证理想离散包络可达精确 1.0
    "env_floor": 0.25,
    "env_peak_h": 0.46,
    "env_peak_width": 0.26,
    "env_l1_scale": 0.35,
    # 5 方向受光：顶视非互遮率与斜射光保持率等权
    "light_non_overlap_weight": 0.5,
    "light_slant_weight": 0.5,
    # 两种分类共用的整株目标占比，依次为紧缩、舒展和下垂。
    "target_class_fractions": {
        "convergent": 0.20,
        "expanded": 0.60,
        "drooping": 0.20,
    },
}

DEFAULT_ARCH_WEIGHTS = {
    "s_envelope": 1.0 / 3.0,
    "s_light": 1.0 / 3.0,
    "s_composition": 1.0 / 3.0,
}


def _safe_float(value, default=0.0):
    """将输入值安全转换为有限浮点数。"""
    if value is None or value == "":
        return float(default)
    try:
        out = float(value)
        return out if math.isfinite(out) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _safe_bool(value):
    """将表格中的布尔表示解析为 Python bool。"""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes")


def _normalize_weight_dict(weights, keys):
    """校验非负权重字典并归一化为和为 1。"""
    raw = {k: float(weights[k]) for k in keys}
    if any((not math.isfinite(v)) or v < 0.0 for v in raw.values()):
        raise ValueError(f"Weights must be finite and nonnegative: {raw}")
    total = sum(raw.values())
    if total <= 1e-12:
        raise ValueError(f"Weight sum must be positive: {raw}")
    return {k: v / total for k, v in raw.items()}


def _gaussian_conformity(val, target, sigma):
    """高斯核符合度映射，取值 (0, 1]，在 val == target 处取唯一最大值 1。"""
    z = (float(val) - float(target)) / float(sigma)
    return float(math.exp(-0.5 * z * z))


def ideal_leaf_targets_at_height(h, leaf_targets=None):
    """给定相对着生高度 h in [0, 1]，返回四项形态特征的理想目标值。"""
    cfg = {**DEFAULT_LEAF_TARGETS, **(leaf_targets or {})}
    hc = float(np.clip(h, 0.0, 1.0))
    theta_star = cfg["angle_base_deg"] + cfg["angle_slope_deg"] * hc
    z_p = (hc - cfg["proj_peak_h"]) / cfg["proj_peak_width"]
    proj_star = cfg["proj_floor"] + cfg["proj_amp"] * math.exp(-0.5 * z_p * z_p)
    entropy_star = cfg["entropy_base"] + cfg["entropy_slope"] * hc
    far_dz_star = cfg["far_dz_base"] + cfg["far_dz_slope"] * hc
    return {
        "h": hc,
        "theta_target_deg": float(theta_star),
        "proj_target": float(proj_star),
        "entropy_target": float(entropy_star),
        "far_dz_norm_target": float(far_dz_star),
    }


def ideal_envelope_radius(h, arch_targets=None):
    """计算理想塔型冠层在归一化高度 h in [0, 1] 处的无量纲包络半径 R*(h)。"""
    cfg = {**DEFAULT_ARCH_TARGETS, **(arch_targets or {})}
    arr = np.clip(np.asarray(h, dtype=float), 0.0, 1.0)
    z = (arr - cfg["env_peak_h"]) / cfg["env_peak_width"]
    res = cfg["env_floor"] + (1.0 - cfg["env_floor"]) * np.exp(-0.5 * z * z)
    return float(res) if np.ndim(h) == 0 else res


def normalize_far_height_diff(far_end_height_diff, observed_length):
    """将远端高差按观测叶长无量纲化，确保坐标整体缩放不变。"""
    length = max(_safe_float(observed_length, 0.0), 1e-6)
    dz = _safe_float(far_end_height_diff, 0.0)
    return float(np.clip(dz / length, -1.0, 1.0))


def score_single_leaf(row, leaf_targets=None, leaf_weights=None):
    """按相对着生高度确定参考值，计算单叶符合度 I_L（0–100）及四项分值。"""
    cfg = {**DEFAULT_LEAF_TARGETS, **(leaf_targets or {})}
    w = _normalize_weight_dict(leaf_weights or DEFAULT_LEAF_WEIGHTS, ("s_angle", "s_proj", "s_entropy", "s_far_dz"))

    h = _safe_float(row.get("relative_height", row.get("stem_rel_height", row.get("norm_base_height", 0.5))), 0.5)
    h = float(np.clip(h, 0.0, 1.0))
    theta = _safe_float(row.get("stem_leaf_angle_deg"))
    proj = float(np.clip(_safe_float(row.get("rel_projected_area")), 0.0, 1.0))
    ent = float(np.clip(_safe_float(row.get("pitch_entropy_b12")), 0.0, 1.0))
    if "far_dz_norm" in row and row["far_dz_norm"] not in (None, ""):
        far_dz_norm = float(np.clip(_safe_float(row["far_dz_norm"]), -1.0, 1.0))
    else:
        far_dz_norm = normalize_far_height_diff(row.get("far_end_height_diff"), row.get("observed_length", 1.0))

    targets = ideal_leaf_targets_at_height(h, cfg)
    s_angle = _gaussian_conformity(theta, targets["theta_target_deg"], cfg["angle_sigma_deg"])
    s_proj = _gaussian_conformity(proj, targets["proj_target"], cfg["proj_sigma"])
    s_entropy = _gaussian_conformity(ent, targets["entropy_target"], cfg["entropy_sigma"])
    s_far_dz = _gaussian_conformity(far_dz_norm, targets["far_dz_norm_target"], cfg["far_dz_sigma"])

    il = 100.0 * (
        w["s_angle"] * s_angle
        + w["s_proj"] * s_proj
        + w["s_entropy"] * s_entropy
        + w["s_far_dz"] * s_far_dz
    )
    return {
        "plant_id": str(row.get("plant_id", "")),
        "leaf_id": int(row.get("leaf_id", 0)),
        "cluster_kmeans": str(row.get("cluster_kmeans", "")),
        "pose_class": row.get("pose_class") or row.get("cluster_kmeans", ""),
        "relative_height": h,
        "stem_leaf_angle_deg": theta,
        "rel_projected_area": proj,
        "pitch_entropy_b12": ent,
        "far_end_height_diff": _safe_float(row.get("far_end_height_diff")),
        "observed_length": _safe_float(row.get("observed_length")),
        "far_dz_norm": far_dz_norm,
        "surface_area": _safe_float(row.get("surface_area")),
        "quality_weight": _safe_float(row.get("quality_weight"), 1.0),
        "support_review_required": _safe_bool(row.get("support_review_required", False)),
        "midrib_review_required": (_safe_bool(row["midrib_review_required"])
                                   if row.get("midrib_review_required") not in (None, "") else None),
        "theta_target_deg": targets["theta_target_deg"],
        "proj_target": targets["proj_target"],
        "entropy_target": targets["entropy_target"],
        "far_dz_norm_target": targets["far_dz_norm_target"],
        "s_angle": s_angle,
        "s_proj": s_proj,
        "s_entropy": s_entropy,
        "s_far_dz": s_far_dz,
        "leaf_index_il": float(il),
    }


def compute_leaf_ideotype_scores(leaf_rows, leaf_targets=None, leaf_weights=None):
    """批量计算全部叶片的符合度，保留输入行序和类别。"""
    return [score_single_leaf(r, leaf_targets=leaf_targets, leaf_weights=leaf_weights) for r in leaf_rows]


def score_plant_envelope(env_rows, arch_targets=None):
    """基于单株 25 层径向包络计算塔型轮廓符合度 S_env in (0, 1] 与 L1 偏差。"""
    cfg = {**DEFAULT_ARCH_TARGETS, **(arch_targets or {})}
    hs, rs = [], []
    for row in env_rows:
        raw_r = row.get("radius_q95")
        if raw_r is None or raw_r == "" or str(raw_r).strip().lower() == "nan":
            continue
        rv = float(raw_r)
        if not math.isfinite(rv) or rv < 0.0:
            continue
        hs.append(_safe_float(row.get("h_mid")))
        rs.append(rv)
    if not rs:
        return {"s_envelope": 0.0, "envelope_l1_error": 1.0, "envelope_valid_bins": 0}
    h_arr = np.asarray(hs, dtype=float)
    r_arr = np.asarray(rs, dtype=float)
    rmax = float(np.max(r_arr))
    if rmax <= 1e-12:
        return {"s_envelope": 0.0, "envelope_l1_error": 1.0, "envelope_valid_bins": len(rs)}
    r_norm = r_arr / rmax
    r_target = ideal_envelope_radius(h_arr, cfg)
    l1_err = float(np.mean(np.abs(r_norm - r_target)))
    s_env = float(math.exp(-l1_err / cfg["env_l1_scale"]))
    return {"s_envelope": s_env, "envelope_l1_error": l1_err, "envelope_valid_bins": len(rs)}


def score_plant_light(plant_row, arch_targets=None):
    """计算冠层受光效率 S_light in (0, 1]：优先使用 46 方向 Turtle Sky（SOC 加权，绕 Z 轴旋转不变），缺省回退 5 方向。"""
    cfg = {**DEFAULT_ARCH_TARGETS, **(arch_targets or {})}
    w_no = float(cfg["light_non_overlap_weight"])
    w_sl = float(cfg["light_slant_weight"])
    w_sum = w_no + w_sl
    w_no, w_sl = w_no / w_sum, w_sl / w_sum

    t46_no_raw = plant_row.get("turtle46_non_overlap")
    t46_sl_raw = plant_row.get("turtle46_slant_retention")
    if (
        t46_no_raw not in (None, "")
        and t46_sl_raw not in (None, "")
        and str(t46_no_raw).strip().lower() != "nan"
        and str(t46_sl_raw).strip().lower() != "nan"
    ):
        non_overlap = float(np.clip(_safe_float(t46_no_raw), 0.0, 1.0))
        slant_retention = float(np.clip(_safe_float(t46_sl_raw), 0.0, 1.0))
        source = "turtle_sky_46_soc"
    else:
        source = "zbuffer_5dir"
        sum_proj = _safe_float(plant_row.get("sum_projected_area_element"))
        union_area = _safe_float(plant_row.get("canopy_union_area"))
        nadir = _safe_float(plant_row.get("visible_area_nadir"), union_area)
        slant_vals = [
            _safe_float(plant_row.get("visible_area_zen30_az0")),
            _safe_float(plant_row.get("visible_area_zen30_az90")),
            _safe_float(plant_row.get("visible_area_zen60_az0")),
            _safe_float(plant_row.get("visible_area_zen60_az90")),
        ]
        non_overlap = float(np.clip(union_area / max(sum_proj, 1e-12), 0.0, 1.0)) if sum_proj > 1e-12 else 0.0
        slant_mean = float(np.mean(slant_vals))
        slant_retention = float(np.clip(slant_mean / max(nadir, 1e-12), 0.0, 1.0)) if nadir > 1e-12 else 0.0
    s_light = float(w_no * non_overlap + w_sl * slant_retention)
    return {
        "s_light": s_light,
        "light_non_overlap": non_overlap,
        "light_slant_retention": slant_retention,
        "light_source": source,
    }


def score_plant_composition(class_labels, arch_targets=None):
    """用三类叶姿的实际占比与目标占比计算组成得分 S_comp = 1 - TV(f, f*)。"""
    cfg = {**DEFAULT_ARCH_TARGETS, **(arch_targets or {})}
    target_map = _normalize_weight_dict(cfg["target_class_fractions"], CLASS_NAMES)
    n = len(class_labels)
    if n == 0:
        return {
            "s_composition": 0.0,
            "composition_tv_distance": 1.0,
            "frac_convergent": 0.0,
            "frac_expanded": 0.0,
            "frac_drooping": 0.0,
        }
    counts = {c: 0 for c in CLASS_NAMES}
    for lbl in class_labels:
        if lbl in counts:
            counts[lbl] += 1
    fracs = {c: counts[c] / n for c in CLASS_NAMES}
    tv = 0.5 * sum(abs(fracs[c] - target_map[c]) for c in CLASS_NAMES)
    return {
        "s_composition": float(np.clip(1.0 - tv, 0.0, 1.0)),
        "composition_tv_distance": float(tv),
        "frac_convergent": fracs["convergent"],
        "frac_expanded": fracs["expanded"],
        "frac_drooping": fracs["drooping"],
    }


def _composite_index(ia, il, alpha):
    return alpha * ia + (1.0 - alpha) * il


def _architecture_index(envelope, light, composition, weights):
    return 100.0 * (weights["s_envelope"] * envelope
                    + weights["s_light"] * light
                    + weights["s_composition"] * composition)


def compute_plant_ideotype_scores(
    plant_rows,
    envelope_rows,
    leaf_scored_rows,
    arch_targets=None,
    arch_weights=None,
    alpha=DEFAULT_ALPHA,
):
    """汇总全部植株的 I_A、I_L 与综合指数 I，并生成由高到低的排名。"""
    alpha = float(alpha)
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    w_arch = _normalize_weight_dict(arch_weights or DEFAULT_ARCH_WEIGHTS, ("s_envelope", "s_light", "s_composition"))

    env_by_plant = defaultdict(list)
    for row in envelope_rows:
        env_by_plant[str(row["plant_id"])].append(row)
    leaves_by_plant = defaultdict(list)
    for row in leaf_scored_rows:
        leaves_by_plant[str(row["plant_id"])].append(row)

    results = []
    for prow in plant_rows:
        pid = str(prow["plant_id"])
        pleaves = leaves_by_plant.get(pid, [])
        env_res = score_plant_envelope(env_by_plant.get(pid, []), arch_targets=arch_targets)
        light_res = score_plant_light(prow, arch_targets=arch_targets)
        comp_res = score_plant_composition([l.get("pose_class") or l["cluster_kmeans"] for l in pleaves],
                                           arch_targets=arch_targets)

        ia = _architecture_index(env_res["s_envelope"], light_res["s_light"],
                                 comp_res["s_composition"], w_arch)

        il_vals = [l["leaf_index_il"] for l in pleaves]
        il_active = float(np.mean(il_vals)) if il_vals else 0.0
        comp_i = _composite_index(ia, il_active, alpha)

        results.append({
            "plant_id": pid,
            "leaf_count": len(pleaves),
            "support_review_leaf_count": sum(1 for l in pleaves if l["support_review_required"]),
            "midrib_review_leaf_count": (sum(bool(l["midrib_review_required"]) for l in pleaves)
                                         if all(l.get("midrib_review_required") is not None for l in pleaves)
                                         else None),
            "composite_index_i": float(comp_i),
            "arch_index_ia": float(ia),
            "leaf_index_il": float(il_active),
            "s_envelope": env_res["s_envelope"],
            "s_light": light_res["s_light"],
            "s_composition": comp_res["s_composition"],
            "envelope_l1_error": env_res["envelope_l1_error"],
            "envelope_valid_bins": env_res["envelope_valid_bins"],
            "light_non_overlap": light_res["light_non_overlap"],
            "light_slant_retention": light_res["light_slant_retention"],
            "composition_tv_distance": comp_res["composition_tv_distance"],
            "frac_convergent": comp_res["frac_convergent"],
            "frac_expanded": comp_res["frac_expanded"],
            "frac_drooping": comp_res["frac_drooping"],
            "mean_s_angle": float(np.mean([l["s_angle"] for l in pleaves])) if pleaves else 0.0,
            "mean_s_proj": float(np.mean([l["s_proj"] for l in pleaves])) if pleaves else 0.0,
            "mean_s_entropy": float(np.mean([l["s_entropy"] for l in pleaves])) if pleaves else 0.0,
            "mean_s_far_dz": float(np.mean([l["s_far_dz"] for l in pleaves])) if pleaves else 0.0,
        })

    # 按综合指数降序编排排名（并列时按 plant_id 确定性排序）
    ranks = _ranks([r["composite_index_i"] for r in results], [r["plant_id"] for r in results])
    for row, rank in zip(results, ranks):
        row["rank"] = rank
    return results


def _ranks(scores, plant_ids):
    ranks = [0] * len(scores)
    for rank, idx in enumerate(sorted(range(len(scores)), key=lambda i: (-scores[i], plant_ids[i])), 1):
        ranks[idx] = rank
    return ranks
