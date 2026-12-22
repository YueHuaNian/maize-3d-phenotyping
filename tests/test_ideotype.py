"""株型、叶形和综合指数回归测试。"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.stats import spearmanr

from maize_leaf.io import write_csv
from maize_leaf.ideotype import (
    compute_leaf_ideotype_scores,
    compute_plant_ideotype_scores,
    ideal_envelope_radius,
    ideal_leaf_targets_at_height,
    normalize_far_height_diff,
    score_plant_composition,
    score_plant_envelope,
    score_plant_light,
    score_single_leaf,
)


def _synthetic_dataset(n_plants=6):
    """构造可复现的合成多株数据集。"""
    plant_rows, env_rows, leaf_rows = [], [], []
    h_bins = np.linspace(0.02, 0.98, 25)
    r_ideal = ideal_envelope_radius(h_bins)
    r_bad = np.clip(0.15 + 0.85 * h_bins, 0.05, 1.0)
    r_bad /= np.max(r_bad)

    for p_idx in range(n_plants):
        pid = f"p{p_idx + 1}"
        lam = p_idx / max(1, n_plants - 1)
        r_cur = (1.0 - lam) * r_bad + lam * r_ideal
        for hb, rv in zip(h_bins, r_cur):
            env_rows.append({"plant_id": pid, "h_mid": float(hb), "radius_q95": float(rv)})

        non_ov = 0.55 + 0.42 * lam
        slant_ret = 0.50 + 0.45 * lam
        plant_rows.append({
            "plant_id": pid,
            "sum_projected_area_element": 1.0 / non_ov,
            "canopy_union_area": 1.0,
            "visible_area_nadir": 1.0,
            "visible_area_zen30_az0": slant_ret,
            "visible_area_zen30_az90": slant_ret,
            "visible_area_zen60_az0": slant_ret,
            "visible_area_zen60_az90": slant_ret,
        })

        classes = (
            ["convergent", "expanded", "expanded", "expanded", "drooping"]
            if lam >= 0.5 else
            ["expanded", "expanded", "drooping", "drooping", "drooping"]
        )
        for lid, (lh, cls_name) in enumerate(zip(np.linspace(0.9, 0.15, 5), classes), start=1):
            t = ideal_leaf_targets_at_height(lh)
            leaf_rows.append({
                "plant_id": pid,
                "leaf_id": lid,
                "cluster_kmeans": cls_name,
                "relative_height": float(lh),
                "stem_leaf_angle_deg": float(t["theta_target_deg"] + (1.0 - lam) * 35.0),
                "rel_projected_area": float(np.clip(t["proj_target"] - (1.0 - lam) * 0.25, 0.05, 1.0)),
                "pitch_entropy_b12": float(np.clip(t["entropy_target"] + (1.0 - lam) * 0.22, 0.05, 0.99)),
                "far_end_height_diff": float((t["far_dz_norm_target"] - (1.0 - lam) * 0.45) * 0.6),
                "observed_length": 0.6,
                "surface_area": 0.05 + 0.02 * lid,
                "quality_weight": 0.5 + 0.05 * lid,
                "support_review_required": (lid == 5 and p_idx % 2 == 0),
            })
    return plant_rows, env_rows, leaf_rows


class StageFIdeotypeIndexTests(unittest.TestCase):
    """覆盖尺度不变性、精确峰值和报告输出。"""

    def test_report_uses_actual_sample_sizes_and_cli_parameters(self):
        plants, envelopes, leaves = _synthetic_dataset(n_plants=4)
        for i, leaf in enumerate(leaves):
            leaf["area_review_required"] = i == 0
            leaf["width_review_required"] = i == 0
        script = Path(__file__).resolve().parents[1] / "scripts/compute_index.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_csv(root / "plant_traits.csv", plants)
            write_csv(root / "plant_envelopes.csv", envelopes)
            write_csv(root / "leaf_traits.csv", leaves)
            write_csv(root / "classes.csv", leaves, ["plant_id", "leaf_id", "cluster_kmeans", "relative_height"],
                      extrasaction="ignore")
            subprocess.run([
                sys.executable, "-B", script, "--phenotypes-dir", root, "--classification-csv", root / "classes.csv",
                "--output", root / "index", "--alpha", "0.65",
            ], check=True, stdout=subprocess.DEVNULL)
            html = (root / "index/index_analysis.html").read_text(encoding="utf-8")
            for token in ("4 株 / 20 片叶", "4 株排名", "0.65 I_A + 0.35 I_L"):
                self.assertIn(token, html)
            report = json.loads((root / "index/index_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["parameters"]["alpha"], .65)
            self.assertEqual(report["n_review"], 3)
            self.assertIn("面积加密未达标、叶宽支撑或拟合", (root / "index/leaf_review.csv").read_text(encoding="utf-8"))
            self.assertEqual(len(report["plant_rankings"]), 4)
            self.assertNotIn("validations", report)
            self.assertIn("叶面支撑", (root / "index/leaf_review.csv").read_text(encoding="utf-8"))

    def test_scores_increase_toward_targets(self):
        lambdas = np.linspace(0.0, 1.0, 15)
        h_bins = np.linspace(0.02, 0.98, 25)
        r_ideal = ideal_envelope_radius(h_bins)
        # 极端非理想包络：倒置塔型（顶部极宽 1.0，中下部极窄 0.15）
        r_bad = np.clip(0.15 + 0.85 * h_bins, 0.05, 1.0)
        r_bad = r_bad / np.max(r_bad)

        # 10 片代表不同高度的合成叶（2 紧缩 + 6 舒展 + 2 下垂 = 精确目标比例 0.2/0.6/0.2）
        leaf_hs = np.linspace(0.95, 0.05, 10)
        ideal_classes = ["convergent"] * 2 + ["expanded"] * 6 + ["drooping"] * 2
        bad_classes = ["drooping"] * 10
        # 按 lambda 逐步将非理想类别替换为理想类别（确保 TV 距离单调下降）
        # bad 0/0/10 vs ideal 2/6/2 -> TV=0.8，每步切换 1 片可形成 8 次递增
        replace_order = [0, 1, 2, 3, 4, 5, 6, 7]

        series = []
        for lam in lambdas:
            lam = float(lam)
            r_cur = (1.0 - lam) * r_bad + lam * r_ideal
            env_rows = [{"plant_id": "syn", "h_mid": float(hb), "radius_q95": float(rv)} for hb, rv in zip(h_bins, r_cur)]

            # 受光：非互遮率 0.45 -> 1.0，斜射保持率 0.40 -> 1.0
            non_ov = 0.45 + 0.55 * lam
            slant_ret = 0.40 + 0.60 * lam
            nadir = 1.0
            plant_row = {
                "plant_id": "syn",
                "sum_projected_area_element": nadir / non_ov,
                "canopy_union_area": nadir,
                "visible_area_nadir": nadir,
                "visible_area_zen30_az0": nadir * slant_ret,
                "visible_area_zen30_az90": nadir * slant_ret,
                "visible_area_zen60_az0": nadir * slant_ret,
                "visible_area_zen60_az90": nadir * slant_ret,
            }

            n_swapped = int(round(lam * len(replace_order)))
            cur_classes = list(bad_classes)
            for idx in replace_order[:n_swapped]:
                cur_classes[idx] = ideal_classes[idx]

            leaf_rows = []
            for idx, (lh, cls_name) in enumerate(zip(leaf_hs, cur_classes), start=1):
                t = ideal_leaf_targets_at_height(lh)
                # 非理想端点在每个特征上偏离理想值固定方向
                theta = (1.0 - lam) * (t["theta_target_deg"] + 40.0) + lam * t["theta_target_deg"]
                proj = float(np.clip((1.0 - lam) * (t["proj_target"] - 0.45 if t["proj_target"] > 0.5 else t["proj_target"] + 0.45) + lam * t["proj_target"], 0.0, 1.0))
                ent = float(np.clip((1.0 - lam) * min(0.98, t["entropy_target"] + 0.35) + lam * t["entropy_target"], 0.0, 1.0))
                far_dz_norm = float(np.clip((1.0 - lam) * max(-0.95, t["far_dz_norm_target"] - 0.70) + lam * t["far_dz_norm_target"], -1.0, 1.0))
                leaf_rows.append({
                    "plant_id": "syn",
                    "leaf_id": idx,
                    "cluster_kmeans": cls_name,
                    "relative_height": float(lh),
                    "stem_leaf_angle_deg": float(theta),
                    "rel_projected_area": proj,
                    "pitch_entropy_b12": ent,
                    "far_end_height_diff": far_dz_norm,
                    "observed_length": 1.0,
                    "far_dz_norm": far_dz_norm,
                    "surface_area": 1.0,
                    "quality_weight": 1.0,
                    "support_review_required": False,
                })

            scored_l = compute_leaf_ideotype_scores(leaf_rows)
            scored_p = compute_plant_ideotype_scores(
                [plant_row], env_rows, scored_l
            )[0]
            series.append(scored_p)

        for key in ("composite_index_i", "arch_index_ia", "leaf_index_il",
                    "s_envelope", "s_light", "s_composition", "mean_s_angle",
                    "mean_s_proj", "mean_s_entropy", "mean_s_far_dz"):
            values = [row[key] for row in series]
            with self.subTest(metric=key):
                self.assertGreater(values[-1], values[0])
                self.assertGreaterEqual(min(np.diff(values)), -1e-12)
                self.assertGreater(spearmanr(lambdas, values).statistic, .99)
        self.assertAlmostEqual(series[-1]["composite_index_i"], 100., delta=.1)

    def test_ideal_leaf_and_plant_achieve_exact_100(self):
        """检查严格匹配目标的合成单叶与整株得分均为 100。"""
        h = 0.72
        t = ideal_leaf_targets_at_height(h)
        rec = score_single_leaf({
            "plant_id": "p1", "leaf_id": 1, "cluster_kmeans": "expanded",
            "relative_height": h,
            "stem_leaf_angle_deg": t["theta_target_deg"],
            "rel_projected_area": t["proj_target"],
            "pitch_entropy_b12": t["entropy_target"],
            "far_end_height_diff": t["far_dz_norm_target"] * 0.8,
            "observed_length": 0.8,
        })
        self.assertAlmostEqual(rec["leaf_index_il"], 100.0, places=9)
        for k in ("s_angle", "s_proj", "s_entropy", "s_far_dz"):
            self.assertAlmostEqual(rec[k], 1.0, places=9)

        h_bins = np.linspace(0.02, 0.98, 25)
        r_ideal = ideal_envelope_radius(h_bins)
        env = score_plant_envelope([{"h_mid": float(hb), "radius_q95": float(rv)} for hb, rv in zip(h_bins, r_ideal)])
        self.assertAlmostEqual(env["s_envelope"], 1.0, places=9)

        light = score_plant_light({
            "sum_projected_area_element": 2.0, "canopy_union_area": 2.0, "visible_area_nadir": 2.0,
            "visible_area_zen30_az0": 2.0, "visible_area_zen30_az90": 2.0,
            "visible_area_zen60_az0": 2.0, "visible_area_zen60_az90": 2.0,
        })
        self.assertAlmostEqual(light["s_light"], 1.0, places=9)

        comp = score_plant_composition(["convergent", "expanded", "expanded", "expanded", "drooping"])
        self.assertAlmostEqual(comp["s_composition"], 1.0, places=9)

    def test_global_coordinate_scale_invariance(self):
        """检查点云整体缩放（如米换毫米）不改变 I_A、I_L 与 I。"""
        plant_rows, env_rows, leaf_rows = _synthetic_dataset(n_plants=4)
        base_l = compute_leaf_ideotype_scores(leaf_rows)
        base_p = compute_plant_ideotype_scores(plant_rows, env_rows, base_l)

        scale = 1000.0
        scaled_env = [{**r, "radius_q95": r["radius_q95"] * scale} for r in env_rows]
        scaled_plants = []
        for r in plant_rows:
            sr = dict(r)
            for k in ("sum_projected_area_element", "canopy_union_area", "visible_area_nadir",
                      "visible_area_zen30_az0", "visible_area_zen30_az90",
                      "visible_area_zen60_az0", "visible_area_zen60_az90"):
                sr[k] = r[k] * (scale ** 2)
            scaled_plants.append(sr)
        scaled_leaves = [{
            **r,
            "far_end_height_diff": r["far_end_height_diff"] * scale,
            "observed_length": r["observed_length"] * scale,
            "surface_area": r["surface_area"] * (scale ** 2),
        } for r in leaf_rows]

        sc_l = compute_leaf_ideotype_scores(scaled_leaves)
        sc_p = compute_plant_ideotype_scores(scaled_plants, scaled_env, sc_l)
        for a, b in zip(base_l, sc_l):
            self.assertAlmostEqual(a["leaf_index_il"], b["leaf_index_il"], places=9)
        for a, b in zip(base_p, sc_p):
            self.assertAlmostEqual(a["composite_index_i"], b["composite_index_i"], places=9)
            self.assertAlmostEqual(a["arch_index_ia"], b["arch_index_ia"], places=9)
            self.assertAlmostEqual(a["leaf_index_il"], b["leaf_index_il"], places=9)

    def test_far_height_diff_normalization_clamps_extremes(self):
        """检查无量纲远端高差裁剪到 [-1, 1] 并防零叶长除零。"""
        self.assertEqual(normalize_far_height_diff(5.0, 1.0), 1.0)
        self.assertEqual(normalize_far_height_diff(-5.0, 1.0), -1.0)
        self.assertEqual(normalize_far_height_diff(0.0, 0.0), 0.0)

    def test_score_plant_light_prefers_turtle_sky_46_when_available(self):
        """检查存在 46 向 Turtle Sky 列时优先采用旋转不变受光代理，缺省回退 5 方向。"""
        res_46 = score_plant_light({
            "turtle46_non_overlap": 0.86,
            "turtle46_slant_retention": 0.90,
            "sum_projected_area_element": 2.0,
            "canopy_union_area": 1.0,
            "visible_area_nadir": 1.0,
        })
        self.assertEqual(res_46["light_source"], "turtle_sky_46_soc")
        self.assertAlmostEqual(res_46["s_light"], 0.88, places=9)

        res_5 = score_plant_light({
            "sum_projected_area_element": 2.0,
            "canopy_union_area": 1.6,
            "visible_area_nadir": 1.6,
            "visible_area_zen30_az0": 1.28,
            "visible_area_zen30_az90": 1.28,
            "visible_area_zen60_az0": 1.28,
            "visible_area_zen60_az90": 1.28,
        })
        self.assertEqual(res_5["light_source"], "zbuffer_5dir")
        self.assertAlmostEqual(res_5["s_light"], 0.80, places=9)


if __name__ == "__main__":
    unittest.main()
