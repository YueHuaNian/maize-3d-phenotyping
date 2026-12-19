"""中脉回钩、真实缺口与独立断片的几何回归测试。"""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from maize_leaf.geometry import (
    clean_leaf_points, extract_midrib, geodesic_order, midrib_candidates, midrib_support,
)
from maize_leaf.quality import audit_model
from maize_leaf.surface import ModelConfig, fit_leaf


def arched_leaf(*, raised_margin=True):
    """叶身向上拱起后向外下垂，叶缘附近另有一小片较高的观测。"""
    u, v = np.meshgrid(np.linspace(0., .995, 94), np.linspace(-1., 1., 15))
    x = .26 * (1 - np.cos(.5 * np.pi * u))
    y = .045 * np.maximum(.16, np.sin(np.pi * u**1.1))**.6 * v
    z = .4 * np.sin(.5 * np.pi * u) - .1 * u**6
    w, t = np.meshgrid(np.linspace(-1., 1., 5), np.linspace(0., 1., 15))
    k = .67
    margin = np.column_stack([
        .26 * (1 - np.cos(.5 * np.pi * k)) + .012 * w.ravel(),
        .032 - .008 * t.ravel(),
        .4 * np.sin(.5 * np.pi * k) - .1 * k**6 + .14 * t.ravel(),
    ])
    points = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    if raised_margin:
        points = np.vstack([points, margin])
    points += np.random.default_rng(2026).normal(0., .00055, points.shape)
    stem = np.column_stack([np.full(50, -.02), np.zeros(50), np.linspace(-.2, 0., 50)])
    return points, stem, np.array([.26, 0., .30])


class MidribTests(unittest.TestCase):
    def test_natural_droop_alone_does_not_trigger_rerouting(self):
        raw, stem, _ = arched_leaf(raised_margin=False)
        points, _ = clean_leaf_points(raw)
        candidates, target = midrib_candidates(points, stem)
        self.assertEqual(list(candidates), ["initial"])
        self.assertIsNone(target)

    def test_distinct_tips_at_similar_path_lengths_after_thinning(self):
        raw, stem, tip = arched_leaf()
        # 删点会改变两条分支的最短路径之差，但向外延伸的叶尖位置仍然可辨。
        for seed in (0, 3, 5):
            with self.subTest(seed=seed):
                ids = np.random.default_rng(seed).permutation(len(raw))[:int(.9 * len(raw))]
                points, _ = clean_leaf_points(raw[ids])
                candidates, target = midrib_candidates(points, stem)
                self.assertIsNotNone(target)
                self.assertLess(np.linalg.norm(target - tip), .02)
                curve, length, *_ = candidates["geodesic"]
                self.assertLess(np.linalg.norm(curve(length) - tip), .02)

    def test_geodesic_tip_follows_blade_past_raised_margin(self):
        raw, stem, tip = arched_leaf()
        points, _ = clean_leaf_points(raw)
        curve, length, projection, _, _ = extract_midrib(points, stem)
        self.assertLess(np.linalg.norm(curve(length) - tip), .02)
        self.assertGreater(np.median(projection[points[:, 0] > .24]), .9 * length)

        result = fit_leaf(raw, stem, cfg=ModelConfig(conservative_support=True))
        self.assertEqual(result["traits"]["geometry_method"], "geodesic")
        self.assertLess(np.linalg.norm(result["midrib"][-1] - tip), .02)
        gaps = {c["geometry_method"]: c["midrib_gap_fraction"]
                for c in result["traits"]["geometry_candidates"]}
        self.assertGreater(gaps["initial"], .05)
        self.assertEqual(gaps["geodesic"], 0.)
        audit = audit_model(result["model"], points)
        self.assertTrue(audit["passed"])
        self.assertEqual(audit["support"]["midrib_gap_fraction"], gaps["geodesic"])

    def test_optional_candidate_failure_keeps_audited_alternatives(self):
        raw, stem, _ = arched_leaf()

        def fit_except_geodesic(*args, **kwargs):
            if kwargs.get("_geometry_mode") == "geodesic":
                raise np.linalg.LinAlgError("singular fit")
            return fit_leaf(*args, **kwargs)

        with patch("maize_leaf.surface.fit_leaf", side_effect=fit_except_geodesic):
            result = fit_leaf(raw, stem, cfg=ModelConfig(conservative_support=True))
        self.assertTrue(result["quality"]["passed"])
        self.assertNotEqual(result["traits"]["geometry_method"], "geodesic")
        self.assertIn({"geometry_method": "geodesic", "error": "singular fit"},
                      result["traits"]["candidate_quality_rejections"])

    def test_unconnected_tip_is_not_reached_without_bridging(self):
        x = np.r_[np.linspace(0., .6, 40), np.linspace(.9, 1., 20)]
        points = np.column_stack([x, np.zeros_like(x), np.zeros_like(x)])
        connected, _ = geodesic_order(points, points[:1])
        strict, _ = geodesic_order(points, points[:1], bridge_components=False)
        self.assertTrue(np.isfinite(connected).all())
        self.assertTrue(np.isfinite(strict[:40]).all())
        self.assertTrue(np.isinf(strict[40:]).all())

    def test_longest_gap_uses_arc_length_and_keeps_runs_separate(self):
        x = np.array([0., .10, .14, .20, .30, .40, .50, .90, 1.])
        xyz = np.column_stack([x, np.zeros_like(x), np.zeros_like(x)])
        for scale in [1., 1000.]:
            scan = cKDTree(scale * xyz[[0, 4, 8]])
            result = midrib_support(scale * xyz, scan, .01 * scale)
            self.assertAlmostEqual(result["midrib_gap_fraction"], .50)
            self.assertAlmostEqual(result["midrib_max_distance"], .20 * scale)
            self.assertEqual(len(result["midrib_gaps_xyz"]), 2)
            np.testing.assert_allclose(result["midrib_gaps_xyz"][0], xyz[1:4] * scale)
            np.testing.assert_allclose(result["midrib_gaps_xyz"][1], xyz[5:8] * scale)
