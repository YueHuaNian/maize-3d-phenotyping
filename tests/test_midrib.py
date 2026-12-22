"""中脉回钩、真实缺口与独立断片的几何回归测试。"""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from maize_leaf.geometry import (
    clean_leaf_points, extract_midrib, geodesic_order, geometric_median, midrib_candidates, midrib_support,
)
from maize_leaf.quality import _triangle_d2, audit_model, point_mesh_distances
from maize_leaf.surface import ModelConfig, _select_geometry, fit_leaf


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
        # 初始曲线可能沿高起叶缘连续前进。直接检验错认的末端与远端门禁。
        candidates = {c["geometry_method"]: c for c in result["traits"]["geometry_candidates"]}
        self.assertGreater(candidates["initial"]["distal_distance"], .1)
        self.assertFalse(candidates["initial"]["midrib_supported"])
        self.assertTrue(candidates["geodesic"]["midrib_supported"])
        self.assertGreater(gaps["axis"], .05)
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

    def test_horizontal_rotation_and_point_permutation(self):
        raw, stem, _ = arched_leaf()
        c, s = np.cos(.73), np.sin(.73)
        rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        offset = np.array([1.5, -2., .3])
        order = np.random.default_rng(5).permutation(len(raw))
        moved = raw[order] @ rotation.T + offset
        np.testing.assert_allclose(geometric_median(moved),
                                   geometric_median(raw) @ rotation.T + offset, atol=1e-10)
        cfg = ModelConfig(conservative_support=True)
        a = fit_leaf(raw, stem, cfg=cfg)
        b = fit_leaf(moved, stem @ rotation.T + offset, cfg=cfg)
        self.assertEqual(a["traits"]["geometry_method"], b["traits"]["geometry_method"])
        for field in ("vertices", "midrib"):
            np.testing.assert_allclose(a[field] @ rotation.T + offset, b[field], atol=1e-7)
        np.testing.assert_allclose(a["width"], b["width"], atol=1e-7)
        self.assertAlmostEqual(a["traits"]["selection_loss"], b["traits"]["selection_loss"], places=7)
        self.assertEqual(b["quality"], audit_model(b["model"], clean_leaf_points(moved)[0]))

    def test_limits_are_not_reported_as_convergence(self):
        raw, stem, _ = arched_leaf()
        info = {}
        midrib_candidates(raw, stem, n_principal_iters=0, diagnostics=info)
        self.assertEqual(info["principal_stop"], "iteration_limit")
        self.assertEqual(info["principal_iterations"], 0)
        if info["skeleton_resolved"]:
            self.assertLessEqual(info["skeleton_shift"], .5 * info["skeleton_spacing"])
        else:
            self.assertEqual(info["skeleton_iterations"], 16)

    def test_continuous_triangle_interior_edge_vertex_and_degenerate(self):
        v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [10., 10., 10.]])
        p = np.array([[.3, .4, .1], [.6, .6, 0.], [-1., 0., 0.], [.3, .4, 0.]])
        d = point_mesh_distances(p, v, np.array([[0, 1, 2]]))
        np.testing.assert_allclose(d, [.1, np.sqrt(.02), 1., 0.], atol=1e-14)
        d = point_mesh_distances(p, v, np.array([[0, 1, 1]]))
        np.testing.assert_allclose(d, [np.sqrt(.17), .6, 1., .4])
        with self.assertRaises(ValueError):
            point_mesh_distances(p, v, [])

    def test_pruned_mesh_distances_equal_exhaustive_search(self):
        rng = np.random.default_rng(7)
        v = rng.normal(size=(60, 3))
        v[:3] *= 100
        f = np.arange(60).reshape(-1, 3)
        p = rng.normal(size=(530, 3))
        expected = np.sqrt(np.min([_triangle_d2(p, np.broadcast_to(v[tri], (len(p), 3, 3)))
                                   for tri in f], axis=0))
        np.testing.assert_allclose(point_mesh_distances(p, v, f), expected, atol=1e-12)

    def test_conflicting_resolutions_require_review_within_priority(self):
        def candidate(mode, coarse, fine, supported=True):
            return {"traits": dict(geometry_method=mode, coarse_loss=coarse, selection_loss=fine,
                                   midrib_supported=supported, coarse_fit_passed=True)}
        a = candidate("axis", .3, .2)
        b = candidate("linear", .19, .21)
        c = candidate("smoothed", .01, .01, False)
        best = _select_geometry([c, b, a])["traits"]
        self.assertEqual(best["geometry_method"], "axis")
        self.assertTrue(best["selection_review_required"])
        self.assertEqual(best["selection_rivals"], ["linear"])
        self.assertAlmostEqual(best["selection_margin"], .01)
        solo = _select_geometry([a])["traits"]
        self.assertIsNone(solo["selection_margin"])
        self.assertFalse(solo["selection_review_required"])
