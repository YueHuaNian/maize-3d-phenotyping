"""叶宽观测、单侧下界、先验标定和失败回退。"""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import least_squares

from maize_leaf.morphology import (
    DornbuschBlade, MaizeShapePrior, _width_residual, calibrate_prior_from_leaves,
    extract_width_profile, fit_dornbusch_blade,
)


class WidthObservationTests(unittest.TestCase):
    def test_exact_bin_edges_and_rank(self):
        s = np.r_[np.zeros(50), np.full(50, .5), 1.]
        p = extract_width_profile(s, np.arange(len(s)), 1., n_bins=2)
        np.testing.assert_array_equal(p["bin_counts"], [50, 51])
        np.testing.assert_array_equal(p["uses_extreme"], [True, False])
        self.assertEqual(sum(p["counts"]), len(s))
        small = extract_width_profile(np.linspace(0, 1, 12), np.arange(12), 1.)
        np.testing.assert_array_equal(small["bin_counts"], [6, 6])

    def test_no_mirroring_even_for_very_asymmetric_bilateral_sections(self):
        for left in (.24, .25, .26, .01):
            y = np.repeat([-left, 1.], 25)
            p = extract_width_profile(np.zeros(len(y)), y, 1., n_bins=1)
            self.assertAlmostEqual(p["w_obs"][0], left + 1.)
            self.assertFalse(p["one_sided"][0])

    def test_unobserved_gap_to_axis_is_not_width(self):
        for sign in (1., -1.):
            y = sign * np.linspace(.2, .7, 51)
            p = extract_width_profile(np.zeros(len(y)), y, 1., n_bins=1)
            self.assertAlmostEqual(p["w_obs"][0], .48)
            self.assertTrue(p["one_sided"][0])
        x = np.array([.2, .5, .9, .9])
        np.testing.assert_allclose(_width_residual(x, .5, [1, 1, 1, 0]), [-.3, 0, 0, .4])

    def test_one_sided_sections_do_not_pull_full_curve_inward(self):
        b = DornbuschBlade(1., .14, .36, .62, 1.85, 2.)
        s = np.linspace(.01, .99, 32)
        y = b.width(s)
        missing = (s > .42) & (s < .67)
        y[missing] *= .3
        fit = fit_dornbusch_blade(s, y, 1., allow_tip_completion=False, one_sided=missing)
        np.testing.assert_allclose(fit.width(s), b.width(s), atol=1e-7)
        self.assertEqual(fit.fit_info["data_rank"], 5)

    def test_exhaustion_recorded_and_no_unsupported_length_wins(self):
        def exhausted(*args, **kw):
            return least_squares(*args, **{**kw, "max_nfev": 1})
        with patch("maize_leaf.morphology.least_squares", exhausted):
            fit = fit_dornbusch_blade(np.linspace(.01, .99, 32), np.full(32, .14), 1.)
        self.assertTrue(fit.fit_info["retried"])
        self.assertFalse(fit.fit_info["success"])
        self.assertEqual(fit.length, 1.)
        self.assertEqual(set(fit.fits), {"fixed", "free"})

    def test_invalid_spans_and_empty_measurements(self):
        p = extract_width_profile([.5], [0.], 1.)
        self.assertEqual(p["w_obs"].size, 0)
        with self.assertRaises(ValueError):
            fit_dornbusch_blade([.5], [0.], 1.)
        with self.assertRaises(ValueError):
            extract_width_profile([.5], [np.nan], 1.)


class ShapePriorTests(unittest.TestCase):
    def test_unpenalized_recovery_and_each_plant_gets_one_vote(self):
        groups = {}
        for i in range(-3, 4):
            b = DornbuschBlade(1., .14, .45+.002*i, .42+.006*i, 2.5+.01*i, 2.4+.01*i)
            s = (np.arange(32)+.5)/32
            fit = fit_dornbusch_blade(s, b.width(s), 1., allow_tip_completion=False, regularize=False)
            self.assertFalse(fit.fit_info["bounds"])
            self.assertAlmostEqual(fit.c1, b.c1, places=5)
            groups[str(i)] = [fit]
        prior, report = calibrate_prior_from_leaves(groups)
        self.assertEqual(report["source"], "plant_median_mad")
        self.assertAlmostEqual(prior.xm_mean, .45, places=6)
        self.assertEqual(len(report["folds"]), 7)
        groups["-3"] *= 50
        self.assertEqual(prior, calibrate_prior_from_leaves(groups)[0])

    def test_fallback_for_small_degenerate_or_poorly_predictive_samples(self):
        b = DornbuschBlade(1., .14, .36, .62, 1.85, 2.)
        for groups, reason in [({"one": [b]*50}, "insufficient_plants"),
                               ({i: [b] for i in range(5)}, "zero_dispersion")]:
            prior, report = calibrate_prior_from_leaves(groups)
            self.assertEqual(prior, MaizeShapePrior())
            self.assertEqual(report["reason"], reason)
        groups = {i: [DornbuschBlade(1., .1, .36+.1*i, .62+.16*i, 1.85+.45*i, 2+.55*i)]
                  for i in (-1.5, -.5, .5, 1.5)}
        self.assertEqual(calibrate_prior_from_leaves(groups)[1]["reason"], "no_predictive_gain")
