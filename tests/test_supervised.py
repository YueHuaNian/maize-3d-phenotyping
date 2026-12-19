"""按株嵌套选参、模型回读及两种分类器的重新判类。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from maize_leaf.classification import (
    CLASS_NAMES, DEFAULT_POSE_POLICY, PRIMARY_FEATURES, feature_matrix, lopo_validate, predict_prototypes,
)
from maize_leaf.io import write_csv
from maize_leaf.pose_validation import reclassifiers
from maize_leaf.supervised import LDA_FEATURES, apply_lda, load_labels, paired_holdout, train_lda


class GroupedPoseTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "labels.csv"
        self.rows, self.manual = [], []
        rng = np.random.default_rng(421)
        for p in range(5):
            for lid, label in enumerate((0, 1, 1, 2), 1):
                x = rng.normal(label * .2 + .25, .035, 5)
                self.rows.append({"plant_id": f"p{p}", "leaf_id": lid, **dict(zip(PRIMARY_FEATURES, x))})
                self.manual.append({"plant_id": f"plant_p{p}", "leaf_id": lid, "manual_label": label})
        write_csv(self.path, self.manual[::-1])
        self.y = load_labels(self.rows, self.path)
        self.plants = np.array([r["plant_id"] for r in self.rows])
        self.x = feature_matrix(self.rows, LDA_FEATURES)

    def test_paired_comparison_uses_only_held_out_predictions(self):
        rows = [dict(plant_id=f"p{i}", leaf_id=2, cluster_kmeans="expanded",
                     cluster_kmeans_lopo_oof=CLASS_NAMES[k], cluster_lda=CLASS_NAMES[a],
                     lda_prediction="held_out")
                for i, (k, a) in enumerate([(1, 1), (1, 0), (2, 1), (0, 2), (0, 1)])]
        self.assertEqual(paired_holdout(rows, [1] * 5), {
            "both_match": 1, "kmeans_only": 1, "lda_only": 2, "neither_match": 1,
            "unmatched_leaves": [{"plant_id": "p3", "leaf_id": 2}],
        })
        rows[0]["lda_prediction"] = "full"
        with self.assertRaisesRegex(ValueError, "held-out"):
            paired_holdout(rows, [1] * 5)

    def test_held_out_plant_cannot_change_its_own_model(self):
        first = train_lda(self.rows, self.y, self.path)
        self.manual[0]["manual_label"] = 2
        write_csv(self.path, self.manual)
        changed = [dict(row) for row in self.rows]
        changed[1]["relative_height"] = .999
        second = train_lda(changed, load_labels(changed, self.path), self.path)
        self.assertEqual(first["folds"]["p0"], second["folds"]["p0"])
        self.assertNotEqual(first["full"], second["full"])
        self.assertEqual(first["features"], PRIMARY_FEATURES[1:])
        self.assertNotIn("stem_leaf_angle_deg", first["features"])

    def test_model_roundtrip_reuses_folds_and_unseen_plants_use_full_fit(self):
        original = train_lda(self.rows, self.y, self.path)
        restored = json.loads(json.dumps(original))
        p = apply_lda(self.x, self.plants, original)
        np.testing.assert_allclose(p, apply_lda(self.x, self.plants, restored))
        np.testing.assert_allclose(p.sum(axis=1), 1.)
        np.testing.assert_allclose(apply_lda(self.x[:1], ["new"], restored),
                                   apply_lda(self.x[:1], ["p0"], original, full=True))
        np.testing.assert_allclose(apply_lda(self.x[:1], ["plant_p0"], restored), p[:1])
        for row, label in zip(self.rows, p.argmax(axis=1)):
            row["pose_class"] = CLASS_NAMES[label]
        report = {"pose_method": "lda", "lda": restored}
        predictors = reclassifiers(report, self.rows, self.path)
        for name in ("reclassify", "refit"):
            np.testing.assert_array_equal(predictors[name](self.rows), p.argmax(axis=1))
        self.assertEqual(list(reclassifiers(report, self.rows)), ["reclassify"])
        broken = json.loads(json.dumps(restored))
        broken["full"]["coefficients_standardized"] = [[1., 1., 1., 1.]]
        with self.assertRaisesRegex(ValueError, "coefficients"):
            apply_lda(self.x[:1], ["unseen"], broken)
        self.path.write_text("changed")
        with self.assertRaisesRegex(ValueError, "manual labels"):
            reclassifiers(report, self.rows, self.path)

    def test_invalid_labels_and_insufficient_training_plants(self):
        self.assertEqual(self.y.tolist(), [0, 1, 1, 2] * 5)
        for data, error in [(self.manual[1:], "same unique"), (self.manual + [self.manual[0]], "Duplicate"),
                            ([dict(self.manual[0], manual_label=3)], "0/1/2")]:
            write_csv(self.path, data)
            with self.assertRaisesRegex(ValueError, error):
                load_labels(self.rows, self.path)
        with self.assertRaisesRegex(ValueError, "three plants per class"):
            train_lda(self.rows[:8], self.y[:8], self.path)

    def test_frozen_and_refitted_kmeans_reproduce_weighted_baseline(self):
        x = feature_matrix(self.rows)
        fit = lopo_validate(x, self.plants, PRIMARY_FEATURES, seed=41, n_perm=2,
                            feature_weights=[1, 1, 1, 0, .25], decision_policy=DEFAULT_POSE_POLICY)
        spec = {"features": PRIMARY_FEATURES, "decision_policy": DEFAULT_POSE_POLICY,
                "feature_distance_weights": fit["feature_weights"].tolist(),
                "centers_weighted_scaled": fit["centers_scaled"].tolist(),
                "scaler_median": fit["scaler_median"].tolist(), "scaler_iqr": fit["scaler_iqr"].tolist()}
        for row, label in zip(self.rows, fit["full_labels"]):
            row["pose_class"] = CLASS_NAMES[label]
        np.testing.assert_array_equal(predict_prototypes(x, self.plants, spec)[0], fit["full_labels"])
        report = {"primary_model": spec, "seed": 41}
        predictors = reclassifiers(report, self.rows)
        np.testing.assert_array_equal(predictors["refit"](self.rows), fit["full_labels"])
        report["model_report_sha256"] = "frozen"
        self.assertNotIn("refit", reclassifiers(report, self.rows))
        self.rows[0]["pose_class"] = CLASS_NAMES[(int(fit["full_labels"][0]) + 1) % 3]
        with self.assertRaisesRegex(ValueError, "does not reproduce"):
            reclassifiers(report, self.rows)
