"""原始扫描、分类表与评分表的配对检查。"""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

from maize_leaf.io import discover, load_pair, write_csv
from maize_leaf.pipeline import run


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("compute_index", ROOT / "scripts/compute_index.py")
index = importlib.util.module_from_spec(spec)
spec.loader.exec_module(index)


class PairedScanTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.txt = self.root / "p.txt"
        self.csv = self.root / "p.csv"
        self.txt.write_text("//X Y Z R G B Nx Ny Nz\n2\n0 1 2 10 11 12 0 0 2\n3 4 5 13 14 15 0 2 0\n")
        self.csv.write_text("X,Y,Z,semantic\n0,1,2,0\n3,4,5,1\n")

    def test_reordered_columns_optional_fields_and_single_point(self):
        self.csv.write_text("semantic,Y,unused,X,Z\n0,1,other,0,2\n1,4,other,3,5\n", encoding="utf-8-sig")
        plant = load_pair(*discover(self.root)[0])
        np.testing.assert_array_equal(plant.xyz, [[0, 1, 2], [3, 4, 5]])
        np.testing.assert_array_equal(plant.labels, [0, 1])
        np.testing.assert_array_equal(plant.normals, [[0, 0, 1], [0, 1, 0]])
        self.txt.write_text("//X Y Z R G B\n1\n3 4 5 13 14 15\n")
        self.csv.write_text("X,Y,Z,semantic\n3,4,5,1\n")
        plant = load_pair(*discover(self.root)[0])
        self.assertIsNone(plant.normals)
        self.assertEqual(plant.xyz.shape, (1, 3))
        np.testing.assert_array_equal(plant.rgb, [[13, 14, 15]])

    def test_ambiguous_filenames(self):
        sub = self.root / "other"
        sub.mkdir()
        for p in (self.txt, self.csv):
            duplicate = sub / p.name
            duplicate.write_bytes(p.read_bytes())
            with self.assertRaisesRegex(ValueError, "Ambiguous input pair for p"):
                discover(self.root)
            duplicate.unlink()

    def test_misaligned_and_invalid_labels(self):
        for rows, error in [
            ("3,4,5,1\n0,1,2,0", "coordinate mismatch at point 1"),
            ("0,1,2,0", "point count mismatch"),
            ("0,1,2,0\n3,4,5,1.5", "finite integers"),
            ("0,1,2,0\n3,4,5,nan", "finite integers"),
            ("0,1,2,0\nnan,4,5,1", "XYZ and RGB"),
        ]:
            self.csv.write_text(f"X,Y,Z,semantic\n{rows}\n")
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, error):
                load_pair("p", self.txt, self.csv)

    def test_unknown_selection_preserves_existing_results(self):
        out = self.root / "output"
        out.mkdir()
        summary = out / "traits.csv"
        summary.write_text("prior results")
        with self.assertRaises(FileNotFoundError):
            run(self.root, out, plant_name="unknown")
        with self.assertRaisesRegex(ValueError, "no points for leaf 7"):
            run(self.root, out, plant_name="p", leaf_id=7)
        self.assertEqual(list(out.iterdir()), [summary])
        self.assertEqual(summary.read_text(), "prior results")

    def test_unrelated_models_are_detected_before_writing(self):
        out = self.root / "out"
        stale = out / "plant_p/leaves/leaf_03_model.npz"
        stale.parent.mkdir(parents=True)
        stale.write_bytes(b"old")
        with self.assertRaisesRegex(ValueError, "other leaves"):
            run(self.root, out)
        self.assertEqual(stale.read_bytes(), b"old")
        self.assertFalse((out / "model_manifest.json").exists())


class ScoringInputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.classes = self.root / "leaf_classifications.csv"
        self.leaf = {"plant_id": "p", "leaf_id": 1, "stem_rel_height": 0.7}
        write_csv(self.root / "leaf_traits.csv", [self.leaf])
        write_csv(self.root / "plant_traits.csv", [{"plant_id": "p"}])
        write_csv(self.root / "plant_envelopes.csv", [{"plant_id": "p"}])
        write_csv(self.classes, [{**self.leaf, "cluster_kmeans": "expanded"}])

    def test_mismatched_plants_and_duplicate_leaves(self):
        _, _, joined, _ = index.load_joined_inputs(self.root, self.classes)
        self.assertEqual(joined[0]["relative_height"], "0.7")
        write_csv(self.root / "leaf_traits.csv", [self.leaf, self.leaf])
        with self.assertRaisesRegex(ValueError, "Duplicate leaf"):
            index.load_joined_inputs(self.root, self.classes)
        write_csv(self.root / "plant_envelopes.csv", [{"plant_id": "q"}])
        with self.assertRaisesRegex(ValueError, "plant_envelopes"):
            index.load_joined_inputs(self.root, self.classes)

    def test_unknown_class_is_not_counted_as_a_valid_leaf(self):
        write_csv(self.classes, [{**self.leaf, "cluster_kmeans": "unlabeled"}])
        with self.assertRaisesRegex(ValueError, "Unknown cluster_kmeans"):
            index.load_joined_inputs(self.root, self.classes)

    def test_extra_classes_and_same_ids_with_changed_features_are_rejected(self):
        first = {**self.leaf, "cluster_kmeans": "expanded"}
        write_csv(self.classes, [first, {**first, "leaf_id": 2}])
        with self.assertRaisesRegex(ValueError, "Unexpected classification"):
            index.load_joined_inputs(self.root, self.classes)
        write_csv(self.classes, [{**first, "relative_height": .3}])
        with self.assertRaisesRegex(ValueError, "relative_height"):
            index.load_joined_inputs(self.root, self.classes)

    def test_lda_selection_preserves_kmeans_input_column(self):
        write_csv(self.classes, [{**self.leaf, "cluster_kmeans": "expanded", "cluster_lda": "drooping",
                                  "pose_method": "lda", "pose_class": "drooping"}])
        _, _, joined, _ = index.load_joined_inputs(self.root, self.classes)
        self.assertEqual(joined[0]["cluster_kmeans"], "expanded")
        self.assertEqual(joined[0]["pose_class"], "drooping")
