"""批次隔离、先验缓存与跨阶段来源校验。"""
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from maize_leaf.batch import (
    classification_metadata, hash_files, model_signature, stage_path, traits_metadata,
    verify_viewer_inputs, viewer_paths,
)
from maize_leaf.io import sha256_file, write_json
from maize_leaf.morphology import MaizeShapePrior
from maize_leaf.pipeline import _dataset_prior
from maize_leaf.surface import geometry_frame, prepare_geometry


class BatchTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.models = self.root / "models"
        self.leaf = self.models / "plant_p/leaves/leaf_01_model.npz"
        self.leaf.parent.mkdir(parents=True)
        self.leaf.write_bytes(b"one")
        self.cls = self.root / "classes/leaf_classifications.csv"
        self.cls.parent.mkdir()
        self.cls.write_bytes(b"labels")
        self.index = self.root / "index"
        self.index.mkdir()
        self.default = self.root / "maize_v2"

    def test_stage_paths_never_fall_back_to_an_unrelated_batch(self):
        self.assertEqual(stage_path(self.root, self.leaf, "traits", self.default), self.leaf)
        self.assertEqual(stage_path(self.root, None, "traits", self.default), self.root / "traits")
        for folder, batch in [(self.models, None), (None, self.root)]:
            self.assertEqual(viewer_paths(folder, batch, default_root=self.default),
                             (self.models, self.cls, self.index))
        self.assertEqual(viewer_paths(None, default_root=self.default)[2], self.root / "index_v2")
        other = self.root / "demo"
        self.assertEqual(viewer_paths(other, default_root=self.default)[2], other / "index")
        with self.assertRaises(FileNotFoundError):
            viewer_paths(other, classification_csv=other / "missing.csv", default_root=self.default)

    def test_incomplete_or_changed_models_are_rejected(self):
        signature = model_signature(self.models)
        manifest = self.models / "model_manifest.json"
        write_json(manifest, {"state": "running"})
        with self.assertRaisesRegex(ValueError, "incomplete"):
            model_signature(self.models)
        write_json(manifest, {"state": "complete", "models_sha256": signature})
        self.assertEqual(model_signature(self.models), signature)
        self.leaf.with_name("leaf_01_quality.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "changed"):
            model_signature(self.models)

    def test_classification_index_and_model_digests_are_linked(self):
        sig = model_signature(self.models)
        report = self.cls.with_name("classification_report.json")
        write_json(report, {"models_sha256": sig, "classification_sha256": sha256_file(self.cls)})
        idx = self.index / "index_report.json"
        write_json(idx, {"models_sha256": sig, "input_sha256": {self.cls.name: sha256_file(self.cls)}})
        verify_viewer_inputs(self.models, self.cls, self.index)
        self.leaf.write_bytes(b"another run with the same ID")
        with self.assertRaisesRegex(ValueError, "models and classification"):
            verify_viewer_inputs(self.models, self.cls, self.index)
        self.leaf.write_bytes(b"one")
        self.cls.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Batch mismatch"):
            classification_metadata(self.cls)
        write_json(report, {"models_sha256": sig, "classification_sha256": sha256_file(self.cls)})
        with self.assertRaisesRegex(ValueError, "classification and scores"):
            verify_viewer_inputs(self.models, self.cls, self.index)

    def test_legacy_viewer_checks_neighboring_traits(self):
        traits = self.root / "traits/leaf_traits.csv"
        traits.parent.mkdir()
        traits.write_bytes(b"new")
        write_json(self.cls.with_name("classification_report.json"), {"traits_sha256": "old"})
        with self.assertRaisesRegex(ValueError, "local traits"):
            verify_viewer_inputs(self.models, self.cls, None)

    def test_new_traits_in_an_existing_batch_invalidate_old_scores(self):
        traits = self.root / "traits/leaf_traits.csv"
        traits.parent.mkdir()
        traits.write_bytes(b"first")
        sig = model_signature(self.models)
        write_json(self.cls.with_name("classification_report.json"),
                   {"models_sha256": sig, "traits_sha256": sha256_file(traits)})
        write_json(self.index / "index_report.json",
                   {"models_sha256": sig, "input_sha256": {"leaf_traits.csv": sha256_file(traits)}})
        verify_viewer_inputs(self.models, self.cls, self.index)
        traits.write_bytes(b"second")
        with self.assertRaisesRegex(ValueError, "local traits and classification"):
            verify_viewer_inputs(self.models, self.cls, self.index)
        with self.assertRaisesRegex(ValueError, "local traits and scores"):
            verify_viewer_inputs(self.models, None, self.index)

    def test_companion_traits_and_index_tables_checked(self):
        leaf = self.root / "leaf_traits.csv"
        plant = self.root / "plant_traits.csv"
        leaf.write_bytes(b"leaf")
        plant.write_bytes(b"plant")
        write_json(self.root / "traits_metadata.json",
                   {"output_sha256": hash_files(self.root, (leaf.name, plant.name))})
        plant.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "plant_traits"):
            traits_metadata(leaf)
        write_json(self.index / "index_report.json", {"output_sha256": {"plant_ideotype_index.csv": "old"}})
        (self.index / "plant_ideotype_index.csv").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "plant_ideotype_index"):
            verify_viewer_inputs(self.models, self.cls, self.index)

    def test_prior_cache_invalidates_on_raw_input_or_corruption(self):
        cache = self.root / "cache"
        prior = MaizeShapePrior()
        with patch("maize_leaf.pipeline.calibrate_dataset_prior", return_value=(prior, 7)) as fit:
            def read(key="batch", folder=cache):
                return _dataset_prior([], key, folder, {}, None, None)

            self.assertEqual(read()[2], "miss")
            cached, n, status = read()
            self.assertEqual((status, n, asdict(cached)), ("hit", 7, asdict(prior)))
            self.assertEqual(fit.call_count, 1)
            next(cache.glob("*.json")).write_text("{")
            self.assertEqual(read()[2], "miss")
            self.assertEqual(read("other")[2], "miss")
            self.assertEqual(read(folder=None)[2], "disabled")
            self.assertEqual(fit.call_count, 4)

    def test_geometry_cached_per_leaf_and_seed(self):
        points = np.ones((10, 3))
        cache = {}
        curves = {"initial": (object(), 1., np.zeros(10), None, None)}
        with patch("maize_leaf.surface.clean_leaf_points", return_value=(points, None)) as clean, \
                patch("maize_leaf.surface.midrib_candidates", return_value=(curves, None)) as candidates, \
                patch("maize_leaf.surface.build_normal_aligned_frame") as frame:
            for seed in (9, 9, 10):
                prepare_geometry(points, None, None, cache, seed)
                geometry_frame(cache, ("initial", seed))
            clean.assert_called_once()
            self.assertEqual((candidates.call_count, frame.call_count), (2, 2))
