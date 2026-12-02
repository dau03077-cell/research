"""Unit tests for the independent black-box codeword protocol."""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path


_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_module(name: str, relative_path: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, relative_path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


if "helpers" not in sys.modules:
    package = types.ModuleType("helpers")
    package.__path__ = [os.path.join(_ROOT, "helpers")]
    sys.modules["helpers"] = package
_protocol = _load_module("helpers.codeword_protocol", "helpers/codeword_protocol.py")
_evaluation = _load_module("eval_codeword", "eval_codeword.py")

L = _protocol.L
build_manifest = _protocol.build_manifest
calibrate_distance_threshold = _protocol.calibrate_distance_threshold
derive_codeword = _protocol.derive_codeword
hamming_distance = _protocol.hamming_distance
is_codeword_member = _protocol.is_codeword_member
nearest_codeword = _protocol.nearest_codeword
validate_chain_observation = _protocol.validate_chain_observation
validate_manifest = _protocol.validate_manifest
evaluate_codeword_observations = _evaluation.evaluate_codeword_observations
write_codeword_artifact = _evaluation.write_codeword_artifact
validate_clean_cifar10_paths = _evaluation.validate_clean_cifar10_paths
load_clean_test_loader = _evaluation.load_clean_test_loader
position_diagnostics = _evaluation._position_diagnostics
observed_codeword_from_predictions = _evaluation._observed_codeword_from_predictions


class TestCodewordProtocol(unittest.TestCase):
    def setUp(self):
        self.manifest = build_manifest(
            num_stages=2, num_decoys=4, parent_hash="parent-sha256", min_distance=4, seed=11
        )
        validate_manifest(self.manifest)
        self.entries = self.manifest["entries"]
        self.legal = [entry for entry in self.entries if entry["kind"] == "legal"]
        self.decoys = [entry for entry in self.entries if entry["kind"] == "decoy"]

    def test_minimum_distance_is_enforced(self):
        minimum = self.manifest["min_hamming_distance"]
        for index, left in enumerate(self.entries):
            for right in self.entries[index + 1:]:
                self.assertGreaterEqual(
                    hamming_distance(left["codeword"], right["codeword"]), minimum
                )

    def test_exact_legal_codeword_decodes(self):
        for entry in self.legal:
            result = nearest_codeword(entry["codeword"], self.legal)
            self.assertEqual(result["nearest_identity"], entry["identity"])
            self.assertEqual(result["distance"], 0)
            self.assertFalse(result["ambiguous"])

    def test_single_symbol_error_boundary(self):
        calibration = calibrate_distance_threshold([4, 5, 6, 7], max_fpr=0.25)
        self.assertEqual(calibration["threshold"], 5)
        self.assertTrue(is_codeword_member(4, calibration))
        self.assertFalse(is_codeword_member(5, calibration))

    def test_decoy_distance_is_rejected_at_zero_allowed_fpr(self):
        calibration = calibrate_distance_threshold([4, 5, 6, 7], max_fpr=0.0)
        self.assertEqual(calibration["threshold"], 4)
        self.assertFalse(is_codeword_member(4, calibration))
        self.assertFalse(is_codeword_member(8, calibration))

    def test_degenerate_max_distance_calibration_is_flagged(self):
        calibration = calibrate_distance_threshold([L] * 20, max_fpr=0.05)
        self.assertEqual(calibration["threshold"], L)
        self.assertTrue(calibration["degenerate_null"])
        self.assertIn("any Mt distance < L passes", calibration["calibration_warning"])
        self.assertFalse(is_codeword_member(L, calibration))
        self.assertTrue(is_codeword_member(L - 1, calibration))

    def test_chain_missing_extra_duplicate_and_order_errors(self):
        expected = ["id_0", "id_1"]
        exact = {identity: True for identity in expected}
        self.assertFalse(validate_chain_observation(["id_0"], expected, exact)["ordered_recovery_available"])
        self.assertFalse(validate_chain_observation(["id_0", "id_1", "decoy_0"], expected, exact)["ordered_recovery_available"])
        self.assertFalse(validate_chain_observation(["id_0", "id_0"], expected, exact)["ordered_recovery_available"])
        self.assertFalse(validate_chain_observation(["id_1", "id_0"], expected, exact)["ordered_recovery_available"])
        self.assertTrue(validate_chain_observation(expected, expected, exact)["ordered_recovery_available"])

    def test_evaluation_reports_black_box_metrics_and_m0_only_calibration(self):
        legal_observed = {entry["identity"]: list(entry["codeword"]) for entry in self.legal}
        decoy_observed = {entry["identity"]: list(entry["codeword"]) for entry in self.decoys}
        result = evaluate_codeword_observations(
            self.manifest, legal_observed, decoy_observed, decoy_observed,
            stage=2, max_fpr=0.05, observed_order=["id_0", "id_1"],
        )
        self.assertEqual(result["replay_mode"], "none")
        self.assertEqual(result["active_identity_prefix"], ["id_0", "id_1"])
        self.assertIsNone(result["wm_budget"])
        self.assertEqual(result["margin_weight"], 0.0)
        self.assertEqual(result["margin"], 0.0)
        self.assertFalse(result["margin_enabled"])
        self.assertEqual(result["threshold"]["calibration_source"], "M0_decoy_only")
        self.assertEqual(result["legal_identity_acceptance_rate"], 1.0)
        self.assertEqual(result["complete_prefix_recovery_rate"], 1.0)
        self.assertIsNone(result["latest_authorized_holder_identification_rate"])
        self.assertEqual(result["latest_registered_identity_prefix_recovery_rate"], 1.0)
        self.assertEqual(result["final_attribution_status"], "registered_prefix_recovered_crypto_unverified")
        self.assertEqual(result["chain_status"], "accepted")
        self.assertEqual(result["decoy_fpr"], 0.0)
        self.assertEqual(result["decoy_valid_attribution_rate"], 0.0)
        self.assertFalse(result["feature_prototype_used_as_evidence"])
        self.assertTrue(all("observed_codeword" in row for row in result["mt_decoy_results"]))
        self.assertTrue(all(row["distance"] is not None for row in result["mt_decoy_results"]))
        self.assertTrue(all(row["hamming_distance"] == row["distance"]
                            for row in result["mt_decoy_results"]))

    def test_clean_accuracy_and_artifact_structure(self):
        legal_observed = {entry["identity"]: list(entry["codeword"]) for entry in self.legal}
        decoy_observed = {entry["identity"]: list(entry["codeword"]) for entry in self.decoys}
        result = evaluate_codeword_observations(
            self.manifest, legal_observed, decoy_observed, decoy_observed,
            stage=2, observed_order=["id_0", "id_1"],
            clean_accuracy_m0=81.25, clean_accuracy_mt=82.5,
        )
        self.assertEqual(result["clean_accuracy_m0"], 81.25)
        self.assertEqual(result["clean_accuracy_mt"], 82.5)
        self.assertEqual(result["clean_accuracy_delta"], 1.25)
        self.assertEqual(result["num_stages"], 2)
        result.update({
            "replay_mode": "uniform",
            "active_identity_prefix": ["id_0", "id_1"],
            "wm_budget": 1000,
            "margin_weight": 0.5,
            "margin": 1.0,
            "margin_enabled": True,
        })
        with tempfile.TemporaryDirectory() as temporary:
            output = os.path.join(temporary, "summary.md")
            write_codeword_artifact(result, output, 50, 120, 42)
            text = Path(output).read_text(encoding="utf-8")
            self.assertIn("# K=2 Codeword", text)
            self.assertIn("Current identity: id_1", text)
            self.assertIn("replay_mode: uniform", text)
            self.assertIn("wm_budget: 1000", text)
            self.assertIn("margin_weight: 0.5", text)
            self.assertIn("margin: 1.0", text)
            self.assertIn("margin_enabled: True", text)
            self.assertIn("samples_per_position: 50", text)
            self.assertIn("Clean test accuracy M0: 81.25", text)
            self.assertIn("Final attribution status: `registered_prefix_recovered_crypto_unverified`", text)
            self.assertIn("distance-based FPR", text)
            self.assertIn("Decoy single-identity false acceptance rate: 0.0", text)
            self.assertIn("Cryptographic binding: unverified", text)
            self.assertIn("不能将 distance-based FPR 解释为最终误归因率", text)

    def test_k1_exact_recovery_has_explicit_final_attribution_status(self):
        manifest = build_manifest(
            num_stages=1, num_decoys=4, parent_hash="parent-sha256",
            min_distance=4, seed=17,
        )
        legal = [entry for entry in manifest["entries"] if entry["kind"] == "legal"]
        decoys = [entry for entry in manifest["entries"] if entry["kind"] == "decoy"]
        candidate = {legal[0]["identity"]: list(legal[0]["codeword"])}
        decoy = {entry["identity"]: list(entry["codeword"]) for entry in decoys}
        result = evaluate_codeword_observations(
            manifest, candidate, decoy, decoy, stage=1,
            observed_order=[legal[0]["identity"]],
        )
        self.assertEqual(result["final_attribution_status"], "registered_prefix_recovered_crypto_unverified")
        self.assertEqual(result["chain_status"], "accepted")
        self.assertIsNotNone(result["chain_status"])
        self.assertTrue(result["candidate_results"][0]["valid_attribution"])

    def test_position_diagnostics_json_shape_for_candidates_and_decoys(self):
        raw_candidates = {
            entry["identity"]: [symbol for symbol in entry["codeword"] for _ in range(3)]
            for entry in self.legal
        }
        raw_decoys = {
            entry["identity"]: [symbol for symbol in entry["codeword"] for _ in range(3)]
            for entry in self.decoys
        }
        observed_candidates = {
            identity: [raw[position * 3] for position in range(L)]
            for identity, raw in raw_candidates.items()
        }
        observed_decoys = {
            identity: [raw[position * 3] for position in range(L)]
            for identity, raw in raw_decoys.items()
        }
        result = evaluate_codeword_observations(
            self.manifest, observed_candidates, observed_decoys, observed_decoys,
            stage=2, candidate_position_predictions=raw_candidates,
            mt_decoy_position_predictions=raw_decoys,
            observed_order=["id_0", "id_1"],
        )
        for row in result["candidate_results"] + result["mt_decoy_results"]:
            self.assertEqual(len(row["position_predictions"]), L)
            self.assertEqual(len(row["position_prediction_histograms"]), L)
            self.assertEqual(len(row["position_accuracy"]), L)
            self.assertEqual(row["position_predictions"][0], [row["expected_codeword"][0]] * 3)
            self.assertEqual(row["position_prediction_histograms"][11]["position_index"], 11)
            self.assertEqual(row["position_prediction_histograms"][11]["human_position"], 12)
            self.assertEqual(row["position_accuracy"][13]["human_position"], 14)
            self.assertEqual(row["position_index_base"], 0)
            self.assertEqual(row["human_position_base"], 1)

    def test_manifest_length_is_only_a_length_and_does_not_break_diagnostics(self):
        predictions = [2] * (self.manifest["length"] * 3)
        observed = observed_codeword_from_predictions(predictions, self.manifest["length"])
        self.assertEqual(len(observed), 16)
        diagnostics = position_diagnostics(predictions, self.legal[0]["codeword"])
        self.assertEqual(len(diagnostics["observed_codeword"]), 16)
        self.assertEqual(len(diagnostics["position_predictions"]), 16)

    def test_distance_acceptance_is_not_valid_attribution_for_collapsed_output(self):
        legal_observed = {entry["identity"]: [6] * L for entry in self.legal}
        decoy_observed = {entry["identity"]: [6] * L for entry in self.decoys}
        result = evaluate_codeword_observations(
            self.manifest, legal_observed, decoy_observed, decoy_observed,
            stage=2, max_fpr=0.05, observed_order=[],
        )
        self.assertTrue(all(not row["exact_codeword_match"] for row in result["candidate_results"]))
        self.assertTrue(all(not row["valid_attribution"] for row in result["candidate_results"]))
        self.assertEqual(result["legal_valid_attribution_rate"], 0.0)

    def test_codeword_derivation_is_deterministic(self):
        commitment = self.legal[0]["commitment"]
        self.assertEqual(derive_codeword(commitment), derive_codeword(commitment))
        self.assertEqual(len(derive_codeword(commitment)), L)


class TestCodewordDatasetIsolation(unittest.TestCase):
    def test_invalid_clean_cifar_root_is_rejected_without_download(self):
        with tempfile.TemporaryDirectory() as temporary:
            missing = os.path.join(temporary, "missing")
            with self.assertRaisesRegex(FileNotFoundError, "allow-clean-data-download"):
                validate_clean_cifar10_paths(missing, missing)

            # Download remains an explicit opt-in for torchvision.
            validate_clean_cifar10_paths(
                missing, missing, allow_clean_data_download=True
            )

    def test_clean_loader_passes_explicit_paths_unchanged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "cifar-root"
            base = root / "cifar-10-batches-py"
            base.mkdir(parents=True)
            for name in ["data_batch_1", "data_batch_2", "data_batch_3",
                         "data_batch_4", "data_batch_5", "test_batch"]:
                (base / name).write_bytes(b"fixture")
            calls = []
            sentinel = object()

            def fake_getdataloader(*args):
                calls.append(args)
                return object(), sentinel, 10

            result = load_clean_test_loader(
                str(root), str(root), 23, dataloader_factory=fake_getdataloader
            )
            self.assertIs(result, sentinel)
            self.assertEqual(calls, [("cifar10", str(root), str(root), 23)])

    def test_generated_dataset_has_disjoint_pixel_md5_and_compatible_labels(self):
        try:
            import numpy  # noqa: F401
            from PIL import Image  # noqa: F401
            from helpers.make_codeword_trigger_sets import generate_codeword_datasets
        except Exception as exc:  # pragma: no cover - dependency guard
            self.skipTest(str(exc))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = build_manifest(1, 2, "parent", min_distance=4, seed=3)
            result = generate_codeword_datasets(
                manifest, str(root / "train"), str(root / "query"), str(root / "decoy"),
                seed=3, samples_per_position=1,
            )
            self.assertTrue(result["datasets"]["global"]["physical_roots_distinct"])
            self.assertEqual(
                result["datasets"]["global"]["pixel_md5_unique_count"],
                result["datasets"]["global"]["pixel_md5_total_count"],
            )
            all_hashes = []
            for split in ("train", "query", "decoy"):
                for identity in result["datasets"][split]["identities"]:
                    self.assertEqual(identity["images"], L)
                    self.assertEqual(identity["labels"], L)
                    labels = (root / split / identity["directory"] / "labels.txt").read_text().split()
                    self.assertEqual(len(labels), L)
                    all_hashes.extend(item["pixel_md5"] for item in identity["image_records"])
            self.assertEqual(len(all_hashes), len(set(all_hashes)))
            self.assertEqual(len(all_hashes), 4 * L)


if __name__ == "__main__":
    unittest.main(verbosity=2)
