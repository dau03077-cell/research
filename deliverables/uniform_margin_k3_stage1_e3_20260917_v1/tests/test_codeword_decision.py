"""Regression tests: no model forwards, training, image generation or datasets."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from codeword_decision import decide_identity, score_identity_decision
from reevaluate_codeword_json import recompute
from verify_uniform_lineage import compare_link
from tests.test_codeword_protocol import build_manifest, evaluate_codeword_observations


class TestOutputDecision(unittest.TestCase):
    def setUp(self):
        self.registry = [
            {"identity": "id_0", "stage": 1, "codeword": [0] * 16},
            {"identity": "id_1", "stage": 2, "codeword": [1] * 16},
        ]
        self.threshold = {"threshold": 14, "threshold_comparator": "strict_lt", "calibration_source": "M0_decoy_only"}

    def decide(self, observed, registry=None):
        return decide_identity(observed, registry or self.registry, ["id_0"], self.threshold)

    def test_exact_decoy_is_accepted_and_counted_as_single_identity_error(self):
        result = self.decide([0] * 16)
        self.assertTrue(result["single_identity_accepted"])
        self.assertTrue(result["unique_exact_legal_match"])
        self.assertEqual(result["accepted_identity"], "id_0")
        self.assertTrue(score_identity_decision(result, None)["single_identity_false_acceptance"])
        self.assertEqual(result["cryptographic_binding_status"], "unverified")

    def test_distance_only_does_not_accept_identity(self):
        result = self.decide([2] + [0] * 15)
        self.assertTrue(result["distance_based_acceptance"])
        self.assertFalse(result["unique_exact_legal_match"])
        self.assertFalse(result["single_identity_accepted"])

    def test_inactive_exact_match_is_recorded_but_not_accepted(self):
        result = self.decide([1] * 16)
        self.assertTrue(result["distance_based_acceptance"])
        self.assertTrue(result["unique_exact_legal_match"])
        self.assertFalse(result["active_identity_scope_satisfied"])
        self.assertFalse(result["verifiable_authorization_conditions_satisfied"])
        self.assertFalse(result["single_identity_accepted"])

    def test_nearest_tie_is_conflict_not_acceptance(self):
        result = self.decide([0] * 8 + [1] * 8)
        self.assertTrue(result["distance_condition_passed"])
        self.assertTrue(result["ambiguous_nearest"])
        self.assertFalse(result["distance_based_acceptance"])
        self.assertFalse(result["single_identity_accepted"])

    def test_duplicate_exact_codewords_are_not_resolved_using_active_scope(self):
        registry = copy.deepcopy(self.registry)
        registry[1]["codeword"] = [0] * 16
        result = self.decide([0] * 16, registry)
        self.assertEqual(result["exact_matching_legal_identities"], ["id_0", "id_1"])
        self.assertFalse(result["unique_exact_legal_match"])
        self.assertFalse(result["single_identity_accepted"])

    def test_truth_changes_only_error_statistics(self):
        decision = self.decide([0] * 16)
        snapshot = copy.deepcopy(decision)
        self.assertFalse(score_identity_decision(decision, "id_0")["single_identity_false_acceptance"])
        self.assertTrue(score_identity_decision(decision, None)["single_identity_false_acceptance"])
        self.assertTrue(score_identity_decision(decision, "id_1")["single_identity_false_acceptance"])
        self.assertEqual(decision, snapshot)
        registry = [dict(row, kind="decoy") for row in self.registry]
        self.assertEqual(self.decide([0] * 16, registry), decision)

    def test_exact_match_must_also_pass_strict_threshold(self):
        threshold = dict(self.threshold, threshold=0)
        result = decide_identity([0] * 16, self.registry, ["id_0"], threshold)
        self.assertTrue(result["unique_exact_legal_match"])
        self.assertFalse(result["single_identity_accepted"])

    def source(self):
        return {"num_stages": 2, "stage": 1, "threshold": self.threshold,
                "active_identity_prefix": ["id_0"], "decoy_valid_attribution_rate": 0.0,
                "candidate_results": [dict(row, expected_codeword=row["codeword"], observed_codeword=row["codeword"]) for row in self.registry],
                "mt_decoy_results": [{"identity": "decoy_0", "observed_codeword": [0]*16,
                                      "position_predictions": [[0]*3 for _ in range(16)]}]}

    def test_raw_recompute_and_no_invented_full_chain_even_for_k1(self):
        source = self.source()
        source["mt_decoy_results"][0]["observed_codeword"] = [2] * 16
        result = recompute(source)
        self.assertTrue(result["mt_decoy_results"][0]["saved_aggregate_disagrees"])
        self.assertEqual(result["metrics"]["decoy_single_identity_false_acceptance"]["rate"], 1.0)
        self.assertEqual(result["metrics"]["full_chain_false_attribution"]["trials"], 0)
        self.assertIsNone(result["metrics"]["full_chain_false_attribution"]["rate"])
        source["num_stages"] = 1
        source["candidate_results"] = source["candidate_results"][:1]
        self.assertIsNone(recompute(source)["metrics"]["full_chain_false_attribution"]["rate"])

    def test_offline_recompute_matches_live_shared_decisions(self):
        manifest = build_manifest(2, 4, "parent", seed=19)
        legal = [r for r in manifest["entries"] if r["kind"] == "legal"]
        decoys = [r for r in manifest["entries"] if r["kind"] == "decoy"]
        candidates = {r["identity"]: r["codeword"] for r in legal}
        null = {r["identity"]: r["codeword"] for r in decoys}
        attacks = {r["identity"]: legal[0]["codeword"] for r in decoys}
        live = evaluate_codeword_observations(manifest, candidates, null, attacks, stage=1)
        self.assertEqual(live["decoy_valid_attribution_rate"], 1.0)
        self.assertTrue(live["mt_decoy_results"][0]["single_identity_false_acceptance"])
        self.assertIsNone(live["candidate_results"][0]["commitment_match"])
        self.assertFalse(live["candidate_results"][1]["single_identity_accepted"])
        self.assertIsNone(live["full_chain_false_attribution_rate"])
        self.assertEqual(recompute(live)["metrics"], live["decision_metrics"])
        # Relabel a legal challenge as decoy: final identity decision must not change.
        a, b = live["candidate_results"][0], live["mt_decoy_results"][0]
        keys = decide_identity(legal[0]["codeword"], legal, ["id_0"], live["threshold"])
        self.assertEqual({k: a[k] for k in keys}, {k: b[k] for k in keys})

    def test_missing_predictions_or_registry_fails_explicitly(self):
        source = self.source()
        source["mt_decoy_results"] = [{"identity": "decoy_0"}]
        with self.assertRaisesRegex(ValueError, "missing raw predictions"):
            recompute(source)
        source = self.source()
        source["candidate_results"].pop()
        with self.assertRaisesRegex(ValueError, "complete legal registry"):
            recompute(source)

    def test_missing_declared_count_allows_only_conditional_registry_recompute(self):
        source = self.source()
        del source["num_stages"]
        result = recompute(source)
        self.assertIsNone(result["num_stages"])
        self.assertIn("unverified_missing_num_stages", result["registry_completeness_status"])
        self.assertEqual(result["metrics"]["decoy_single_identity_false_acceptance"]["count"], 1)

    def test_cli_preserves_source_records_hash_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = root / "input"
            inputs.mkdir()
            source = inputs / "source.json"
            content = json.dumps(self.source()).encode()
            source.write_bytes(content)
            output = root / "output"
            cmd = [sys.executable, "-B", "reevaluate_codeword_json.py", "--input-dir", str(inputs), "--output-dir", str(output)]
            subprocess.run(cmd, check=True, capture_output=True)
            data = json.loads((output / "source.json").read_text())
            self.assertEqual(data["provenance"]["source_sha256"], hashlib.sha256(content).hexdigest())
            self.assertEqual(source.read_bytes(), content)
            original = (output / "source.json").read_bytes()
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            self.assertEqual((output / "source.json").read_bytes(), original)


class TestLineageHashAudit(unittest.TestCase):
    def test_matching_names_cannot_override_mismatching_bytes_or_ledger(self):
        metadata = {"stage": 2, "identity": "id_1", "replay_mode": "uniform", "replay_used": True,
                    "active_identity_prefix": ["id_0", "id_1"], "base_checkpoint_sha256": "actual-v2"}
        ledger = dict(metadata, checkpoint_sha256="actual-stage2")
        self.assertTrue(compare_link("actual-v2", "actual-stage2", metadata, ledger, 2)["passed"])
        self.assertFalse(compare_link("actual-v1", "actual-stage2", metadata, ledger, 2)["passed"])
        ledger["base_checkpoint_sha256"] = "actual-v1"
        self.assertFalse(compare_link("actual-v2", "actual-stage2", metadata, ledger, 2)["passed"])


if __name__ == "__main__":
    unittest.main()
