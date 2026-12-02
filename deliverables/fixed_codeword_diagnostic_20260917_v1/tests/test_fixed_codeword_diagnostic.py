"""Diagnostic tests: metadata/numeric fixtures only; never create images or train."""
import copy
import importlib.util
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import diagnose_fixed_codeword_models as d


def sample(target=0, identity="id_0", split="query", number=0):
    return {"identity": identity, "position": 5, "split": split, "file_id": "%s/%s/%d" % (split, identity, number),
            "relative_path": "id_0/pics/pos_04_sample_%03d.png" % number, "file_sha256": "fixture",
            "sample_index": number, "target_label": target, "loaded_label": target}


def scores(winner, value=2):
    values = [0.0] * 10
    values[winner] = float(value)
    return values


class DiagnosticTests(unittest.TestCase):
    def test_logit_formulas_and_tie_rule(self):
        logits = [-2, 3, 1, -1, 0, 4, 2, -3, .5, -.5]
        result = d.logit_metrics(logits, 1, 5)
        self.assertEqual(result["prediction"], 5)
        self.assertEqual(result["target_minus_max_nontarget"], -1)
        self.assertEqual(result["target_minus_id2_symbol"], -1)
        self.assertFalse(result["correct"])
        self.assertEqual(d.logit_metrics([0] * 10, 6, 1)["prediction"], 0)

    def test_equal_id2_symbol_is_excluded_not_zero_gap(self):
        pair = d.pair_sample(sample(target=1), scores(1), scores(1), 1)
        row = d.summarize_position([pair])
        self.assertFalse(pair["id2_comparison_eligible"])
        self.assertIsNone(pair["stage2"]["target_minus_id2_symbol"])
        self.assertIsNone(pair["id2_gap_delta"])
        self.assertIsNone(row["stage2"]["id2_gap"])

    def test_paired_transitions_and_denominators(self):
        # Correct->wrong, correct->correct, wrong->correct, wrong->wrong.
        transitions = [(0, 5), (0, 0), (5, 0), (5, 5)]
        pairs = [d.pair_sample(sample(number=i), scores(a), scores(b, 3), 5) for i, (a, b) in enumerate(transitions)]
        row = d.summarize_position(pairs)
        self.assertEqual(row["stage2"]["image_accuracy"], .5)
        self.assertEqual(row["stage3"]["image_accuracy"], .5)
        self.assertEqual(row["correct_to_wrong_fraction_all_samples"], .25)
        self.assertEqual(row["correct_to_wrong_fraction_stage2_correct"], .5)
        self.assertEqual(row["wrong_to_correct_count"], 1)
        self.assertEqual(pairs[0]["target_gap_delta"], -5)

    def test_no_initial_correct_has_null_conditional_fraction(self):
        row = d.summarize_position([d.pair_sample(sample(), scores(5), scores(5), 5)])
        self.assertEqual(row["correct_to_wrong_fraction_all_samples"], 0)
        self.assertIsNone(row["correct_to_wrong_fraction_stage2_correct"])

    def test_inactive_id2_not_classified_as_retention_failure(self):
        a = d.summarize_position([d.pair_sample(sample(identity="id_2", split="train"), scores(0), scores(5), 0)])
        b = d.summarize_position([d.pair_sample(sample(identity="id_2", split="query"), scores(0), scores(5), 0)])
        self.assertFalse(a["stage2_identity_active"])
        self.assertIn("not a retention", d.compare_splits(a, b)["descriptive_evidence"])

    def test_both_split_and_query_only_declines_are_distinguished(self):
        train = d.summarize_position([d.pair_sample(sample(split="train"), scores(0), scores(0), 5)])
        query = d.summarize_position([d.pair_sample(sample(), scores(0), scores(5), 5)])
        row = d.compare_splits(train, query)
        self.assertIn("not causal proof", row["descriptive_evidence"])
        train["accuracy_delta_pp"] = -10
        self.assertIn("both fixed train", d.compare_splits(train, query)["descriptive_evidence"])

    def test_logits_nonfinite_wrong_shape_and_duplicate_pairs_rejected(self):
        for values in ([0] * 9, [0] * 9 + [math.nan], [0] * 9 + [math.inf]):
            with self.assertRaises(ValueError):
                d.logit_metrics(values, 0, 5)
        pair = d.pair_sample(sample(), scores(0), scores(5), 5)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            d.summarize_position([pair, pair])

    def test_marker_semantics_can_fail_even_when_bytes_are_unchanged(self):
        # A coordinate accessor simulates the observed patch; no image/raster is created.
        wrong_colour = (9, 20, 76)  # symbol5, while manifest asks for symbol0.
        def accessor(x, y):
            return wrong_colour if y < 10 else (255, 255, 255)
        evidence = d.marker_evidence(accessor, 4, 0)
        self.assertEqual(evidence["decoded_marker_symbol"], 5)
        self.assertFalse(evidence["target_marker_consistent"])
        self.assertTrue(evidence["position_marker_consistent"])

    def test_expected_marker_rules_for_all_48_codeword_positions(self):
        codewords = [
            [7,8,9,9,0,6,9,1,1,8,9,9,1,0,7,8],
            [1,2,2,6,4,3,9,6,1,4,7,2,3,7,0,2],
            [4,4,0,5,5,0,5,1,5,2,4,1,5,0,7,4],
        ]
        for code in codewords:
            for position, target in enumerate(code):
                colour = (target * 53 % 256, (target * 97 + 47) % 256, (target * 151 + 89) % 256)
                x0 = 2 + position * 28 // 16
                x1 = max(x0, min(29, 2 + (position + 1) * 28 // 16 - 1))
                def pixels(x, y):
                    self.assertLessEqual(x0, x)
                    self.assertLessEqual(x, x1)
                    return colour if 2 <= y <= 6 else (255, 255, 255)
                evidence = d.marker_evidence(pixels, position, target)
                self.assertTrue(evidence["target_marker_consistent"])
                self.assertTrue(evidence["position_marker_consistent"])

    def test_position_marker_failure_is_separate_from_symbol(self):
        result = d.marker_evidence(lambda x, y: (0,47,89) if y < 10 else (0,0,0), 4, 0)
        self.assertTrue(result["target_marker_consistent"])
        self.assertFalse(result["position_marker_consistent"])

    def test_ambiguous_and_missing_paths_fail_without_guessing(self):
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            with self.assertRaisesRegex(ValueError, "exactly one"):
                d.locate_experiment(project)
            a, b = project / "runs" / d.EXPERIMENT, project / d.EXPERIMENT
            a.mkdir(parents=True)
            self.assertEqual(d.locate_experiment(project), a.resolve())
            b.mkdir()
            with self.assertRaisesRegex(ValueError, "found 2"):
                d.locate_experiment(project)
            self.assertEqual(d.locate_experiment(project, b), b.resolve())
            with self.assertRaises(ValueError):
                d.one_path([a / "a.t7", a / "b.t7"], "checkpoint")

    def test_output_refuses_existing_empty_or_protected_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            data.mkdir()
            with self.assertRaises(ValueError):
                d.reserve_output(data / "output", [data])
            out = d.reserve_output(root / "new", [data])
            with self.assertRaises(FileExistsError):
                d.reserve_output(out, [data])
            self.assertFalse((data / "output").exists())

    def test_manifest_path_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            for value in ("../x.png", "/old/absolute.png", "C:\\old\\x.png"):
                with self.assertRaises(ValueError):
                    d.contained(Path(temporary), value)

    def test_layout_checks_actual_loaded_labels_and_position_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            identity = root / "id_0"
            identity.mkdir()
            (identity / "labels.txt").write_text("0\n" * 3200, encoding="utf-8")
            entry = {"identity": "id_0", "directory": "id_0", "codeword": [0] * 16}
            records = [{"path": "id_0/pics/pos_%02d_sample_%03d.png" % (p, s), "file_md5": "fixture", "pixel_md5": "fixture"}
                       for p in range(16) for s in range(200)]
            detail = {"identity": "id_0", "directory": "id_0", "images": 3200, "labels": 3200, "image_records": records}
            loaded = [(str(root / r["path"]), 0) for r in records]
            planned, _ = d.identity_layout(root, entry, detail, loaded)
            self.assertTrue(all(r["label_binding_consistent"] for r in planned))
            loaded[800] = (loaded[800][0], 5)
            planned, _ = d.identity_layout(root, entry, detail, loaded)
            self.assertFalse(planned[800]["label_binding_consistent"])
            self.assertEqual(planned[800]["position"], 5)
            loaded[0], loaded[1] = loaded[1], loaded[0]
            with self.assertRaisesRegex(ValueError, "order mismatch"):
                d.identity_layout(root, entry, detail, loaded)

    def test_changed_input_bytes_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fixture.txt"
            path.write_text("before")
            watched = {str(path): d.file_sha(path)}
            d.verify_unchanged(watched)
            path.write_text("after")
            with self.assertRaisesRegex(ValueError, "changed"):
                d.verify_unchanged(watched)

    def test_checkpoint_hash_mismatch_rejected_before_deserialization(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "stage2/checkpoint"
            ledger = root / "stage2/ledger"
            checkpoint.mkdir(parents=True)
            ledger.mkdir(parents=True)
            (checkpoint / "fixture.t7").write_bytes(b"not the pinned checkpoint")
            (ledger / "fixture.jsonl").write_text("{}")
            runtime = Mock()
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                d.prepare_models(root, {}, runtime)
            runtime.load.assert_not_called()

    def test_report_discloses_eval_preprocessing_and_uncalibrated_scores(self):
        train = d.summarize_position([d.pair_sample(sample(split="train"), scores(0), scores(5), 5)])
        query = d.summarize_position([d.pair_sample(sample(), scores(0), scores(5), 5)])
        report = d.render_report({"positions": [train, query], "train_query_comparison": [d.compare_splits(train, query)]})
        for required in ("not training-time", "already-used development", "not probabilities",
                         "Stage2 id_2 is inactive", "No conclusion about gradient conflict", "unverified"):
            self.assertIn(required, report)

    def test_no_quality_gate_on_all_wrong_predictions(self):
        pairs = [d.pair_sample(sample(number=i), scores(5), scores(5), 5) for i in range(200)]
        row = d.summarize_position(pairs)
        self.assertEqual(row["stage3"]["image_accuracy"], 0)
        self.assertEqual(row["sample_count"], 200)


HAS_RUNTIME = all(importlib.util.find_spec(name) is not None for name in ("torch", "numpy"))


@unittest.skipUnless(HAS_RUNTIME, "local torch/numpy unavailable; no real inference executed")
class TorchInvarianceTests(unittest.TestCase):
    def test_eval_inference_preserves_bn_parameters_and_buffers(self):
        import torch
        models = {s: torch.nn.Sequential(torch.nn.BatchNorm1d(3), torch.nn.Linear(3, 10)).eval().requires_grad_(False) for s in (2, 3)}
        before = {s: d.state_sha(m) for s, m in models.items()}
        values = d.predict_pair(models, torch.zeros(4, 3), torch)
        self.assertEqual(len(values[2]), 4)
        self.assertEqual(before, {s: d.state_sha(m) for s, m in models.items()})
        self.assertTrue(all(p.grad is None for m in models.values() for p in m.parameters()))

    def test_training_mode_is_rejected_before_forward(self):
        import torch
        net = torch.nn.Linear(3, 10).requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "eval mode"):
            d.predict_pair({2: net}, torch.zeros(4, 3), torch)


if __name__ == "__main__":
    unittest.main()
