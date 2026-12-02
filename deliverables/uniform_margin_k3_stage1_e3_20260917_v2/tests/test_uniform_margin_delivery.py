"""Delivery safety tests; no torch, training, model forward or image generation."""
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_audit_test", ROOT / "helpers/codeword_run_audit.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class TestDeliveryAudit(unittest.TestCase):
    def test_reject_existing_empty_output_without_creating_other_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            existing = Path(tmp) / "existing"
            existing.mkdir()
            other = Path(tmp) / "new"
            with self.assertRaises(FileExistsError):
                audit.reserve_new_directories([other, existing])
            self.assertFalse(other.exists())

    def test_distinct_new_outputs_and_repeat_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ("checkpoint", "log", "ledger")]
            audit.reserve_new_directories(paths)
            self.assertTrue(all(p.is_dir() for p in paths))
            with self.assertRaises(FileExistsError):
                audit.reserve_new_directories(paths)
            with self.assertRaises(ValueError):
                audit.reserve_new_directories([Path(tmp) / "a", Path(tmp) / "a"])

    def test_nonfinite_losses_fail_and_zero_margin_loss_is_valid(self):
        self.assertTrue(audit.require_finite_losses({"clean_loss_mean": 0.8, "wm_margin_loss_mean": 0.0}))
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(FloatingPointError):
                audit.require_finite_losses({"wm_loss_mean": bad})
        with self.assertRaises(FloatingPointError):
            audit.require_finite_losses({"n_wm_samples": 1000})

    def test_source_bundle_tampering_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in audit.RUNTIME_FILES:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("# source fixture\n", encoding="utf-8")
            hashes = {name: audit.sha256_file(root / name) for name in audit.RUNTIME_FILES}
            (root / "SOURCE_BUNDLE.json").write_text(json.dumps({
                "file_sha256": hashes, "base_git_commit": "base", "source_version": "test",
            }), encoding="utf-8")
            before = audit.source_record(root)
            self.assertEqual(before["base_git_commit"], "base")
            (root / "codeword_decision.py").write_text("# changed\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                audit.source_record(root)

    def test_nonfinite_margin_parameters_fail(self):
        from tests.test_codeword_training import margin_metadata
        for weight, margin in ((math.nan, 1.0), (0.5, math.inf), (math.inf, 1.0)):
            with self.assertRaises(ValueError):
                margin_metadata(weight, margin)
        self.assertEqual(margin_metadata(0.5, 1.0),
                         {"margin_weight": 0.5, "margin": 1.0, "margin_enabled": True})

    def test_recovered_paths_reject_escape_and_accept_relative_windows_separator(self):
        # The existing test module establishes a standard-library-only helpers package.
        from tests import test_codeword_training
        from preflight_uniform_margin import contained_path
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(contained_path(tmp, "id_0\\pics\\a.png"),
                             Path(tmp).resolve() / "id_0/pics/a.png")
            for value in ("../a", "/old/absolute/a", "C:\\old\\a"):
                with self.assertRaises(ValueError):
                    contained_path(tmp, value)

    def test_run_checker_rejects_wrong_actual_budget_before_opening_checkpoint(self):
        from tests import test_codeword_training
        from check_uniform_margin_run import check_run
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ledger").mkdir()
            (root / "evaluation").mkdir()
            record = {"stage": 1, "identity": "id_0", "stage_epochs": 3, "seed": 314159,
                      "batch_size": 100, "samples_per_position": 200, "wm_budget": 1000,
                      "margin_weight": 0.5, "margin": 1.0, "margin_enabled": True,
                      "replay_mode": "uniform", "active_identity_prefix": ["id_0"],
                      "actual_wm_samples_total": 2999, "finite_losses": True}
            (root / "ledger/ledger_fixture.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
            (root / "evaluation/fixture_eval.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "actual_wm_samples_total"):
                check_run(root, "fixture")


if __name__ == "__main__":
    unittest.main()
