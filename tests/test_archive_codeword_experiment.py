"""CPU-only tests for immutable codeword experiment archives."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "archive_codeword_experiment", ROOT / "archive_codeword_experiment.py"
)
ARCHIVE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(ARCHIVE)


class TestCodewordArchive(unittest.TestCase):
    @staticmethod
    def _required_params():
        return {
            "samples_per_position": 200,
            "epochs_per_stage": 3,
            "learning_rate": 0.0001,
            "seed": 314159,
            "train_mode": "mixed_fixed_budget",
        }

    def _make_inputs(self, root: Path):
        manifest = root / "manifest.json"
        manifest.write_text(json.dumps({"q": 10, "length": 16}), encoding="utf-8")
        m0 = root / "m0.t7"
        m0.write_bytes(b"m0 checkpoint")
        specs = []
        for stage in range(1, 4):
            checkpoint = root / ("M_%d.t7" % stage)
            checkpoint.write_bytes(("checkpoint-%d" % stage).encode())
            log = root / ("stage_%d.log" % stage)
            log.write_text("stage=%d\n" % stage, encoding="utf-8")
            ledger = root / ("stage_%d.jsonl" % stage)
            ledger.write_text(json.dumps({"stage": stage}) + "\n", encoding="utf-8")
            exact = stage - 1
            wsr_values = {
                1: [1.0, 0.1875, 0.3125],
                2: [0.5, 1.0, 0.125],
                3: [0.1875, 0.3125, 1.0],
            }[stage]
            candidates = []
            for identity in range(3):
                candidates.append({
                    "identity": "id_%d" % identity,
                    "stage": identity + 1,
                    "symbol_accuracy": wsr_values[identity],
                    "hamming_distance": 0 if identity == exact else 8,
                    "exact_codeword_match": identity == exact,
                    "valid_attribution": identity == exact,
                    "commitment_match": identity == exact,
                })
            evaluation = root / ("eval_%d.json" % stage)
            evaluation.write_text(json.dumps({
                "stage": stage,
                "protocol": "black_box_cumulative_codeword_v1",
                "q": 10,
                "length": 16,
                "num_stages": 3,
                # Prefix rendering must use candidate metadata, not this hint.
                "current_identity": "not_used",
                "candidate_results": candidates,
                "chain_status": "accepted" if stage == 1 else "chain_anomaly_rejected",
                "complete_prefix_recovery_rate": 1.0 if stage == 1 else 0.0,
                "clean_accuracy_m0": 90.0,
                "clean_accuracy_mt": 90.08 if stage == 1 else (90.26 if stage == 2 else 90.22),
                "clean_accuracy_delta": 0.08 if stage == 1 else (0.26 if stage == 2 else 0.22),
                "mt_decoy_results": [{"identity": "decoy_%d" % i} for i in range(20)],
                "decoy_fpr": 1.0,
                "decoy_valid_attribution_rate": 0.0,
                "replay_mode": "none",
                "wm_budget": 1000,
            }), encoding="utf-8")
            specs.append([str(stage), str(checkpoint), str(log), str(ledger), str(evaluation)])
        return manifest, m0, specs

    def test_cpu_summary_contains_required_fields(self):
        """Archive rendering is metadata-only and runs without a model/GPU."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, m0, specs = self._make_inputs(root)
            result = ARCHIVE.build_archive(
                "cpu_summary_check", str(manifest), str(m0), specs,
                output_root=str(root), wm_budget=1000, replay_mode="none",
                **self._required_params(),
            )
            text = Path(result["summary_txt"]).read_text(encoding="utf-8")
            for field in ("Experiment:", "Method:", "Dataset:", "Model:",
                          "Stages:", "Epochs per stage:", "Learning rate:",
                          "Watermark budget:", "Train mode:", "Seed:",
                          "Clean Accuracy:", "Query Codeword WSR:",
                          "Prefix Match:", "Decoy Diagnostic:",
                          "Conclusion:", "Status:", "Code provenance:"):
                self.assertIn(field, text)
            self.assertIn("Pilot diagnostic only; not final FPR", text)

    def test_required_training_parameters_and_readable_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, m0, specs = self._make_inputs(root)
            for missing in self._required_params():
                params = self._required_params()
                params.pop(missing)
                with self.assertRaisesRegex(ValueError, missing.replace("_", "-")):
                    ARCHIVE.build_archive(
                        "missing_%s" % missing, str(manifest), str(m0), specs,
                        output_root=str(root), wm_budget=1000, replay_mode="none",
                        **params,
                    )
            result = ARCHIVE.build_archive(
                "codeword_k3_s314159_noreplay_e120_report_v5",
                str(manifest), str(m0), specs, output_root=str(root),
                wm_budget=1000, replay_mode="none", **self._required_params(),
            )
            text = Path(result["summary_txt"]).read_text(encoding="utf-8")
            self.assertNotIn("unrecorded", text.lower())
            self.assertIn("Stage 1: id_0=100.00%; id_1=18.75%; id_2=31.25%", text)
            self.assertIn("Stage 2: id_0=50.00%; id_1=100.00%; id_2=12.50%", text)
            self.assertIn("Stage 3: id_0=18.75%; id_1=31.25%; id_2=100.00%", text)
            self.assertNotIn("| stage | identity | WSR |", text)
            self.assertIn(
                "Query Codeword WSR:\n"
                "Stage 1: id_0=100.00%; id_1=18.75%; id_2=31.25%\n"
                "Stage 2: id_0=50.00%; id_1=100.00%; id_2=12.50%\n"
                "Stage 3: id_0=18.75%; id_1=31.25%; id_2=100.00%",
                text,
            )
            self.assertIn("M0: 90.00%", text)
            self.assertIn("Stage 1: 90.08% (+0.08 pp)", text)
            self.assertIn("Stage 2: 90.26% (+0.26 pp)", text)
            self.assertIn("Stage 3: 90.22% (+0.22 pp)", text)
            self.assertIn("Stage 1: Accepted, id_0 recovered", text)
            self.assertIn("Stage 2: Rejected, id_0 forgotten; id_1 recovered", text)
            self.assertIn("Stage 3: Rejected, id_0 and id_1 forgotten; id_2 recovered", text)
            self.assertNotIn("not recovered", text.lower())
            self.assertNotIn("unrecorded", text.lower())
            self.assertNotIn("-", text.split("Prefix Match:", 1)[1].split("Decoy Diagnostic:", 1)[0])
            self.assertIn(
                "Prefix Match:\n"
                "Stage 1: Accepted, id_0 recovered\n"
                "Stage 2: Rejected, id_0 forgotten; id_1 recovered\n"
                "Stage 3: Rejected, id_0 and id_1 forgotten; id_2 recovered",
                text,
            )
            self.assertIn("Decoy Diagnostic: 100.00% distance acceptance; 0.00% valid attribution; 20 decoys", text)

    def test_three_stage_parse_hashes_and_pilot_limit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, m0, specs = self._make_inputs(root)
            result = ARCHIVE.build_archive(
                "codeword_k3_s314159_noreplay_e120_v1",
                str(manifest), str(m0), specs,
                output_root=str(root), wm_budget=1000, replay_mode="none",
                **self._required_params(),
            )
            provenance = result["provenance_data"]
            self.assertEqual(len(provenance["stage_results"]), 3)
            self.assertTrue(provenance["decoy_limit"]["pilot_diagnostic_only"])
            self.assertEqual(provenance["source_git_provenance"], "retrospective_unavailable")
            m0_hash = hashlib.sha256(m0.read_bytes()).hexdigest()
            self.assertEqual(provenance["inputs"][1]["sha256"], m0_hash)
            summary = Path(result["summary"]).read_text(encoding="utf-8")
            summary_txt = Path(result["summary_txt"]).read_text(encoding="utf-8")
            self.assertEqual(summary, summary_txt)
            self.assertEqual(Path(result["summary_txt"]).name, "codeword_k3_s314159_noreplay_e120_v1_summary.txt")
            self.assertFalse(Path(result["summary_txt"]).with_suffix(".md").exists())
            self.assertFalse(Path(result["summary_txt"]).with_name(Path(result["summary_txt"]).stem.replace("_summary", "_provenance") + ".json").exists())
            self.assertIn("Pilot diagnostic only; not final FPR", summary)
            self.assertIn("Sequential codeword / no-replay", summary)
            self.assertIn("Prefix Match:", summary)
            self.assertIn("Watermark budget: 1000", summary)
            self.assertIn("Train mode: mixed_fixed_budget", summary)
            self.assertIn("Code provenance: Retrospective unavailable", summary)
            self.assertIn("Experiment:", summary)
            self.assertIn("Clean Accuracy:", summary)

    def test_legacy_inputs_without_contract_require_cli_assertions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, m0, specs = self._make_inputs(root)
            result = ARCHIVE.build_archive(
                "legacy_evaluation_contract", str(manifest), str(m0), specs,
                output_root=str(root), replay_mode="none",
                **self._required_params(),
            )
            provenance = result["provenance_data"]
            self.assertEqual(provenance["wm_budget"], 1000)
            self.assertEqual(provenance["wm_budget_source"], "evaluation")
            self.assertEqual(provenance["replay_mode"], "none")
            self.assertEqual(provenance["replay_mode_source"], "evaluation")
            self.assertNotIn(None, provenance["configuration"].values())

    def test_checkpoint_ledger_and_cli_conflicts_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, m0, specs = self._make_inputs(root)
            Path(specs[0][3]).write_text(json.dumps({"wm_budget": 900}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "conflicts"):
                ARCHIVE.build_archive(
                    "conflict", str(manifest), str(m0), specs,
                    output_root=str(root), wm_budget=1000, replay_mode="none",
                    **self._required_params(),
                )

    def test_uniform_metadata_is_recorded_without_cli(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, m0, specs = self._make_inputs(root)
            for _stage, checkpoint, _log, ledger, evaluation in specs:
                Path(checkpoint).write_text(json.dumps({
                    "wm_budget": 1000, "replay_mode": "uniform",
                }), encoding="utf-8")
                Path(ledger).write_text(json.dumps({
                    "wm_budget_per_epoch": 1000, "replay_mode": "uniform",
                }), encoding="utf-8")
                evaluation_data = json.loads(Path(evaluation).read_text(encoding="utf-8"))
                evaluation_data["replay_mode"] = "uniform"
                Path(evaluation).write_text(json.dumps(evaluation_data), encoding="utf-8")
            result = ARCHIVE.build_archive(
                "uniform_metadata", str(manifest), str(m0), specs,
                output_root=str(root), **self._required_params(),
            )
            provenance = result["provenance_data"]
            self.assertEqual(provenance["replay_mode"], "uniform")
            self.assertEqual(provenance["replay_mode_source"], "checkpoint,ledger,evaluation")
            self.assertEqual(provenance["wm_budget"], 1000)
            self.assertIn("Uniform replay", Path(result["summary"]).read_text(encoding="utf-8"))

    def test_existing_artifact_root_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, m0, specs = self._make_inputs(root)
            (root / "existing_summary_summary.txt").write_text("existing", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                ARCHIVE.build_archive(
                    "existing_summary", str(manifest), str(m0), specs,
                    output_root=str(root), **self._required_params(),
                )

    def test_missing_input_is_rejected_before_writes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, m0, specs = self._make_inputs(root)
            Path(specs[1][4]).unlink()
            with self.assertRaises(FileNotFoundError):
                ARCHIVE.build_archive(
                    "missing", str(manifest), str(m0), specs,
                    output_root=str(root), **self._required_params(),
                )
            self.assertFalse((root / "missing_artifacts").exists())


if __name__ == "__main__":
    unittest.main()
