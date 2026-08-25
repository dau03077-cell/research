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
            candidates = []
            for identity in range(3):
                candidates.append({
                    "identity": "id_%d" % identity,
                    "stage": identity + 1,
                    "symbol_accuracy": 1.0 if identity == exact else 0.5,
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
                "current_identity": "id_%d" % exact,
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

    def test_three_stage_parse_hashes_and_pilot_limit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, m0, specs = self._make_inputs(root)
            result = ARCHIVE.build_archive(
                "codeword_k3_s314159_noreplay_e120_v1",
                str(manifest), str(m0), specs,
                output_root=str(root), samples_per_position=200,
            )
            provenance = json.loads(Path(result["provenance"]).read_text(encoding="utf-8"))
            self.assertEqual(len(provenance["stage_results"]), 3)
            self.assertTrue(provenance["decoy_limit"]["pilot_diagnostic_only"])
            self.assertEqual(provenance["source_git_provenance"], "retrospective_unavailable")
            m0_hash = hashlib.sha256(m0.read_bytes()).hexdigest()
            self.assertEqual(provenance["inputs"][1]["sha256"], m0_hash)
            summary = Path(result["summary"]).read_text(encoding="utf-8")
            self.assertIn("灾难性遗忘基线", summary)
            self.assertIn("stage 2：exact=id_1；遗忘=id_0", summary)
            self.assertIn("pilot diagnostic", summary)

    def test_existing_artifact_root_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, m0, specs = self._make_inputs(root)
            artifact_root = root / "existing_artifacts"
            artifact_root.mkdir()
            with self.assertRaises(FileExistsError):
                ARCHIVE.build_archive(
                    "existing", str(manifest), str(m0), specs,
                    output_root=str(root),
                )

    def test_missing_input_is_rejected_before_writes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, m0, specs = self._make_inputs(root)
            Path(specs[1][4]).unlink()
            with self.assertRaises(FileNotFoundError):
                ARCHIVE.build_archive(
                    "missing", str(manifest), str(m0), specs,
                    output_root=str(root),
                )
            self.assertFalse((root / "missing_artifacts").exists())


if __name__ == "__main__":
    unittest.main()
