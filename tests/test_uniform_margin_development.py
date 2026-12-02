"""Synthetic metadata/prediction tests; no torch, images, training or forward."""
import copy
from functools import lru_cache
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tests.test_codeword_protocol import build_manifest, evaluate_codeword_observations
from helpers.codeword_training import make_uniform_replay_schedule
import audit_uniform_margin_development as dev


PROVENANCE = {"source_version": "synthetic_test_only", "source_tree_sha256": "test"}


@lru_cache(maxsize=3)
def epoch_records(stage):
    active = ["id_%d" % i for i in range(stage)]
    positions = {identity: [list(range(p * 200, (p + 1) * 200)) for p in range(16)] for identity in active}
    records = []
    for epoch in range(120):
        schedule, quotas = make_uniform_replay_schedule(positions, active, 1000, 314159 + stage * 100000 + epoch)
        counts = {identity: 0 for identity in active}
        position_counts = {identity: [0] * 16 for identity in active}
        for identity, _, position in schedule:
            counts[identity] += 1
            position_counts[identity][position] += 1
        records.append({"epoch": epoch, "actual_lr": 0.0001, "n_wm_samples": len(schedule),
                        "wm_budget": 1000, "n_clean_samples": 50000, "n_clean_batches": 500,
                        "mixed_steps": 10, "finite_losses": True, "margin_weight": 0.5, "margin": 1.0,
                        "margin_enabled": True, "replay_mode": "uniform", "replay_used": True,
                        "active_identity_prefix": active, "wm_bn_policy": "freeze_bn_stats",
                        "clean_loss_mean": 0.3, "wm_loss_total": 2000.0, "wm_loss_mean": 2.0,
                        "wm_margin_loss_total": 1500.0, "wm_margin_loss_mean": 1.5,
                        "identity_sample_counts": counts, "identity_position_sample_counts": position_counts,
                        **quotas})
    return records


def metadata_pair(stage):
    common = {**dev.expected_config(stage), "base_checkpoint_sha256": "parent",
              "manifest_sha256": "manifest", "source_provenance": PROVENANCE,
              "arguments": {"lr": 0.0001}, "epoch_records": copy.deepcopy(epoch_records(stage))}
    checkpoint = copy.deepcopy(common)
    checkpoint["actual_lr"] = 0.0001
    for key in ("identity_budget_quotas", "identity_sample_counts",
                "identity_position_quotas", "identity_position_sample_counts"):
        common[key + "_by_epoch"] = [r[key] for r in common["epoch_records"]]
        checkpoint[key] = common["epoch_records"][-1][key]
    return common, checkpoint


def evaluation_fixture(manifest, stage, ledger, checkpoint_hash="checkpoint", m0_hash="m0", manifest_hash="manifest"):
    legal = [e for e in manifest["entries"] if e["kind"] == "legal"]
    decoys = [e for e in manifest["entries"] if e["kind"] == "decoy"]
    # Precisely 5/16 positions recovered, 11/16 wrong. This must pass technical acceptance.
    codes = {e["identity"]: [symbol if i < 5 else (symbol + 1) % 10 for i, symbol in enumerate(e["codeword"])] for e in legal}
    m0 = {e["identity"]: [9] * 16 for e in decoys}
    mt = {e["identity"]: [8] * 16 for e in decoys}
    raw = {"candidate_query": {k: [s for s in code for _ in range(200)] for k, code in codes.items()},
           "m0_decoy": {k: [s for s in code for _ in range(200)] for k, code in m0.items()},
           "candidate_decoy": {k: [s for s in code for _ in range(200)] for k, code in mt.items()}}
    result = evaluate_codeword_observations(manifest, codes, m0, mt, stage=stage, max_fpr=0.05,
        observed_order=dev.expected_config(stage)["active_identity_prefix"],
        candidate_position_predictions=raw["candidate_query"], mt_decoy_position_predictions=raw["candidate_decoy"],
        clean_accuracy_m0=94.0, clean_accuracy_mt=90.0)
    for key in ("margin_weight", "margin", "margin_enabled", "replay_mode", "replay_used", "wm_budget"):
        result[key] = dev.expected_config(stage)[key]
    result.update(source_provenance=PROVENANCE, training_source_provenance=PROVENANCE,
                  samples_per_position=200, raw_top1_predictions=raw,
                  input_provenance={"checkpoint_sha256": checkpoint_hash, "m0_sha256": m0_hash,
                                    "manifest_sha256": manifest_hash},
                  training_run_audit={k: ledger[k] for k in ("stage_epochs", "seed", "batch_size",
                                                           "actual_wm_samples_total", "finite_losses", "epoch_records")})
    return result


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


class TestDevelopmentAcceptance(unittest.TestCase):
    def test_all_three_stage_actual_scheduler_budgets_are_accepted(self):
        for stage in (1, 2, 3):
            ledger, checkpoint = metadata_pair(stage)
            dev.validate_metadata(ledger, checkpoint, stage, "parent", "manifest", PROVENANCE)
            self.assertEqual(sum(r["n_wm_samples"] for r in ledger["epoch_records"]), 120000)

    def test_smoke_checkpoint_changed_margin_or_wrong_actual_parent_fail(self):
        for key, value in (("stage_epochs", 3), ("margin_weight", 0.6), ("margin", 0.0),
                           ("base_checkpoint_sha256", "wrong"), ("stage", 2), ("source_provenance", {})):
            with self.subTest(key=key):
                ledger, checkpoint = metadata_pair(1)
                checkpoint[key] = value
                with self.assertRaises(ValueError):
                    dev.validate_metadata(ledger, checkpoint, 1, "parent", "manifest", PROVENANCE)

    def test_nan_loss_budget_drift_and_missing_epochs_stop_acceptance(self):
        for mutate in (lambda r: r[0].update(wm_margin_loss_mean=float("nan")),
                       lambda r: r[0]["identity_sample_counts"].update(id_0=499),
                       lambda r: r[0]["identity_position_sample_counts"]["id_0"].__setitem__(0, 0),
                       lambda r: r.pop(), lambda r: r[0].update(margin_weight=0.0)):
            records = copy.deepcopy(epoch_records(2))
            mutate(records)
            with self.assertRaises(ValueError):
                dev.validate_epoch_records(records, 2)

    def test_five_of_sixteen_is_valid_technical_result_and_percent_clean_units_work(self):
        manifest = build_manifest(3, 2, "m0", min_distance=0, seed=314159)
        for stage in (1, 2, 3):
            ledger, _ = metadata_pair(stage)
            evaluation = evaluation_fixture(manifest, stage, ledger)
            rows = dev.validate_evaluation(evaluation, manifest, stage, ledger, "checkpoint", "m0", "manifest", PROVENANCE)
            self.assertEqual(len(rows), 3)
            for row in rows:
                self.assertEqual(row["query_image_accuracy"], 5 / 16)
                self.assertEqual(row["codeword_correct_positions"], 5)
                self.assertEqual(row["hamming_distance_to_expected"], 11)
                self.assertFalse(row["exact_recovery"])
                self.assertFalse(row["single_identity_accepted"])

    def test_raw_predictions_missing_or_decision_tampered_are_errors(self):
        manifest = build_manifest(3, 2, "m0", min_distance=0, seed=314159)
        ledger, _ = metadata_pair(1)
        for mutate in (lambda e: e["raw_top1_predictions"]["candidate_query"]["id_0"].pop(),
                       lambda e: e["candidate_results"][0].update(single_identity_accepted=True),
                       lambda e: e["threshold"].update(threshold=999)):
            result = evaluation_fixture(manifest, 1, ledger)
            mutate(result)
            with self.assertRaises(ValueError):
                dev.validate_evaluation(result, manifest, 1, ledger, "checkpoint", "m0", "manifest", PROVENANCE)

    def test_image_accuracy_and_majority_codeword_accuracy_are_separate(self):
        manifest = build_manifest(3, 2, "m0", min_distance=0, seed=314159)
        ledger, _ = metadata_pair(1)
        result = evaluation_fixture(manifest, 1, ledger)
        raw = result["raw_top1_predictions"]
        # Keep the recovered codeword identical while changing per-image accuracy.
        for position in range(5):
            target = manifest["entries"][0]["codeword"][position]
            raw["candidate_query"]["id_0"][position * 200] = (target + 1) % 10
        codes = {split: {k: dev._observed_codeword_from_predictions(v, 16) for k, v in predictions.items()} for split, predictions in raw.items()}
        fresh = evaluate_codeword_observations(manifest, codes["candidate_query"], codes["m0_decoy"], codes["candidate_decoy"],
            stage=1, observed_order=["id_0"], candidate_position_predictions=raw["candidate_query"],
            mt_decoy_position_predictions=raw["candidate_decoy"], clean_accuracy_m0=94.0, clean_accuracy_mt=90.0)
        result["candidate_results"] = fresh["candidate_results"]
        rows = dev.validate_evaluation(result, manifest, 1, ledger, "checkpoint", "m0", "manifest", PROVENANCE)
        self.assertEqual(rows[0]["query_image_correct"], 995)
        self.assertEqual(rows[0]["codeword_position_accuracy"], 5 / 16)

    def test_recursive_three_stage_hash_gate_and_tamper_refusal(self):
        with tempfile.TemporaryDirectory() as temporary:
            project, experiment = Path(temporary) / "project", Path(temporary) / "run"
            m0 = project / "checkpoint/model_nowm_smoke.t7"
            m0.parent.mkdir(parents=True)
            m0.write_bytes(b"synthetic metadata test, not a model")
            m0_hash = dev.sha256_file(m0)
            manifest = build_manifest(3, 2, m0_hash, min_distance=0, seed=314159)
            manifest_path = project / "data/codeword_k3_s314159_train_v2/codeword_manifest.json"
            write_json(manifest_path, manifest)
            manifest_hash = dev.sha256_file(manifest_path)
            metadata_by_path = {str(m0): {}}
            with patch.object(dev, "EXPECTED_M0", m0_hash), patch.object(dev, "load_metadata", side_effect=lambda p: metadata_by_path[str(p)]):
                with self.assertRaises(FileNotFoundError):
                    dev.parent_audit(experiment, project, 2, PROVENANCE)
                for stage in (1, 2, 3):
                    paths = dev.stage_paths(experiment, stage)
                    parent = dev.parent_audit(experiment, project, stage, PROVENANCE)
                    write_json(paths["root"] / "parent_audit.json", parent)
                    write_json(paths["root"] / "preflight.json", {"passed": True, "source_provenance": PROVENANCE,
                        "m0_sha256": m0_hash, "datasets": {s: {"manifest_sha256": manifest_hash} for s in ("train", "query", "decoy")}})
                    ledger, checkpoint = metadata_pair(stage)
                    entry = manifest["entries"][stage - 1]
                    for data in (ledger, checkpoint):
                        data.update(base_checkpoint_sha256=parent["parent_sha256"], manifest_sha256=manifest_hash,
                                    manifest=str(manifest_path), base_checkpoint=parent["parent_checkpoint"],
                                    **{k: entry[k] for k in ("codeword", "commitment", "previous_commitment")})
                    checkpoint["parent_hash"] = entry["parent_hash"]
                    paths["checkpoint"].parent.mkdir(parents=True)
                    paths["checkpoint"].write_bytes(("synthetic stage %d final" % stage).encode())
                    metadata_by_path[str(paths["checkpoint"])] = checkpoint
                    checkpoint_hash = dev.sha256_file(paths["checkpoint"])
                    ledger.update(checkpoint=str(paths["checkpoint"]), checkpoint_sha256=checkpoint_hash)
                    write_json(paths["ledger"], ledger)
                    write_json(paths["evaluation"], evaluation_fixture(manifest, stage, ledger, checkpoint_hash, m0_hash, manifest_hash))
                    result = dev.check_stage(experiment, project, stage, PROVENANCE)
                    self.assertTrue(result["passed"])
                    self.assertEqual(result["identity_metrics"][0]["hamming_distance_to_expected"], 11)
                    write_json(paths["check"], result)
                # Actual parent bytes, not filenames, decide inheritance.
                dev.stage_paths(experiment, 1)["checkpoint"].write_bytes(b"changed actual parent bytes")
                with self.assertRaisesRegex(ValueError, "checkpoint bytes differ"):
                    dev.parent_audit(experiment, project, 3, PROVENANCE)


if __name__ == "__main__":
    unittest.main()
