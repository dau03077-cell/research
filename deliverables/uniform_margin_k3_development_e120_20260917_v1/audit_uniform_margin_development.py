"""Technical acceptance for the three-stage development run; no quality threshold."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from helpers.codeword_run_audit import sha256_file, source_record, require_finite_losses
from helpers.codeword_training import validate_stage_lineage
from preflight_uniform_margin import EXPECTED_M0
from eval_codeword import evaluate_codeword_observations, _observed_codeword_from_predictions


EXPERIMENT = "codeword_k3_s314159_uniform_margin_development_e120_20260917_v1"
PROJECT = Path("/root/autodl-tmp/WatermarkNN")
SCOPE = {
    "experiment_type": "development",
    "query_usage": "previously_used_for_diagnostics_not_untouched_final_test",
    "margin_selection": "fixed_0.5_1.0_not_tuned_from_smoke_or_query_results",
    "region_isolation_implemented": False,
    "cryptographic_binding_status": "unverified",
    "quality_threshold_used_for_technical_acceptance": False,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stage_paths(experiment_root, stage):
    require(stage in (1, 2, 3), "stage must be 1, 2 or 3")
    name = "%s_stage%d" % (EXPERIMENT, stage)
    root = Path(experiment_root) / ("stage%d" % stage)
    return {"root": root, "name": name,
            "checkpoint": root / "checkpoint" / ("M_%d_%s.t7" % (stage, name)),
            "ledger": root / "ledger" / ("ledger_%s.jsonl" % name),
            "evaluation": root / "evaluation" / (name + "_eval.json"),
            "check": root / "stage_check.json"}


def expected_config(stage):
    return {"stage": stage, "identity": "id_%d" % (stage - 1), "stage_epochs": 120,
            "seed": 314159, "batch_size": 100, "samples_per_position": 200,
            "wm_budget": 1000, "wm_budget_per_epoch": 1000,
            "margin_weight": 0.5, "margin": 1.0, "margin_enabled": True,
            "replay_mode": "uniform", "replay_used": True,
            "active_identity_prefix": ["id_%d" % i for i in range(stage)],
            "actual_wm_samples_total": 120000, "finite_losses": True,
            "run_type": "black_box_codeword", "method": "codeword_uniform_replay",
            "wm_bn_policy": "freeze_bn_stats",
            "query_root_loaded_for_training": False, "decoy_root_loaded_for_training": False}


def validate_epoch_records(records, stage):
    require(len(records) == 120, "expected 120 completed epochs, not a smoke checkpoint")
    active = ["id_%d" % i for i in range(stage)]
    for epoch, record in enumerate(records):
        for key, value in {"epoch": epoch, "actual_lr": 0.0001, "n_wm_samples": 1000,
                           "wm_budget": 1000, "n_clean_samples": 50000,
                           "n_clean_batches": 500, "mixed_steps": 10, "finite_losses": True,
                           "margin_weight": 0.5, "margin": 1.0, "margin_enabled": True,
                           "replay_mode": "uniform", "replay_used": True,
                           "active_identity_prefix": active, "wm_bn_policy": "freeze_bn_stats"}.items():
            require(record.get(key) == value, "epoch %d mismatch: %s" % (epoch, key))
        for key in ("clean_loss_mean", "wm_loss_total", "wm_loss_mean",
                    "wm_margin_loss_total", "wm_margin_loss_mean"):
            require(key in record and math.isfinite(record[key]) and record[key] >= 0,
                    "missing/non-finite/negative loss: " + key)
        require_finite_losses(record)
        for prefix in ("wm_loss", "wm_margin_loss"):
            require(math.isclose(record[prefix + "_total"], record[prefix + "_mean"] * 1000,
                                 rel_tol=1e-9, abs_tol=1e-9), "loss mean/total mismatch")
        epoch_seed = 314159 + stage * 100000 + epoch
        identity_quotas = {identity: 1000 // stage + int((i - epoch_seed) % stage < 1000 % stage)
                           for i, identity in enumerate(active)}
        position_quotas = {
            identity: [quota // 16 + int((p - epoch_seed - i) % 16 < quota % 16)
                       for p in range(16)]
            for i, (identity, quota) in enumerate(identity_quotas.items())}
        require(record["identity_sample_counts"] == record["identity_budget_quotas"] == identity_quotas,
                "actual identity budget mismatch")
        require(record["identity_position_sample_counts"] == record["identity_position_quotas"] == position_quotas,
                "actual position budget mismatch")


def validate_metadata(ledger, checkpoint, stage, parent_hash, manifest_hash, provenance):
    for label, data in (("ledger", ledger), ("checkpoint", checkpoint)):
        for key, value in expected_config(stage).items():
            require(data.get(key) == value, label + " config mismatch: " + key)
        require(data.get("base_checkpoint_sha256") == parent_hash, label + " actual parent hash mismatch")
        require(data.get("manifest_sha256") == manifest_hash, label + " manifest hash mismatch")
        require(data.get("source_provenance") == provenance, label + " source mismatch")
        require(data["arguments"]["lr"] == 0.0001, label + " lr mismatch")
        validate_epoch_records(data["epoch_records"], stage)
    require(checkpoint["epoch_records"] == ledger["epoch_records"], "checkpoint/ledger epoch mismatch")
    require(checkpoint["arguments"] == ledger["arguments"], "checkpoint/ledger arguments mismatch")
    require(checkpoint.get("actual_lr") == 0.0001, "checkpoint final lr mismatch")
    for key in ("identity_budget_quotas", "identity_sample_counts",
                "identity_position_quotas", "identity_position_sample_counts"):
        require(ledger[key + "_by_epoch"] == [r[key] for r in ledger["epoch_records"]],
                "ledger epoch budget summary mismatch: " + key)
        require(checkpoint[key] == ledger["epoch_records"][-1][key],
                "checkpoint final budget mismatch: " + key)


def validate_evaluation(result, manifest, stage, ledger, checkpoint_hash, m0_hash, manifest_hash, provenance):
    for key in ("stage", "margin_weight", "margin", "margin_enabled", "replay_mode",
                "replay_used", "wm_budget", "active_identity_prefix"):
        require(result.get(key) == expected_config(stage)[key], "evaluation config mismatch: " + key)
    require(result["source_provenance"] == result["training_source_provenance"] == provenance,
            "evaluation source mismatch")
    for key, value in {"checkpoint_sha256": checkpoint_hash, "m0_sha256": m0_hash,
                       "manifest_sha256": manifest_hash}.items():
        require(result["input_provenance"][key] == value, "evaluation input mismatch: " + key)
    for key in ("stage_epochs", "seed", "batch_size", "actual_wm_samples_total", "finite_losses", "epoch_records"):
        require(result["training_run_audit"][key] == ledger[key], "evaluation training audit mismatch: " + key)
    require(result["samples_per_position"] == 200, "evaluation samples/position mismatch")
    for key in ("clean_accuracy_m0", "clean_accuracy_mt"):
        # trainer_multi.test_clean returns percentages, unlike query image fractions.
        require(math.isfinite(result[key]) and 0 <= result[key] <= 100, "invalid clean accuracy")
    legal = [e for e in manifest["entries"] if e["kind"] == "legal"]
    decoys = [e for e in manifest["entries"] if e["kind"] == "decoy"]
    raw = result["raw_top1_predictions"]
    for split, entries in (("candidate_query", legal), ("m0_decoy", decoys), ("candidate_decoy", decoys)):
        require(set(raw[split]) == {e["identity"] for e in entries}, "raw identity set mismatch: " + split)
        for values in raw[split].values():
            require(len(values) == 3200 and all(type(v) is int and 0 <= v < 10 for v in values),
                    "invalid/missing per-image predictions: " + split)
    codes = {split: {identity: _observed_codeword_from_predictions(values, 16)
                     for identity, values in predictions.items()} for split, predictions in raw.items()}
    fresh = evaluate_codeword_observations(
        manifest, codes["candidate_query"], codes["m0_decoy"], codes["candidate_decoy"],
        stage=stage, max_fpr=0.05, observed_order=expected_config(stage)["active_identity_prefix"],
        candidate_position_predictions=raw["candidate_query"],
        mt_decoy_position_predictions=raw["candidate_decoy"],
        clean_accuracy_m0=result["clean_accuracy_m0"], clean_accuracy_mt=result["clean_accuracy_mt"])
    for key in ("threshold", "candidate_results", "mt_decoy_results", "decision_metrics", "chain",
                "evaluator_version", "decision_rules", "cryptographic_binding_status",
                "num_stages", "clean_accuracy_delta", "full_chain_test_count", "full_chain_false_attribution_rate"):
        require(result[key] == fresh[key], "raw-prediction recomputation mismatch: " + key)
    metrics = []
    for row in fresh["candidate_results"]:
        values = raw["candidate_query"][row["identity"]]
        image_correct = sum(pred == row["expected_codeword"][i // 200] for i, pred in enumerate(values))
        metrics.append({
            "identity": row["identity"], "active": row["identity"] in expected_config(stage)["active_identity_prefix"],
            "query_image_correct": image_correct, "query_image_total": len(values),
            "query_image_accuracy": image_correct / len(values),
            "codeword_correct_positions": 16 - row["hamming_distance"], "codeword_length": 16,
            "codeword_position_accuracy": row["symbol_accuracy"],
            "hamming_distance_to_expected": row["hamming_distance"],
            "exact_recovery": row["exact_codeword_match"],
            "observed_codeword": row["observed_codeword"], "expected_codeword": row["expected_codeword"],
            **{key: row[key] for key in ("distance_based_acceptance", "unique_exact_legal_match",
                                       "active_identity_scope_satisfied", "single_identity_accepted",
                                       "accepted_identity", "single_identity_false_acceptance")},
        })
    # Deliberately no minimum accuracy, distance, recovery or acceptance requirements.
    return metrics


def load_metadata(path):
    from train_codeword import load_checkpoint_metadata
    return load_checkpoint_metadata(str(path))


def parent_audit(experiment_root, project_root, stage, provenance):
    project_root = Path(project_root)
    m0 = project_root / "checkpoint/model_nowm_smoke.t7"
    manifest_path = project_root / "data/codeword_k3_s314159_train_v2/codeword_manifest.json"
    manifest = read_json(manifest_path)
    m0_hash, manifest_hash = sha256_file(m0), sha256_file(manifest_path)
    require(m0_hash == EXPECTED_M0, "original M0 hash mismatch")
    if stage == 1:
        parent = m0
    else:
        previous = stage_paths(experiment_root, stage - 1)
        recorded_check = read_json(previous["check"])
        actual_check = check_stage(experiment_root, project_root, stage - 1, provenance)
        require(recorded_check == actual_check, "previous stage technical acceptance missing/stale/tampered")
        parent = previous["checkpoint"]
    parent_hash = sha256_file(parent)
    metadata = load_metadata(parent)
    validate_stage_lineage(manifest, "id_%d" % (stage - 1), stage, parent_hash,
                           metadata, str(manifest_path), manifest_hash,
                           replay_mode="uniform", active_identity_prefix=["id_%d" % i for i in range(stage)])
    if stage > 1:
        for key, value in expected_config(stage - 1).items():
            require(metadata.get(key) == value, "predecessor config mismatch: " + key)
    return {"passed": True, "stage": stage, "parent_checkpoint": str(parent.resolve()),
            "parent_sha256": parent_hash, "original_m0_sha256": m0_hash,
            "manifest_sha256": manifest_hash, "source_provenance": provenance, **SCOPE}


def check_stage(experiment_root, project_root, stage, provenance, trained_only=False):
    paths = stage_paths(experiment_root, stage)
    parent = parent_audit(experiment_root, project_root, stage, provenance)
    require(read_json(paths["root"] / "parent_audit.json") == parent, "parent audit changed since stage start")
    preflight = read_json(paths["root"] / "preflight.json")
    require(preflight["passed"] is True and preflight["source_provenance"] == provenance,
            "resource preflight/source mismatch")
    require(preflight["m0_sha256"] == parent["original_m0_sha256"], "preflight M0 mismatch")
    require(all(preflight["datasets"][s]["manifest_sha256"] == parent["manifest_sha256"]
                for s in ("train", "query", "decoy")), "preflight manifest mismatch")
    lines = paths["ledger"].read_text(encoding="utf-8").splitlines()
    require(len(lines) == 1, "expected one stage ledger record")
    ledger = json.loads(lines[0])
    checkpoint_hash = sha256_file(paths["checkpoint"])
    metadata = load_metadata(paths["checkpoint"])
    validate_metadata(ledger, metadata, stage, parent["parent_sha256"], parent["manifest_sha256"], provenance)
    manifest_path = Path(project_root) / "data/codeword_k3_s314159_train_v2/codeword_manifest.json"
    manifest = read_json(manifest_path)
    entry = next(e for e in manifest["entries"] if e["kind"] == "legal" and e["stage"] == stage)
    for data in (ledger, metadata):
        for key in ("codeword", "commitment", "previous_commitment"):
            require(data[key] == entry[key], "manifest entry mismatch: " + key)
        require(Path(data["manifest"]).resolve() == manifest_path.resolve(), "manifest path mismatch")
        require(Path(data["base_checkpoint"]).resolve() == Path(parent["parent_checkpoint"]), "actual parent path mismatch")
    require(metadata["parent_hash"] == entry["parent_hash"], "checkpoint manifest parent_hash mismatch")
    require(ledger["checkpoint_sha256"] == checkpoint_hash, "checkpoint bytes differ from ledger")
    require(Path(ledger["checkpoint"]).resolve() == paths["checkpoint"].resolve(), "checkpoint path mismatch")
    summary = {"passed": True, "stage": stage, "source_provenance": provenance,
               "checkpoint_sha256": checkpoint_hash, "ledger_sha256": sha256_file(paths["ledger"]),
               "parent_sha256": parent["parent_sha256"], "m0_sha256": parent["original_m0_sha256"],
               "manifest_sha256": parent["manifest_sha256"],
               "stage_epochs": 120, "actual_wm_samples_total": 120000,
               "actual_clean_samples_total": sum(r["n_clean_samples"] for r in ledger["epoch_records"]),
               "finite_losses": True, "margin_weight": 0.5, "margin": 1.0,
               "metric_units": {"clean_accuracy": "percent_0_to_100", "query_image_accuracy": "fraction_0_to_1",
                                "codeword_position_accuracy": "fraction_0_to_1", "clean_accuracy_delta": "percentage_points"},
               "wm_margin_loss_mean_by_epoch": [r["wm_margin_loss_mean"] for r in ledger["epoch_records"]],
               "wm_loss_mean_by_epoch": [r["wm_loss_mean"] for r in ledger["epoch_records"]], **SCOPE}
    if trained_only:
        return summary
    evaluation = read_json(paths["evaluation"])
    metrics = validate_evaluation(evaluation, manifest, stage, ledger, checkpoint_hash,
                                  parent["original_m0_sha256"], parent["manifest_sha256"], provenance)
    summary.update(evaluation_sha256=sha256_file(paths["evaluation"]), identity_metrics=metrics,
                   clean_accuracy_m0=evaluation["clean_accuracy_m0"], clean_accuracy_mt=evaluation["clean_accuracy_mt"],
                   clean_accuracy_delta=evaluation["clean_accuracy_delta"], decision_metrics=evaluation["decision_metrics"])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("parent", "trained", "check"), required=True)
    parser.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--project-root", default=str(PROJECT))
    parser.add_argument("--experiment-root", default=str(PROJECT / "runs" / EXPERIMENT))
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.out and Path(args.out).exists():
        raise FileExistsError(args.out)
    provenance = source_record()
    if args.mode == "parent":
        result = parent_audit(args.experiment_root, args.project_root, args.stage, provenance)
    else:
        result = check_stage(args.experiment_root, args.project_root, args.stage, provenance,
                             trained_only=args.mode == "trained")
    serialized = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out:
        with Path(args.out).open("x", encoding="utf-8") as handle:
            handle.write(serialized)
    print(serialized)


if __name__ == "__main__":
    main()
