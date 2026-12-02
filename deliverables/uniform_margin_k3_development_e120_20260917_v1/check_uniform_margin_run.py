"""Check recorded budgets/losses and print metrics, without loading a model."""
import argparse
import json
import math
from pathlib import Path

from helpers.codeword_run_audit import require_finite_losses, sha256_file


def check_run(root, name):
    root = Path(root)
    records = (root / "ledger" / ("ledger_%s.jsonl" % name)).read_text(encoding="utf-8").splitlines()
    if len(records) != 1:
        raise ValueError("expected one stage ledger record")
    ledger = json.loads(records[0])
    evaluation = json.loads((root / "evaluation" / (name + "_eval.json")).read_text(encoding="utf-8"))
    expected = {"stage": 1, "identity": "id_0", "stage_epochs": 3, "seed": 314159,
                "batch_size": 100, "samples_per_position": 200, "wm_budget": 1000,
                "margin_weight": 0.5, "margin": 1.0, "margin_enabled": True,
                "replay_mode": "uniform", "active_identity_prefix": ["id_0"],
                "actual_wm_samples_total": 3000, "finite_losses": True}
    for key, value in expected.items():
        if ledger.get(key) != value:
            raise ValueError("unexpected ledger value: " + key)
    epochs = ledger["epoch_records"]
    if len(epochs) != 3 or [r["epoch"] for r in epochs] != [0, 1, 2]:
        raise ValueError("expected exactly three completed epochs")
    for record in epochs:
        require_finite_losses(record)
        if (record["n_wm_samples"] != 1000 or record["identity_sample_counts"] != {"id_0": 1000}
                or record["actual_lr"] != 0.0001 or record["n_clean_samples"] != 50000
                or record["n_clean_batches"] != 500 or record["mixed_steps"] != 10
                or record["identity_position_sample_counts"] != record["identity_position_quotas"]
                or sorted(record["identity_position_sample_counts"]["id_0"]) != [62] * 8 + [63] * 8):
            raise ValueError("actual epoch budget/LR differs from requested configuration")
    checkpoint_hash = sha256_file(root / "checkpoint" / ("M_1_%s.t7" % name))
    preflight = json.loads((root / "preflight.json").read_text(encoding="utf-8"))
    if (ledger["base_checkpoint_sha256"] != preflight["m0_sha256"]
            or ledger["base_checkpoint_sha256"] != evaluation["input_provenance"]["m0_sha256"]
            or ledger["manifest_sha256"] != preflight["datasets"]["train"]["manifest_sha256"]
            or ledger["manifest_sha256"] != evaluation["input_provenance"]["manifest_sha256"]):
        raise ValueError("parent/manifest hashes differ between preflight, training and evaluation")
    if checkpoint_hash != ledger["checkpoint_sha256"] or checkpoint_hash != evaluation["input_provenance"]["checkpoint_sha256"]:
        raise ValueError("checkpoint/ledger/evaluation hash mismatch")
    if (evaluation["training_source_provenance"] != ledger["source_provenance"]
            or evaluation["source_provenance"] != ledger["source_provenance"]
            or evaluation["cryptographic_binding_status"] != "unverified"
            or evaluation["num_stages"] != 3 or evaluation["stage"] != 1
            or evaluation["evaluator_version"] != "codeword-output-decision-v2"):
        raise ValueError("evaluation provenance/scope mismatch")
    for split in ("candidate_query", "m0_decoy", "candidate_decoy"):
        predictions = evaluation["raw_top1_predictions"][split]
        if not predictions or any(len(p) != 3200 for p in predictions.values()):
            raise ValueError("missing per-image top-1 predictions: " + split)
    for key in ("clean_accuracy_m0", "clean_accuracy_mt", "clean_accuracy_delta"):
        if not math.isfinite(evaluation[key]):
            raise ValueError("non-finite clean metric")
    return {"passed": True, "actual_wm_samples_total": 3000,
            "finite_losses": True, "checkpoint_sha256": checkpoint_hash,
            "clean_accuracy_m0": evaluation["clean_accuracy_m0"],
            "clean_accuracy_mt": evaluation["clean_accuracy_mt"],
            "decision_metrics": evaluation["decision_metrics"],
            "cryptographic_binding_status": "unverified",
            "region_isolation_implemented": False,
            "query_usage": "previously_used_diagnostic_data_not_untouched_final_test",
            "claim_scope": "three_epoch_runtime_and_metric_check_only; no anti_forgetting_or_full_method_claim",
            "margin_selection": "fixed_smoke_parameters_not_optimized_or_selected_using_query"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--runname", required=True)
    args = parser.parse_args()
    summary = check_run(args.run_dir, args.runname)
    serialized = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with (Path(args.run_dir) / "run_check.json").open("x", encoding="utf-8") as handle:
        handle.write(serialized)
    print(serialized)
