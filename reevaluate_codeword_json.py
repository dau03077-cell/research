"""Recompute output-only identity decisions from saved JSON, without torch/images."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from codeword_decision import (
    DECISION_RULES, EVALUATOR_VERSION, decide_identity, observation_from_record,
    score_identity_decision, summarize_trials,
)

HISTORICAL_WARNING = (
    "Historical decoy valid_attribution=0 was produced by unconditional rejection "
    "in the evaluator, not measured false attribution. Historical files are preserved."
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def recompute(source):
    candidates = source["candidate_results"]
    registry = [{"identity": row["identity"], "stage": row["stage"],
                 "codeword": row["expected_codeword"]} for row in candidates]
    registry.sort(key=lambda row: int(row["stage"]))
    declared_count = source.get("num_stages")
    if (declared_count is not None and len(registry) != declared_count) or [r["stage"] for r in registry] != list(range(1, len(registry) + 1)):
        raise ValueError("complete legal registry with consecutive stages is missing")
    stage = source["stage"]
    if not 1 <= stage <= len(registry):
        raise ValueError("invalid evaluation stage")
    active = [r["identity"] for r in registry if r["stage"] <= stage]
    recorded_active = source.get("active_identity_prefix")
    if recorded_active is not None and recorded_active != active:
        raise ValueError("recorded active prefix disagrees with registry/stage")
    calibration = source["threshold"]
    if calibration.get("calibration_source") != "M0_decoy_only":
        raise ValueError("missing M0-only threshold provenance")
    rows_by_split = {}
    for split, rows in (("legal", candidates), ("decoy", source["mt_decoy_results"])):
        output = []
        for row in rows:
            observed, evidence, disagrees = observation_from_record(row)
            decision = decide_identity(observed, registry, active, calibration)
            # Only here may source truth enter the calculation.
            true_identity = row["identity"] if split == "legal" else None
            output.append({
                "source_identity": row["identity"], "observed_codeword": observed,
                "prediction_evidence": evidence, "saved_aggregate_disagrees": disagrees,
                **decision, **score_identity_decision(decision, true_identity),
            })
        rows_by_split[split] = output
    metrics = summarize_trials(rows_by_split["legal"], rows_by_split["decoy"])
    active_rows = [r for r in rows_by_split["legal"] if r["source_identity"] in active]
    return {
        "evaluator_version": EVALUATOR_VERSION, "decision_rules": DECISION_RULES,
        "stage": stage, "num_stages": declared_count, "supplied_registry_size": len(registry),
        "registry_completeness_status": ("consistent_with_declared_count" if declared_count is not None
                                         else "unverified_missing_num_stages_decisions_conditional_on_supplied_registry"),
        "active_identity_prefix": active,
        "legal_registry": registry, "registry_source": "saved candidate expected_codeword and stage",
        "registry_authenticity_status": "unverified", "cryptographic_binding_status": "unverified",
        "threshold": calibration, "calibration_status": "retained_saved_M0_threshold",
        "limitations": [
            "Original manifest/commitment bindings and actual checkpoint hashes absent from source JSON; unverified.",
            "M0 raw predictions unavailable in these historical artifacts; saved calibration retained, not model-recomputed.",
            "No independent ordered full-chain attack challenges; full-chain false attribution not tested.",
            "Each challenge codeword is one trial. Re-evaluations of the same run are not independent replicates.",
            "When num_stages is absent, results are conditional on the saved candidate registry; completeness is unverified.",
            "Rows without raw position predictions reuse saved aggregates; majority reduction cannot be independently checked.",
        ],
        "historical_warning": HISTORICAL_WARNING,
        "historical_metrics": {key: source.get(key) for key in (
            "decoy_fpr", "decoy_valid_attribution_rate", "complete_prefix_recovery_rate",
            "latest_authorized_holder_identification_rate",
        )},
        "metrics": metrics,
        "known_order_active_prefix_recovered": all(r["correct_identity_recovery"] for r in active_rows),
        "candidate_results": rows_by_split["legal"], "mt_decoy_results": rows_by_split["decoy"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="results_codeword")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    inputs = sorted(Path(args.input_dir).glob("*.json"))
    if not inputs:
        raise ValueError("no source JSON files")
    output = Path(args.output_dir)
    if output.exists():
        raise FileExistsError("refusing to reuse output directory: %s" % output)
    versions = {name: sha256(Path(__file__).parent / name) for name in (
        "codeword_decision.py", "reevaluate_codeword_json.py", "eval_codeword.py",
    )}
    # Compute everything before creating any outputs; missing inputs are explicit.
    results, index = [], []
    for path in inputs:
        original_bytes = path.read_bytes()
        source_hash = hashlib.sha256(original_bytes).hexdigest()
        provenance = {"source_json": str(path.resolve()), "source_sha256": source_hash,
                      "evaluator_version": EVALUATOR_VERSION, "implementation_sha256": versions}
        try:
            result = recompute(json.loads(original_bytes))
            result["provenance"] = provenance
            status = "recomputed"
        except (KeyError, TypeError, ValueError) as exc:
            status = "unavailable"
            result = {"provenance": provenance, "status": status, "missing_or_invalid": str(exc)}
        results.append((path.name, result))
        index.append({"source": path.name, "status": status, "source_sha256": source_hash,
                      "metrics": result.get("metrics"), "missing_or_invalid": result.get("missing_or_invalid")})
    output.mkdir(parents=True, exist_ok=False)
    for name, result in results:
        with (output / name).open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
            handle.write("\n")
    with (output / "index.json").open("x", encoding="utf-8") as handle:
        json.dump({"evaluator_version": EVALUATOR_VERSION, "implementation_sha256": versions,
                   "decision_rules": DECISION_RULES, "historical_warning": HISTORICAL_WARNING,
                   "files": index}, handle, indent=2, sort_keys=True)
        handle.write("\n")
    for item in index:
        print(item["source"], item["status"],
              (item.get("metrics") or {}).get("decoy_single_identity_false_acceptance", item["missing_or_invalid"]))


if __name__ == "__main__":
    main()
