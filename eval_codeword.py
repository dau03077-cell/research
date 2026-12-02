"""Black-box cumulative codeword evaluation.

Only top-1 class labels are consumed from a model.  The legacy WSR evaluator
and its output files are untouched.  The M0 checkpoint is used once, only on
decoys, to calibrate a fixed Hamming-distance acceptance rule.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
from helpers.codeword_run_audit import source_record, sha256_file, reserve_new_directories
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from codeword_decision import (
    DECISION_RULES, EVALUATOR_VERSION, decide_identity,
    score_identity_decision, summarize_trials,
)

from helpers.codeword_protocol import (
    calibrate_distance_threshold,
    hamming_distance,
    is_codeword_member,
    nearest_codeword,
    validate_chain_observation,
    validate_manifest,
)
from helpers.codeword_training import (
    infer_samples_per_position,
    read_codeword_training_contract,
)


_CIFAR10_BASE_FOLDER = "cifar-10-batches-py"
_CIFAR10_TRAIN_FILES = tuple("data_batch_%d" % index for index in range(1, 6))
_CIFAR10_TEST_FILES = ("test_batch",)


def validate_clean_cifar10_paths(
    train_db_path: str,
    test_db_path: str,
    allow_clean_data_download: bool = False,
) -> None:
    """Reject missing/incomplete CIFAR-10 roots before torchvision can download.

    ``getdataloader`` passes these roots to torchvision unchanged.  A root is
    considered valid when the standard CIFAR-10 extracted batch files are
    present under ``cifar-10-batches-py``.  Missing roots are allowed only when
    the caller explicitly opts into torchvision's download behavior.
    """
    checks = (
        ("train", train_db_path, _CIFAR10_TRAIN_FILES),
        ("test", test_db_path, _CIFAR10_TEST_FILES),
    )
    for split, raw_root, required_files in checks:
        root = Path(raw_root)
        if not root.exists():
            if allow_clean_data_download:
                continue
            raise FileNotFoundError(
                "CIFAR-10 %s root does not exist: %s; pass "
                "--allow-clean-data-download to permit download" % (split, raw_root)
            )
        if not root.is_dir():
            raise ValueError("CIFAR-10 %s root is not a directory: %s" % (split, raw_root))
        base = root / _CIFAR10_BASE_FOLDER
        missing = [
            name for name in required_files
            if not (base / name).is_file() or (base / name).stat().st_size <= 0
        ]
        if missing and not allow_clean_data_download:
            raise FileNotFoundError(
                "CIFAR-10 %s root is invalid: %s; missing extracted files: %s. "
                "Expected torchvision root containing %s; pass "
                "--allow-clean-data-download to permit download"
                % (split, raw_root, ", ".join(missing), _CIFAR10_BASE_FOLDER)
            )


def _validate_cifar10_md5(train_db_path: str, test_db_path: str) -> None:
    """Use torchvision's own file manifest without constructing a dataset."""
    try:
        from torchvision.datasets import CIFAR10
        from torchvision.datasets.utils import check_integrity
    except ImportError as exc:  # pragma: no cover - evaluator environment supplies torchvision
        raise RuntimeError(
            "CIFAR-10 clean-data validation requires torchvision: %s" % exc
        ) from exc
    for split, root, files in (
        ("train", train_db_path, CIFAR10.train_list),
        ("test", test_db_path, CIFAR10.test_list),
    ):
        for filename, expected_md5 in files:
            path = Path(root) / CIFAR10.base_folder / filename
            if not check_integrity(str(path), expected_md5):
                raise ValueError(
                    "CIFAR-10 %s data failed torchvision MD5 validation: %s; "
                    "use the verified local dataset or explicitly pass "
                    "--allow-clean-data-download" % (split, path)
                )


def load_clean_test_loader(
    train_db_path: str,
    test_db_path: str,
    batch_size: int,
    allow_clean_data_download: bool = False,
    dataloader_factory: Callable[..., Any] | None = None,
):
    """Validate clean-data roots and return the project's CIFAR-10 test loader."""
    validate_clean_cifar10_paths(
        train_db_path, test_db_path, allow_clean_data_download
    )
    if not allow_clean_data_download and dataloader_factory is None:
        _validate_cifar10_md5(train_db_path, test_db_path)
    if dataloader_factory is None:
        from helpers.loaders import getdataloader

        dataloader_factory = getdataloader
    _, test_loader, _ = dataloader_factory(
        "cifar10", train_db_path, test_db_path, batch_size
    )
    if test_loader is None:
        raise RuntimeError("project CIFAR-10 loader returned no test loader")
    return test_loader


def symbol_accuracy(observed: Sequence[int], expected: Sequence[int]) -> float:
    if len(observed) != len(expected):
        raise ValueError("observed and expected codewords must have equal length")
    return sum(int(a) == int(b) for a, b in zip(observed, expected)) / len(expected)


def _position_prediction_groups(predictions: Sequence[int], length: int = 16) -> list[list[int]]:
    """Split ordered top-1 predictions into one list per 0-based position."""
    values = [int(value) for value in predictions]
    if length <= 0 or len(values) == 0 or len(values) % length:
        raise ValueError("prediction count must be a non-empty multiple of codeword length")
    per_position = len(values) // length
    return [values[index * per_position:(index + 1) * per_position]
            for index in range(length)]


def _majority_symbol(values: Sequence[int]) -> int:
    counts = collections.Counter(int(value) for value in values)
    return min(counts, key=lambda symbol: (-counts[symbol], symbol))


def _observed_codeword_from_predictions(
    predictions: Sequence[int], length: int,
) -> list[int]:
    """Reduce ordered top-1 predictions to an observed codeword by length."""
    return [
        _majority_symbol(group)
        for group in _position_prediction_groups(predictions, int(length))
    ]


def _position_diagnostics(
    predictions: Sequence[int],
    expected: Sequence[int],
) -> dict[str, Any]:
    """Return JSON-ready per-position predictions, histograms and accuracy."""
    groups = _position_prediction_groups(predictions, len(expected))
    observed = [_majority_symbol(group) for group in groups]
    histograms = []
    accuracies = []
    for position, (group, target) in enumerate(zip(groups, expected)):
        counts = collections.Counter(group)
        accuracy = sum(symbol == int(target) for symbol in group) / len(group)
        histograms.append({
            "position_index": position,
            "human_position": position + 1,
            "counts": {str(symbol): count for symbol, count in sorted(counts.items())},
        })
        accuracies.append({
            "position_index": position,
            "human_position": position + 1,
            "expected_symbol": int(target),
            "accuracy": accuracy,
            "sample_count": len(group),
        })
    return {
        "position_predictions": groups,
        "position_prediction_histograms": histograms,
        "position_accuracy": accuracies,
        "observed_codeword": observed,
        "position_index_base": 0,
        "human_position_base": 1,
    }


def _candidate_result(observed: Sequence[int], entry: Mapping[str, Any], legal_entries,
                      calibration: Mapping[str, Any],
                      position_predictions: Sequence[int] | None = None,
                      active_identity_prefix: Sequence[str] | None = None,
                      *, true_identity: str | None = None) -> dict[str, Any]:
    expected = list(entry["codeword"])
    if position_predictions is None:
        position_predictions = list(observed)
    diagnostics = _position_diagnostics(position_predictions, expected)
    observed = diagnostics["observed_codeword"]
    if active_identity_prefix is None:
        raise ValueError("explicit active identity scope is required")
    decision = decide_identity(observed, legal_entries, active_identity_prefix, calibration)
    truth = score_identity_decision(decision, true_identity)
    distance_expected = hamming_distance(observed, expected)
    exact_codeword_match = list(observed) == expected
    return {
        "identity": entry["identity"],
        "stage": int(entry["stage"]),
        "expected_codeword": expected,
        "observed_codeword": list(map(int, observed)),
        "predictions": list(map(int, observed)),
        "symbol_accuracy": symbol_accuracy(observed, expected),
        "ser": 1.0 - symbol_accuracy(observed, expected),
        "hamming_distance": distance_expected,
        **decision,
        **truth,
        "exact_codeword_match": bool(exact_codeword_match),
        "commitment_match": None,
        "valid_attribution": decision["single_identity_accepted"],
        # Backward-compatible field: accepted means distance acceptance only.
        # Prefer single_identity_accepted; neither field proves authorization.
        "accepted": decision["distance_based_acceptance"],
        "exact_stage_commitment_match": None,
        "position_predictions": diagnostics["position_predictions"],
        "position_prediction_histograms": diagnostics["position_prediction_histograms"],
        "position_accuracy": diagnostics["position_accuracy"],
        "position_index_base": diagnostics["position_index_base"],
        "human_position_base": diagnostics["human_position_base"],
    }


def evaluate_codeword_observations(
    manifest: Mapping[str, Any],
    candidate_observed: Mapping[str, Sequence[int]],
    m0_decoy_observed: Mapping[str, Sequence[int]],
    mt_decoy_observed: Mapping[str, Sequence[int]],
    stage: int,
    max_fpr: float = 0.05,
    observed_order: Sequence[str] | None = None,
    candidate_position_predictions: Mapping[str, Sequence[int]] | None = None,
    mt_decoy_position_predictions: Mapping[str, Sequence[int]] | None = None,
    clean_accuracy_m0: float | None = None,
    clean_accuracy_mt: float | None = None,
) -> dict[str, Any]:
    """Evaluate already collected top-1 labels without touching model features."""
    validate_manifest(manifest)
    entries = [dict(item) for item in manifest["entries"]]
    legal = sorted((e for e in entries if e["kind"] == "legal"), key=lambda e: e["stage"])
    decoys = [e for e in entries if e["kind"] == "decoy"]
    active = [entry for entry in legal if int(entry["stage"]) <= int(stage)]
    inactive = [entry for entry in legal if int(entry["stage"]) > int(stage)]

    m0_distances: list[int] = []
    for entry in decoys:
        observed = m0_decoy_observed.get(entry["identity"])
        if observed is None:
            raise ValueError("missing M0 decoy observation for %s" % entry["identity"])
        m0_distances.append(nearest_codeword(observed, legal)["distance"])
    calibration = calibrate_distance_threshold(m0_distances, max_fpr=max_fpr)

    candidate_results: list[dict[str, Any]] = []
    for entry in legal:
        observed = candidate_observed.get(entry["identity"])
        if observed is None:
            continue
        raw_predictions = (
            candidate_position_predictions.get(entry["identity"])
            if candidate_position_predictions is not None else None
        )
        candidate_results.append(_candidate_result(
            observed, entry, legal, calibration, raw_predictions,
            [item["identity"] for item in active], true_identity=entry["identity"],
        ))
    by_identity = {row["identity"]: row for row in candidate_results}

    decoy_results: list[dict[str, Any]] = []
    for entry in decoys:
        observed = mt_decoy_observed.get(entry["identity"])
        if observed is None:
            raise ValueError("missing Mt decoy observation for %s" % entry["identity"])
        raw_predictions = (
            mt_decoy_position_predictions.get(entry["identity"])
            if mt_decoy_position_predictions is not None else None
        )
        row = _candidate_result(
            observed, entry, legal, calibration, raw_predictions,
            [item["identity"] for item in active], true_identity=None,
        )
        # Legacy decoy distances refer to the nearest legal code, not decoy truth.
        row["distance"] = row["distance_to_nearest_legal"]
        row["hamming_distance"] = row["distance"]
        decoy_results.append(row)

    exact_matches = {
        entry["identity"]: bool(by_identity.get(entry["identity"], {}).get(
            "correct_identity_recovery", False
        )) for entry in active
    }
    if observed_order is None:
        observed_order = [
            entry["identity"] for entry in active
            if exact_matches.get(entry["identity"], False)
        ]
    expected_order = [entry["identity"] for entry in active]
    chain = validate_chain_observation(observed_order, expected_order, exact_matches)
    chain["exact_registered_codewords"] = chain.pop("exact_stage_commitments")
    chain["evidence_scope"] = "known_order_registered_prefix_recovery_only"
    chain["cryptographic_binding_status"] = "unverified"

    active_accepts = [bool(by_identity.get(entry["identity"], {}).get("distance_based_acceptance", False)) for entry in active]
    active_valid = [bool(by_identity.get(entry["identity"], {}).get("correct_identity_recovery", False)) for entry in active]
    inactive_accepts = [bool(by_identity.get(entry["identity"], {}).get("distance_based_acceptance", False)) for entry in inactive if entry["identity"] in by_identity]
    decoy_accepts = [row["distance_based_acceptance"] for row in decoy_results]
    decoy_valid_attributions = [row["valid_attribution"] for row in decoy_results]
    latest = active[-1]["identity"] if active else None
    latest_ok = bool(
        latest and by_identity.get(latest, {}).get("correct_identity_recovery", False)
        and chain["ordered_recovery_available"]
    )
    if latest_ok:
        final_attribution_status = "registered_prefix_recovered_crypto_unverified"
    elif chain["chain_status"] == "chain_anomaly_rejected":
        final_attribution_status = "chain_anomaly_rejected"
    else:
        final_attribution_status = "valid_attribution_rejected"
    illegal_total = len(inactive_accepts) + len(decoy_accepts)
    illegal_rejected = (len(inactive_accepts) - sum(inactive_accepts)) + (len(decoy_accepts) - sum(decoy_accepts))
    return {
        "evaluator_version": EVALUATOR_VERSION,
        "decision_rules": DECISION_RULES,
        "decision_metrics": summarize_trials(candidate_results, decoy_results),
        "cryptographic_binding_status": "unverified",
        "full_chain_false_attribution_rate": None,
        "full_chain_test_count": 0,
        "protocol": manifest["protocol"],
        "q": int(manifest["q"]),
        "length": int(manifest["length"]),
        "num_stages": int(manifest["num_stages"]),
        "stage": int(stage),
        "replay_mode": "none",
        "active_identity_prefix": [entry["identity"] for entry in active],
        "wm_budget": None,
        "margin_weight": 0.0,
        "margin": 0.0,
        "margin_enabled": False,
        "current_identity": next(
            (entry["identity"] for entry in legal
             if int(entry["stage"]) == int(stage)),
            None,
        ),
        "threshold": calibration,
        "m0_decoy_distances": m0_distances,
        "candidate_results": candidate_results,
        "mt_decoy_results": decoy_results,
        "legal_identity_acceptance_rate": (sum(active_accepts) / len(active_accepts) if active_accepts else 0.0),
        "legal_valid_attribution_rate": (sum(active_valid) / len(active_valid) if active_valid else 0.0),
        "complete_prefix_recovery_rate": 1.0 if chain["ordered_recovery_available"] else 0.0,
        "latest_authorized_holder_identification_rate": None,
        "latest_registered_identity_prefix_recovery_rate": 1.0 if latest_ok else 0.0,
        "illegal_prefix_rejection_rate": (illegal_rejected / illegal_total if illegal_total else 1.0),
        "decoy_fpr": (sum(decoy_accepts) / len(decoy_accepts) if decoy_accepts else 0.0),
        "decoy_valid_attribution_rate": (
            sum(decoy_valid_attributions) / len(decoy_valid_attributions)
            if decoy_valid_attributions else 0.0
        ),
        "clean_accuracy_m0": clean_accuracy_m0,
        "clean_accuracy_mt": clean_accuracy_mt,
        "clean_accuracy_delta": (
            clean_accuracy_mt - clean_accuracy_m0
            if clean_accuracy_m0 is not None and clean_accuracy_mt is not None else None
        ),
        "final_attribution_status": final_attribution_status,
        "chain_status": chain["chain_status"],
        "acceptance_semantics": {
            "accepted": "distance_based_acceptance (legacy compatibility)",
            "valid_attribution": "legacy alias of single_identity_accepted; not cryptographic proof or full-chain attribution",
            "exact_codeword_match": "diagnostic equality to source expected code; decision uses unique_exact_legal_match",
            "commitment_match_source": "unverified; top-1 labels cannot verify cryptographic binding",
            "legal_valid_attribution_rate": "active legal correct identity recovery under output decision",
            "decoy_valid_attribution_rate": "legacy alias of measured decoy single-identity false acceptance",
        },
        "chain": chain,
        "feature_prototype_used_as_evidence": False,
    }


def write_codeword_artifact(
    result: Mapping[str, Any],
    output_path: str,
    samples_per_position: int,
    epoch: int | None,
    seed: int | None,
) -> str:
    """Write a short Chinese summary without modifying evaluation JSON history."""
    active_stage = int(result.get("stage", 1))
    candidate = next(
        (
            row for row in result.get("candidate_results", [])
            if row.get("identity") == result.get("current_identity")
        ),
        {},
    )
    threshold = result.get("threshold") or {}
    text = "\n".join([
        "# K=%s Codeword 实验记录" % result.get("num_stages", "unknown"),
        "",
        "## 配置",
        "- K=%s，stage=%s，q=%s，L=%s" % (
            result.get("num_stages", "unknown"),
            result.get("stage", "unknown"),
            result.get("q", "unknown"),
            result.get("length", "unknown"),
        ),
        "- Current identity: %s" % result.get("current_identity"),
        "- replay_mode: %s" % result.get("replay_mode", "none"),
        "- active_identity_prefix: %s" % result.get("active_identity_prefix"),
        "- wm_budget: %s" % result.get("wm_budget"),
        "- margin_weight: %s" % result.get("margin_weight", 0.0),
        "- margin: %s" % result.get("margin", 0.0),
        "- margin_enabled: %s" % result.get("margin_enabled", False),
        "- samples_per_position: %s" % samples_per_position,
        "- epoch: %s" % (epoch if epoch is not None else "unknown"),
        "- seed: %s" % (seed if seed is not None else "unknown"),
        "",
        "## 结果",
        "- Clean test accuracy M0: %s" % result.get("clean_accuracy_m0"),
        "- Clean test accuracy Mt: %s" % result.get("clean_accuracy_mt"),
        "- Clean accuracy delta (Mt-M0): %s" % result.get("clean_accuracy_delta"),
        "- Query exact recovery: %s" % candidate.get("exact_codeword_match"),
        "- Cryptographic binding: unverified",
        "- Query single-identity acceptance: %s" % candidate.get("single_identity_accepted"),
        "- Final attribution status: `%s`" % result.get("final_attribution_status"),
        "- Distance-based decoy FPR: %s" % result.get("decoy_fpr"),
        "- Decoy single-identity false acceptance rate: %s" % result.get("decoy_valid_attribution_rate"),
        "- Full-chain false attribution: not tested (null)",
        "",
        "## 限制",
        "M0 distance threshold 状态（threshold=%s，degenerate_null=%s）；不能将 distance-based FPR 解释为最终误归因率。"
        % (threshold.get("threshold"), threshold.get("degenerate_null")),
        "身份接受仅表示注册代码字精确匹配且位于当前激活范围；未验证密码学绑定或完整链错误归因。",
        "",
    ])
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)
    return str(path)


def collect_top1(model, loader, device: str, codeword_length: int | None = None) -> list[int]:
    """Collect only model top-1 labels; no feature/prototype access."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("black-box evaluation requires torch: %s" % exc)
    was_training = model.training
    outputs: list[int] = []
    try:
        model.eval()
        with torch.no_grad():
            for inputs, _ in loader:
                logits = model(inputs.to(device))
                outputs.extend(logits.argmax(dim=1).detach().cpu().tolist())
    finally:
        model.train(was_training)
    values = [int(value) for value in outputs]
    if codeword_length and len(values) > codeword_length:
        if len(values) % codeword_length:
            raise ValueError("ordered trigger count is not divisible by codeword length")
        # Multiple samples per position are reduced by deterministic majority
        # vote; no feature or confidence value enters the observation.
        per_position = len(values) // codeword_length
        reduced = []
        for position in range(codeword_length):
            chunk = values[position * per_position:(position + 1) * per_position]
            counts = {symbol: chunk.count(symbol) for symbol in set(chunk)}
            reduced.append(min(counts, key=lambda symbol: (-counts[symbol], symbol)))
        return reduced
    return values


def _load_model(path: str, device: str):
    import torch
    import torch.nn as nn
    raw = torch.load(path, map_location=device, weights_only=False)
    if isinstance(raw, nn.Module):
        return raw.to(device)
    if isinstance(raw, dict) and isinstance(raw.get("net"), nn.Module):
        return raw["net"].to(device)
    raise TypeError("checkpoint must contain a serialized torch module or net module")


def _load_checkpoint_metadata(path: str) -> dict[str, Any]:
    """Read optional training metadata without changing model loading."""
    import torch
    raw = torch.load(path, map_location="cpu", weights_only=False)
    return dict(raw) if isinstance(raw, dict) else {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate black-box cumulative codewords")
    parser.add_argument("--m0-checkpoint", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--stage", type=int, required=True)
    parser.add_argument("--query-root", required=True)
    parser.add_argument("--decoy-root", required=True)
    parser.add_argument("--train-db-path", default="./data",
                        help="CIFAR-10 root used for clean train loader construction")
    parser.add_argument("--test-db-path", default="./data",
                        help="CIFAR-10 root used for clean test evaluation")
    parser.add_argument(
        "--allow-clean-data-download", action="store_true",
        help="allow torchvision to download missing/incomplete clean CIFAR-10 data",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--samples-per-position", type=int, default=None,
        help="optional explicit samples/position; otherwise infer from query/decoy trees",
    )
    parser.add_argument("--membership-fpr", type=float, default=0.05)
    parser.add_argument("--out-dir", default="./results_codeword")
    parser.add_argument("--require-new-output-dir", action="store_true")
    parser.add_argument("--runname", default="codeword_eval")
    parser.add_argument("--epoch", type=int, default=None,
                        help="training epoch recorded in optional artifact")
    parser.add_argument("--seed", type=int, default=None,
                        help="training seed recorded in optional artifact")
    parser.add_argument("--write-artifact", action="store_true",
                        help="write artifacts/<runname>_summary.md")
    args = parser.parse_args()

    output = Path(args.out_dir) / ("%s.json" % args.runname)
    artifact_path = Path("artifacts") / (args.runname + "_summary.md")
    for path in ([output, artifact_path] if args.write_artifact else [output]):
        if path.exists():
            raise FileExistsError("refusing to overwrite historical output: %s" % path)
    provenance = source_record()
    if args.require_new_output_dir:
        reserve_new_directories([args.out_dir])

    import torch
    import torch.nn as nn
    from helpers.codeword_loader import get_codeword_loader
    from trainer_multi import test_clean

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    validate_manifest(manifest)
    manifest_hash = sha256_file(args.manifest)
    m0_hash = sha256_file(args.m0_checkpoint)
    if m0_hash != manifest["parent_hash"]:
        raise ValueError("evaluation M0 SHA256 differs from manifest parent_hash")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m0 = _load_model(args.m0_checkpoint, device)
    mt = _load_model(args.checkpoint, device)
    mt_metadata = _load_checkpoint_metadata(args.checkpoint)
    if args.require_new_output_dir:
        if mt_metadata.get("manifest_sha256") != manifest_hash:
            raise ValueError("checkpoint/manifest SHA256 mismatch")
        if mt_metadata.get("stage") != args.stage:
            raise ValueError("checkpoint/evaluation stage mismatch")
        if args.stage == 1 and mt_metadata.get("base_checkpoint_sha256") != m0_hash:
            raise ValueError("stage 1 checkpoint parent differs from evaluation M0")
    entries = [dict(item) for item in manifest["entries"]]
    legal = [entry for entry in entries if entry["kind"] == "legal"]
    decoys = [entry for entry in entries if entry["kind"] == "decoy"]
    query_root = Path(args.query_root)
    decoy_root = Path(args.decoy_root)

    inferred_query_samples = infer_samples_per_position(
        args.manifest, str(query_root), expected_kind="legal"
    )
    inferred_decoy_samples = infer_samples_per_position(
        args.manifest, str(decoy_root), expected_kind="decoy"
    )
    if inferred_query_samples != inferred_decoy_samples:
        raise ValueError(
            "query/decoy samples_per_position mismatch: query=%d decoy=%d"
            % (inferred_query_samples, inferred_decoy_samples)
        )
    samples_per_position = inferred_query_samples
    if args.samples_per_position is not None and args.samples_per_position != samples_per_position:
        raise ValueError(
            "--samples-per-position=%d does not match data contract=%d"
            % (args.samples_per_position, samples_per_position)
        )

    # Validate position filenames and labels before collecting any top-1
    # outputs.  This prevents a filesystem/order mistake from becoming an
    # apparently meaningful observed codeword.
    for entry in legal:
        read_codeword_training_contract(
            args.manifest, str(query_root), entry["identity"],
            samples_per_position, expected_kind="legal",
        )
    for entry in decoys:
        read_codeword_training_contract(
            args.manifest, str(decoy_root), entry["identity"],
            samples_per_position, expected_kind="decoy",
        )

    def observe(model, root, selected):
        return {
            entry["identity"]: collect_top1(
                model, get_codeword_loader(str(root / entry["directory"]), args.batch_size), device,
                # Keep all per-position samples for diagnostics.  The
                # evaluator reduces them to an observed codeword separately.
                codeword_length=None,
            ) for entry in selected
        }

    raw_candidate_predictions = observe(mt, query_root, legal)
    raw_m0_decoy_predictions = observe(m0, decoy_root, decoys)
    raw_mt_decoy_predictions = observe(mt, decoy_root, decoys)
    candidate_observed = {
        identity: _observed_codeword_from_predictions(predictions, manifest["length"])
        for identity, predictions in raw_candidate_predictions.items()
    }
    m0_decoy_observed = {
        identity: _observed_codeword_from_predictions(predictions, manifest["length"])
        for identity, predictions in raw_m0_decoy_predictions.items()
    }
    mt_decoy_observed = {
        identity: _observed_codeword_from_predictions(predictions, manifest["length"])
        for identity, predictions in raw_mt_decoy_predictions.items()
    }

    # Reuse the project's CIFAR-10 test loader and clean-accuracy routine.
    clean_test_loader = load_clean_test_loader(
        args.train_db_path,
        args.test_db_path,
        args.batch_size,
        allow_clean_data_download=args.allow_clean_data_download,
    )
    clean_criterion = nn.CrossEntropyLoss()
    clean_accuracy_m0 = test_clean(m0, clean_criterion, os.devnull, clean_test_loader, device)
    clean_accuracy_mt = test_clean(mt, clean_criterion, os.devnull, clean_test_loader, device)
    result = evaluate_codeword_observations(
        manifest, candidate_observed, m0_decoy_observed, mt_decoy_observed,
        stage=args.stage, max_fpr=args.membership_fpr,
        observed_order=[entry["identity"] for entry in legal if entry["stage"] <= args.stage],
        candidate_position_predictions=raw_candidate_predictions,
        mt_decoy_position_predictions=raw_mt_decoy_predictions,
        clean_accuracy_m0=clean_accuracy_m0,
        clean_accuracy_mt=clean_accuracy_mt,
    )
    result["samples_per_position"] = samples_per_position
    result["source_provenance"] = provenance
    result["training_source_provenance"] = mt_metadata.get("source_provenance")
    result["input_provenance"] = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "m0_checkpoint": str(Path(args.m0_checkpoint).resolve()),
        "m0_sha256": m0_hash, "manifest_sha256": manifest_hash,
        "arguments": vars(args),
    }
    result["raw_top1_predictions"] = {
        "candidate_query": raw_candidate_predictions,
        "m0_decoy": raw_m0_decoy_predictions,
        "candidate_decoy": raw_mt_decoy_predictions,
    }
    result["training_run_audit"] = {
        key: mt_metadata.get(key) for key in (
            "stage_epochs", "seed", "batch_size", "actual_wm_samples_total",
            "finite_losses", "epoch_records",
        )
    }
    result["samples_per_position_source"] = "query_and_decoy_filesystem_contract"
    result["replay_mode"] = mt_metadata.get("replay_mode", "none")
    result["replay_used"] = bool(mt_metadata.get("replay_used", False))
    recorded_prefix = mt_metadata.get("active_identity_prefix")
    if recorded_prefix is not None and recorded_prefix != result["active_identity_prefix"]:
        raise ValueError("checkpoint active prefix differs from evaluated manifest/stage")
    result["wm_budget"] = mt_metadata.get(
        "wm_budget", mt_metadata.get("wm_budget_per_epoch")
    )
    result["margin_weight"] = float(mt_metadata.get("margin_weight", 0.0))
    result["margin"] = float(mt_metadata.get("margin", 0.0))
    result["margin_enabled"] = bool(mt_metadata.get(
        "margin_enabled", result["margin_weight"] > 0.0
    ))
    os.makedirs(args.out_dir, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print("JSON -> %s" % output)
    if args.write_artifact:
        artifact_path = Path("artifacts") / (args.runname + "_summary.md")
        write_codeword_artifact(
            result, str(artifact_path), samples_per_position, args.epoch, args.seed
        )
        print("Artifact -> %s" % artifact_path)


if __name__ == "__main__":
    main()
