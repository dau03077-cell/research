"""Source-blind codeword decisions. Standard library only; no model access."""
from __future__ import annotations

from collections import Counter

EVALUATOR_VERSION = "codeword-output-decision-v2"
DECISION_RULES = {
    "aggregation": "position-wise majority top-1; ties choose smallest class label",
    "distance_condition": "minimum Hamming distance < fixed M0 threshold",
    "distance_acceptance": "distance condition AND unique nearest registered codeword",
    "single_identity_acceptance": (
        "distance acceptance AND unique exact legal codeword match AND identity in active prefix"
    ),
    "authorization": "registered active identity scope only; registry authenticity and cryptographic binding unverified",
    "truth_usage": "source labels used only after decision to count errors",
    "full_chain": "single-code observations are not full-chain trials; rate is null when not tested",
}


def decide_identity(observed, legal_registry, active_identity_prefix, calibration):
    """Decide using outputs and registered scope, never query truth/kind/expected ID.

    The caller supplies the legal registry, not a mixture filtered by query labels.
    Acceptance is an operational codeword decision, NOT cryptographic authorization.
    """
    observed = list(observed)
    registry = list(legal_registry)
    if not registry or len(observed) != 16:
        raise ValueError("nonempty legal registry and length-16 observation required")
    if any(type(value) is not int or not 0 <= value < 10 for value in observed):
        raise ValueError("observations must contain integer class labels 0..9")
    identities = [entry["identity"] for entry in registry]
    if len(set(identities)) != len(identities):
        raise ValueError("duplicate registry identity")
    active = list(active_identity_prefix)
    if len(set(active)) != len(active) or not set(active).issubset(identities):
        raise ValueError("active prefix must contain unique registered identities")
    if calibration.get("threshold_comparator") != "strict_lt":
        raise ValueError("only strict_lt calibration is supported")
    threshold = calibration["threshold"]
    if type(threshold) is not int or not 0 <= threshold <= 17:
        raise ValueError("threshold must be an integer in 0..17")
    distances = []
    for entry in registry:
        code = entry["codeword"]
        if len(code) != 16 or any(type(v) is not int or not 0 <= v < 10 for v in code):
            raise ValueError("registry codewords must contain 16 integer class labels 0..9")
        distances.append(sum(a != b for a, b in zip(observed, code)))
    minimum = min(distances)
    nearest = [identity for identity, d in zip(identities, distances) if d == minimum]
    exact = [identity for identity, d in zip(identities, distances) if d == 0]
    unique_exact = len(exact) == 1
    scope_ok = unique_exact and exact[0] in active
    distance_ok = minimum < threshold
    distance_accept = distance_ok and len(nearest) == 1
    accept = distance_accept and unique_exact and scope_ok
    return {
        "distance_to_nearest_legal": minimum,
        "nearest_identity": nearest[0] if len(nearest) == 1 else None,
        "nearest_candidates": nearest,
        "ambiguous_nearest": len(nearest) != 1,
        "distance_condition_passed": distance_ok,
        "distance_based_acceptance": distance_accept,
        "exact_matching_legal_identities": exact,
        "unique_exact_legal_match": unique_exact,
        "active_identity_scope_satisfied": scope_ok,
        "verifiable_authorization_conditions_satisfied": scope_ok,
        "authorization_conditions_checked": ["identity_registered", "identity_in_active_prefix"],
        "cryptographic_binding_status": "unverified",
        "registry_authenticity_status": "unverified",
        "single_identity_accepted": accept,
        "accepted_identity": exact[0] if accept else None,
    }


def score_identity_decision(decision, true_identity):
    """Attach ground truth only AFTER the source-blind decision (None = decoy)."""
    accepted = decision["single_identity_accepted"]
    return {
        "true_identity": true_identity,
        "correct_identity_recovery": bool(accepted and decision["accepted_identity"] == true_identity),
        "single_identity_false_acceptance": bool(accepted and decision["accepted_identity"] != true_identity),
    }


def observation_from_record(row, length=16):
    """Prefer raw grouped predictions, then saved aggregate; never use truth labels."""
    groups = row.get("position_predictions")
    if groups is not None:
        if len(groups) != length or any(not group for group in groups):
            raise ValueError("invalid position_predictions")
        if len({len(group) for group in groups}) != 1:
            raise ValueError("unequal sample counts across positions")
        if any(type(v) is not int or not 0 <= v < 10 for group in groups for v in group):
            raise ValueError("invalid raw prediction class")
        result = []
        for group in groups:
            counts = Counter(group)
            result.append(min(counts, key=lambda symbol: (-counts[symbol], symbol)))
        return result, "raw_position_predictions", result != row.get("observed_codeword", result)
    observed = row.get("observed_codeword", row.get("predictions"))
    if observed is None or len(observed) != length:
        raise ValueError("missing raw predictions and length-16 observed codeword")
    return list(observed), "saved_aggregate_only", False


def summarize_trials(candidate_rows, decoy_rows):
    """Counts use one codeword challenge as one trial, not individual images."""
    def metric(rows, field):
        count = sum(bool(row[field]) for row in rows)
        return {"count": count, "trials": len(rows), "rate": count / len(rows) if rows else None}

    result = {"decoy_" + field: metric(decoy_rows, field) for field in (
        "distance_condition_passed", "distance_based_acceptance", "unique_exact_legal_match",
        "active_identity_scope_satisfied", "verifiable_authorization_conditions_satisfied",
        "single_identity_false_acceptance",
    )}
    result["legal_single_identity_false_acceptance"] = metric(candidate_rows, "single_identity_false_acceptance")
    result["full_chain_false_attribution"] = {
        "count": None, "trials": 0, "rate": None, "status": "not_tested",
        "reason": "no independently constructed ordered full-chain challenge trials supplied",
    }
    return result
