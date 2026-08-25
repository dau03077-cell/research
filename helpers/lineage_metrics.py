"""
Lineage metrics for watermark-based model ownership tracing.

Primary membership signal
-------------------------
query_wsr (watermark success rate on a trigger query set) is the main signal
for deciding whether a suspect model carries a given identity's watermark.
A high WSR on identity i's trigger set indicates the model was trained with
identity i's watermark active.

Separability diagnostic
-----------------------
feature_prototype_tracing measures how well the internal representations of
trigger inputs cluster near the prototype learned during watermark training.
It is a diagnostic for *why* the WSR is high (the watermark is encoded in
feature space) rather than a standalone membership test.  Use it to
distinguish genuine watermark inheritance from coincidental output matching.
"""

import numpy as np


# ---------------------------------------------------------------------------
# 1. Watermark Success Rate
# ---------------------------------------------------------------------------

def compute_wsr(preds, target_class):
    """Return the fraction of predictions equal to target_class.

    Parameters
    ----------
    preds : array-like of int
        Model predictions on a trigger query set.
    target_class : int
        The class label the watermark is designed to produce.

    Returns
    -------
    float
        WSR in [0, 1].
    """
    preds = np.asarray(preds)
    if preds.size == 0:
        return 0.0
    # Count how many outputs match the target label, then normalise.
    return float(np.mean(preds == target_class))


# ---------------------------------------------------------------------------
# 2. Calibrate membership threshold from decoy WSRs
# ---------------------------------------------------------------------------

def _legacy_membership_threshold(decoy_wsr_list, max_fpr=0.05):
    """Calibrate a WSR threshold so the identity-level FPR <= max_fpr.

    The threshold is the (1 - max_fpr) quantile of decoy WSRs, i.e. the value
    t such that at most max_fpr fraction of decoy identities exceed t.

    Parameters
    ----------
    decoy_wsr_list : list of float
        Per-decoy-identity WSR values measured on the base model M0 (no
        watermark).  These represent the null distribution.
    max_fpr : float
        Maximum allowed false-positive rate at the identity level.

    Returns
    -------
    float
        Threshold t.  A suspect is declared a member if wsr > t.
    """
    arr = np.asarray(decoy_wsr_list, dtype=float)
    if arr.size == 0:
        # No calibration data: fall back to a conservative threshold of 1.0
        # (nothing will be called a member).
        return 1.0
    # np.quantile(arr, q) returns the value below which fraction q of the data
    # falls, so fraction (1-q) of data EXCEEDS it — exactly our target FPR.
    threshold = float(np.quantile(arr, 1.0 - max_fpr))
    return threshold


# ---------------------------------------------------------------------------
# 3. Point membership decision
# ---------------------------------------------------------------------------

def calibrate_membership_threshold(decoy_wsr_list, max_fpr=0.05):
    """Calibrate a strict-``>`` threshold using only null decoy scores."""
    if not 0.0 <= float(max_fpr) <= 1.0:
        raise ValueError('max_fpr must be in [0, 1]')
    arr = np.asarray(decoy_wsr_list, dtype=float).reshape(-1)
    if not np.isfinite(arr).all():
        raise ValueError('decoy scores must be finite')
    n = int(arr.size)
    allowed = int(np.floor(float(max_fpr) * n + 1e-12))
    if n == 0:
        return {'threshold': 1.0, 'threshold_comparator': 'strict_gt',
                'n_decoys': 0, 'allowed_false_positives': 0,
                'empirical_m0_fpr': 0.0,
                'calibration_reason': 'no_decoys_conservative_threshold'}
    # Boundary ties are rejected by strict ``>``.  At target FPR=1, place the
    # threshold just below the minimum so all scores may pass.
    if allowed >= n:
        threshold = float(np.nextafter(np.min(arr), -np.inf))
    else:
        threshold = float(np.sort(arr)[::-1][allowed])
    empirical = float(np.sum(arr > threshold) / n)
    return {'threshold': threshold, 'threshold_comparator': 'strict_gt',
            'n_decoys': n, 'allowed_false_positives': allowed,
            'empirical_m0_fpr': empirical,
            'calibration_reason': (
                'conservative_order_statistic_with_tie_rejection'
                if empirical < float(max_fpr) else 'order_statistic')}


def compute_membership_threshold(decoy_wsr_list, max_fpr=0.05):
    """Return the calibrated strict-``>`` threshold."""
    return calibrate_membership_threshold(decoy_wsr_list, max_fpr)['threshold']

def is_member(wsr, threshold):
    """Return True if wsr exceeds the calibrated threshold.

    Parameters
    ----------
    wsr : float
    threshold : float

    Returns
    -------
    bool
    """
    # Strict inequality: equal to threshold is NOT considered a member.
    return wsr > threshold


# ---------------------------------------------------------------------------
# 4. Aggregate membership metrics
# ---------------------------------------------------------------------------

def compute_membership_metrics(candidate_wsrs, decoy_wsrs, threshold):
    """Compute TPR / FPR statistics for a membership audit.

    Parameters
    ----------
    candidate_wsrs : list of (identity_id, wsr, is_active) tuples
        Each tuple describes one watermark identity embedded in the suspect
        model.  is_active=True means the identity was actually trained into
        the model (ground-truth positive).
    decoy_wsrs : list of float
        One WSR value per decoy identity (ground-truth negative; never trained
        into the model).
    threshold : float
        Decision threshold from compute_membership_threshold.

    Returns
    -------
    dict with keys:
        active_tpr   : float  -- fraction of active identities called members
        inactive_fpr : float or None -- fraction of inactive identities called
                        members; None when no inactive identities are present
        decoy_fpr    : float  -- fraction of decoy identities called members
        threshold    : float  -- echoed back for traceability
    """
    active_wsrs = [wsr for (_id, wsr, is_active) in candidate_wsrs if is_active]
    inactive_wsrs = [wsr for (_id, wsr, is_active) in candidate_wsrs if not is_active]

    # TPR: among true-positive identities, fraction correctly detected.
    if len(active_wsrs) > 0:
        active_tpr = float(np.mean(np.array(active_wsrs) > threshold))
    else:
        active_tpr = None  # undefined when there are no active identities

    # FPR on inactive candidates: identities embedded at earlier stages that
    # the current model should NOT have inherited.
    if len(inactive_wsrs) > 0:
        inactive_fpr = float(np.mean(np.array(inactive_wsrs) > threshold))
    else:
        # Caller signalled no inactive candidates exist.
        inactive_fpr = None

    # FPR on decoy identities (the main false-positive control).
    if len(decoy_wsrs) > 0:
        decoy_fpr = float(np.mean(np.array(decoy_wsrs) > threshold))
    else:
        decoy_fpr = 0.0

    return {
        "active_tpr": active_tpr,
        "inactive_fpr": inactive_fpr,
        "decoy_fpr": decoy_fpr,
        "threshold": float(threshold),
        "threshold_comparator": "strict_gt",
        "n_decoys": len(decoy_wsrs),
    }


# ---------------------------------------------------------------------------
# 5. Prefix-match check against expected lineage stage
# ---------------------------------------------------------------------------

def compute_prefix_match(detected_ids, expected_prefix):
    """Compare detected member identities against the expected prefix.

    In a staged fine-tuning scenario, the expected prefix for stage k is the
    set of identity ids {0, 1, ..., k-1}.  This function checks whether the
    detection result matches that expectation exactly and reports errors.

    Parameters
    ----------
    detected_ids : list of int
        Identity ids declared as members by the membership test.
    expected_prefix : list of int
        Ground-truth set of identity ids that should be members.

    Returns
    -------
    dict with keys:
        exact_match       : bool
        detected_sorted   : list of int
        expected_sorted   : list of int
        false_positives   : list of int  -- in detected but not in expected
        false_negatives   : list of int  -- in expected but not in detected
    """
    detected_set = set(detected_ids)
    expected_set = set(expected_prefix)

    # Symmetric-difference decomposition for human-readable error reporting.
    false_positives = sorted(detected_set - expected_set)
    false_negatives = sorted(expected_set - detected_set)

    return {
        "exact_match": detected_set == expected_set,
        "detected_sorted": sorted(detected_set),
        "expected_sorted": sorted(expected_set),
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


# ---------------------------------------------------------------------------
# 6. Shared-target cross-activation rate
# ---------------------------------------------------------------------------

def compute_same_target_activation(preds, target_class, all_target_classes):
    """Fraction of ALL query samples where predicted class equals another
    identity's target class that is different from this identity's own target.

    Definition (corrected):
        same_target_nonmember_activation = mean(
            pred != own_target_class
            AND pred in {other_target_classes} \ {own_target_class}
        )
    where {other_target_classes} is the set of target classes assigned to OTHER
    identities (i.e., all_target_classes excluding the entry for identity i).

    This is the ``same-target non-member activation'' metric: it fires when the
    model's output is hijacked to a class that belongs to some other identity's
    watermark rather than identity i's own watermark.

    Parameters
    ----------
    preds : array-like of int
        Predictions on identity i's trigger set (ALL samples, not filtered).
    target_class : int
        Identity i's own target class.
    all_target_classes : list of int
        Target classes for ALL identities (may include target_class multiple
        times in the shared-target / modulo scenario).

    Returns
    -------
    float or None
        Rate over all samples (denominator = len(preds)), or None when no
        other identity exists (K=1) or all other identities share the same
        target class as identity i (would make the metric vacuous).
    """
    preds = np.asarray(preds, dtype=np.int64)
    if preds.size == 0:
        return None

    # Build the set of OTHER identity target classes (classes != own target).
    # If multiple identities share own target, none of them count as "other"
    # since predicting that class is consistent with this identity's watermark.
    other_classes = set(all_target_classes) - {target_class}
    if not other_classes:
        # All identities (including others) share the same target class;
        # the metric is undefined / vacuous.
        return None

    # Samples that landed on a class belonging to a different identity's target
    # and did NOT land on this identity's own target class.
    mask = np.isin(preds, list(other_classes))  # pred in other identity classes
    return float(mask.sum()) / preds.size


def compute_co_target_output_rate(preds, target_class, all_target_classes):
    """Output rate of the shared target class for identities that share it.

    For a non-member identity j that shares target_class with member identity i,
    this measures what fraction of j's predictions equal target_class.
    Used to assess whether the shared label inflates apparent WSR for
    non-members in K=20 modulo scenario.

    Returns float rate, or None if target_class is not shared.
    """
    preds = np.asarray(preds, dtype=np.int64)
    if preds.size == 0:
        return None
    # Check sharing
    n_sharing = sum(1 for t in all_target_classes if t == target_class)
    if n_sharing <= 1:
        return None
    return float((preds == target_class).sum()) / preds.size


# ---------------------------------------------------------------------------
# 7. Identify the latest fine-tuning holder
# ---------------------------------------------------------------------------

def compute_latest_holder(detected_ids, stage_assignments, expected_latest_stage=None):
    """Determine which fine-tuning stage is represented in the suspect model.

    Parameters
    ----------
    detected_ids : list of int
        Identity ids declared as members.
    stage_assignments : dict {identity_id: stage_number}
        Maps each identity to the fine-tuning stage at which it was embedded,
        e.g. {0: 1, 1: 2, 2: 3} for a three-stage lineage.
    expected_latest_stage : int or None
        The ground-truth latest stage that should be present if the model is
        the target stage-t checkpoint. When provided, ``correct`` is True iff
        ``latest_stage == expected_latest_stage``.  When None, ``correct`` is
        always True (caller did not provide ground truth for comparison).

    Returns
    -------
    dict with keys:
        latest_stage      : int or None  -- highest stage among detected ids
        latest_holder_ids : list of int  -- identity ids at latest_stage
        correct           : bool         -- whether latest_stage matches
                            expected_latest_stage (or True when no expectation
                            provided).
    """
    if not detected_ids:
        return {
            "latest_stage": None,
            "latest_holder_ids": [],
            "correct": expected_latest_stage is None,
        }

    # Map each detected id to its stage; skip ids not in stage_assignments.
    detected_stages = {
        ident: stage_assignments[ident]
        for ident in detected_ids
        if ident in stage_assignments
    }

    if not detected_stages:
        return {
            "latest_stage": None,
            "latest_holder_ids": [],
            "correct": expected_latest_stage is None,
        }

    # The latest stage is the maximum stage number among detected identities.
    latest_stage = max(detected_stages.values())

    # Collect all identity ids that sit at that maximum stage.
    latest_holder_ids = sorted(
        ident for ident, stage in detected_stages.items() if stage == latest_stage
    )

    # "Correct" is True iff latest_stage matches the external ground truth.
    # When no expected_latest_stage is provided, we cannot evaluate correctness
    # and return True as a neutral default (caller should provide the value).
    if expected_latest_stage is None:
        correct = True
    else:
        correct = (latest_stage == expected_latest_stage)

    return {
        "latest_stage": latest_stage,
        "latest_holder_ids": latest_holder_ids,
        "correct": correct,
    }


# ---------------------------------------------------------------------------
# 8. Ordered prefix recovery (main paper metric — order-sensitive)
# ---------------------------------------------------------------------------

def compute_ordered_prefix_recovery(detected_order, expected_order):
    """Order-sensitive chain recovery check for the main lineage metric.

    Unlike compute_prefix_match (which treats both arguments as unordered
    sets), this function requires that *detected_order* is identical to
    *expected_order* element-by-element.  The following cases are all
    rejected:

    * Missing identity   : expected [0,1,2], detected [0,2]
    * Extra identity     : expected [0,1,2], detected [0,1,2,3]
    * Substitution       : expected [0,1,2], detected [0,1,4]
    * Wrong order        : expected [0,1,2], detected [1,0,2]
    * Duplicate identity : expected [0,1,2], detected [0,1,1,2]
    * Empty detected     : expected [0,1,2], detected []

    Parameters
    ----------
    detected_order : list of int
        Identity ids in the order the membership test assigned them (e.g.
        sorted by stage_assignments, or returned by the detection pass).
        Must be a *list*, not a set — order matters here.
    expected_order : list of int
        Ground-truth identity sequence for this stage, drawn from the ledger's
        ``active_ids`` field in stage order (e.g. [0, 1, 2] for stage 3).

    Returns
    -------
    dict with keys:
        ordered_prefix_accepted : bool
            True only when detected_order == expected_order exactly.
        expected_order   : list of int  (echoed for traceability)
        detected_order   : list of int  (echoed for traceability)
        missing_ids      : list of int  -- in expected but not in detected
        extra_ids        : list of int  -- in detected but not in expected
        wrong_order      : bool         -- sets match but sequence differs
        has_duplicates   : bool         -- detected_order contains duplicates
        length_match     : bool         -- len(detected) == len(expected)
    """
    det = list(detected_order)
    exp = list(expected_order)

    # Duplicate check (set comparison would hide duplicates)
    has_duplicates = len(det) != len(set(det))

    det_set = set(det)
    exp_set = set(exp)

    missing_ids = sorted(exp_set - det_set)
    extra_ids   = sorted(det_set - exp_set)
    length_match = len(det) == len(exp)

    # Wrong order: same element sets, same lengths, but different sequence
    sets_match = (det_set == exp_set) and not has_duplicates and length_match
    wrong_order = sets_match and (det != exp)

    # Accept only if every condition is met
    ordered_prefix_accepted = (
        det == exp and not has_duplicates
    )

    return {
        "ordered_prefix_accepted": ordered_prefix_accepted,
        "expected_order": exp,
        "detected_order": det,
        "missing_ids":    missing_ids,
        "extra_ids":      extra_ids,
        "wrong_order":    wrong_order,
        "has_duplicates": has_duplicates,
        "length_match":   length_match,
    }
