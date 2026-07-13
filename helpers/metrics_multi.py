"""Metrics for the multi-identity / multi-watermark baseline.

All metrics are computed from the model's predicted classes on each identity's
trigger set. Each identity k owns one target class c_k (from its labels.txt).

Design notes on shared-target semantics (K > n_classes, modulo scheme)
-----------------------------------------------------------------------
When two identities share the same target class (e.g. K=20 on CIFAR-10 with
modulo labelling: identity 0 and identity 10 both target class 0), some
standard metrics become ill-defined or misleading:

  * cross_activation_rate: identity i's triggers predicting identity j's class
    is meaningless "collision" when i and j share the same class -- they are
    co-owners of that label, not intruders. This function therefore excludes
    co-class identities: "other classes" means DISTINCT target classes that are
    not identity i's own class, regardless of how many identities own it.

  * identity_tracing_accuracy: tracing an owner from a predicted class alone is
    structurally impossible when multiple identities share that class. This
    function returns None in that case (not a misleading float). Callers must
    handle None and should display "N/A (shared targets)".

Returned by ``compute_multi_metrics`` (consumed by train_multi.py):
  * wsr_per_id            : list[float], class-target WSR per identity.
                            WSR_IDk = fraction of identity k's triggers
                            predicted as c_k (its own target class).
  * wsr_mean/wsr_min/wsr_std : summary stats over wsr_per_id.
  * cross_activation_rate : avg fraction of identity i's triggers that predict
                            a DIFFERENT target class (co-class identities
                            excluded). Lower is better.
  * identity_tracing_acc  : float if all target classes are distinct, else None.
  * tracing_ambiguous     : bool, True when any two identities share a class.
  * target_collision      : bool, same as tracing_ambiguous (explicit alias).
  * collision_groups      : dict[int, list[int]] -- only populated when
                            target_collision is True. Maps target_class ->
                            list of identity indices that share it.

All functions are pure numpy; no torch dependency here.
"""
import numpy as np


# ---------------------------------------------------------------------------
# Helper: shared-target detection
# ---------------------------------------------------------------------------

def has_shared_targets(target_classes):
    """Return True if any two identities share the same target class."""
    return len(set(target_classes)) < len(target_classes)


def collision_groups(target_classes):
    """Return a dict mapping each target class to the list of identity indices
    that own it. Only classes with >= 2 owners are included. Empty dict means
    no collision."""
    from collections import defaultdict
    mapping = defaultdict(list)
    for k, c in enumerate(target_classes):
        mapping[int(c)].append(k)
    return {c: ids for c, ids in mapping.items() if len(ids) > 1}


def collision_description(target_classes):
    """Human-readable summary of the target-class collision situation."""
    n_ids = len(target_classes)
    n_distinct = len(set(target_classes))
    if n_ids == n_distinct:
        return 'none (all %d identities have distinct target classes)' % n_ids
    groups = collision_groups(target_classes)
    ids_per_class = n_ids // n_distinct if n_distinct else 0
    detail = ', '.join(
        'class %d: IDs %s' % (c, ids) for c, ids in sorted(groups.items())
    )
    return (
        '%d identities mapped to %d distinct classes '
        '(~%d identities per class). Class-label-only tracing is not possible. '
        'Collisions: %s' % (n_ids, n_distinct, ids_per_class, detail)
    )


# ---------------------------------------------------------------------------
# Core metric functions
# ---------------------------------------------------------------------------

def _as_1d(pred):
    """Coerce a prediction container to a flat 1-D int array."""
    return np.asarray(pred).reshape(-1)


def per_identity_wsr(preds_per_identity, target_classes):
    """Class-target WSR: fraction of each identity's triggers classified as its
    own target class c_k.  Returns a list of K floats (0.0 for empty triggers).
    Unchanged by shared-target scenarios -- WSR is always well-defined."""
    wsr = []
    for preds, c in zip(preds_per_identity, target_classes):
        preds = _as_1d(preds)
        if preds.size == 0:
            wsr.append(0.0)
        else:
            wsr.append(float((preds == c).mean()))
    return wsr


def cross_activation_rate(preds_per_identity, target_classes):
    """Average fraction of identity i's triggers that predict a DIFFERENT
    target class.

    'Different' means a class that is NOT identity i's own target class.
    Co-class identities (those sharing the same class as i) are NOT considered
    cross-activations -- they are co-owners of the same label.  This makes the
    metric meaningful even under the modulo/shared-label scheme.

    Lower is better (0.0 = no cross-class leakage, 1.0 = always fires another
    class).
    """
    tc = list(target_classes)
    distinct_classes = set(tc)
    total = 0.0
    count = 0
    for i, preds in enumerate(preds_per_identity):
        preds = _as_1d(preds)
        if preds.size == 0:
            continue
        own = tc[i]
        # 'other' = any distinct target class that is not own class
        other_classes = [c for c in distinct_classes if c != own]
        if not other_classes:
            # all identities share the same class; cross-activation undefined
            continue
        total += float(np.isin(preds, other_classes).mean())
        count += 1
    return total / count if count else 0.0


def identity_tracing_accuracy(preds_per_identity, target_classes):
    """Fraction of triggers whose predicted class uniquely maps back to the
    correct identity.

    Returns None (not a float) when any two identities share a target class,
    because the mapping predicted_class -> owner is inherently ambiguous.
    Callers must check for None before formatting as a percentage.
    """
    if has_shared_targets(target_classes):
        return None   # structurally impossible to trace from class label alone

    tc = list(target_classes)
    correct = 0
    total = 0
    for i, preds in enumerate(preds_per_identity):
        preds = _as_1d(preds)
        total += int(preds.size)
        correct += int((preds == tc[i]).sum())
    return float(correct) / total if total else 0.0


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def compute_multi_metrics(preds_per_identity, target_classes):
    """Full metric dict consumed by train_multi.py (lower-case keys).

    New keys vs. the original:
      tracing_ambiguous  -- bool, True when shared targets make tracing ill-defined
      target_collision   -- bool, same flag under a more explicit name
      collision_groups   -- dict[class -> [identity_ids]] when collision exists
    """
    wsr = per_identity_wsr(preds_per_identity, target_classes)
    wsr_arr = np.asarray(wsr, dtype=np.float64)
    shared = has_shared_targets(target_classes)
    return {
        'wsr_per_id': wsr,
        'wsr_mean': float(wsr_arr.mean()) if wsr_arr.size else 0.0,
        'wsr_min': float(wsr_arr.min()) if wsr_arr.size else 0.0,
        'wsr_std': float(wsr_arr.std()) if wsr_arr.size else 0.0,
        'cross_activation_rate': cross_activation_rate(
            preds_per_identity, target_classes),
        # None when shared targets (caller must handle)
        'identity_tracing_acc': identity_tracing_accuracy(
            preds_per_identity, target_classes),
        'tracing_ambiguous': shared,
        'target_collision': shared,
        'collision_groups': collision_groups(target_classes) if shared else {},
    }


def compute_all(preds_per_identity, target_classes):
    """Backward-compatible alias returning UPPER-CASE keys (older callers)."""
    m = compute_multi_metrics(preds_per_identity, target_classes)
    out = {}
    for i, v in enumerate(m['wsr_per_id']):
        out['WSR_ID%d' % i] = v
    out['WSR_mean'] = m['wsr_mean']
    out['WSR_min'] = m['wsr_min']
    out['WSR_std'] = m['wsr_std']
    out['cross_activation_rate'] = m['cross_activation_rate']
    # preserve None for callers that check for it
    out['identity_tracing_acc'] = m['identity_tracing_acc']
    out['tracing_ambiguous'] = m['tracing_ambiguous']
    out['target_collision'] = m['target_collision']
    out['collision_groups'] = m['collision_groups']
    return out
