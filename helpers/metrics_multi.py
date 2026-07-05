"""Metrics for the multi-identity / multi-watermark baseline.

All metrics are computed from the model's predicted classes on each identity's
trigger set. Each identity k owns one target class c_k (default c_k = k).

Returned by ``compute_multi_metrics`` (the dict consumed by train_multi.py):
  * wsr_per_id            : list[float], per-identity watermark success rate
                            (WSR_ID0, WSR_ID1, ...). WSR_IDk = fraction of
                            identity k's triggers predicted as its class c_k.
  * wsr_mean/wsr_min/wsr_std : summary stats across the K per-identity WSRs.
  * cross_activation_rate : average fraction of an identity's triggers that fire
                            SOME OTHER identity's target class (collision/leak).
                            Lower is better.
  * identity_tracing_acc  : pool all triggers; fraction whose predicted class
                            equals their own identity's target class (i.e. the
                            triggered response is attributable to the right
                            owner).

All functions are pure numpy; no torch dependency here.
"""
import numpy as np


def _as_1d(pred):
    """Coerce a prediction container to a flat 1-D int array."""
    return np.asarray(pred).reshape(-1)


def per_identity_wsr(preds_per_identity, target_classes):
    """Fraction of each identity's triggers classified as its own target class.
    Returns a list of K floats (0.0 for an identity with no triggers)."""
    wsr = []
    for preds, c in zip(preds_per_identity, target_classes):
        preds = _as_1d(preds)
        if preds.size == 0:
            wsr.append(0.0)
        else:
            wsr.append(float((preds == c).mean()))
    return wsr


def cross_activation_rate(preds_per_identity, target_classes):
    """Average fraction of an identity's triggers that fire ANY OTHER identity's
    target class. Measures watermark collision / leakage; lower is better."""
    tc = list(target_classes)
    total = 0.0
    count = 0
    for i, preds in enumerate(preds_per_identity):
        preds = _as_1d(preds)
        if preds.size == 0:
            continue
        other_classes = [tc[j] for j in range(len(tc)) if j != i]
        if not other_classes:
            continue
        total += float(np.isin(preds, other_classes).mean())
        count += 1
    return total / count if count else 0.0


def identity_tracing_accuracy(preds_per_identity, target_classes):
    """Pool every identity's triggers; a trigger is traced correctly when its
    predicted class equals its own identity's target class. Returns the overall
    fraction correct."""
    tc = list(target_classes)
    correct = 0
    total = 0
    for i, preds in enumerate(preds_per_identity):
        preds = _as_1d(preds)
        total += int(preds.size)
        correct += int((preds == tc[i]).sum())
    return float(correct) / total if total else 0.0


def compute_multi_metrics(preds_per_identity, target_classes):
    """Full metric dict consumed by train_multi.py (lower-case keys)."""
    wsr = per_identity_wsr(preds_per_identity, target_classes)
    wsr_arr = np.asarray(wsr, dtype=np.float64)
    return {
        'wsr_per_id': wsr,
        'wsr_mean': float(wsr_arr.mean()) if wsr_arr.size else 0.0,
        'wsr_min': float(wsr_arr.min()) if wsr_arr.size else 0.0,
        'wsr_std': float(wsr_arr.std()) if wsr_arr.size else 0.0,
        'cross_activation_rate': cross_activation_rate(preds_per_identity, target_classes),
        'identity_tracing_acc': identity_tracing_accuracy(preds_per_identity, target_classes),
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
    out['identity_tracing_acc'] = m['identity_tracing_acc']
    return out
