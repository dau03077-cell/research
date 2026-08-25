"""Standalone lineage watermark attribution evaluation.

Loads a base model M0 (no watermark) for threshold calibration and a suspect
model Mt, then determines which candidate watermark identities Mt carries using
a WSR-based membership test.  Includes a feature-prototype diagnostic to help
explain why the WSR is high or low.

Output files (all under --out_dir, named by --runname):
  lineage_{runname}.json   full results + metadata
  lineage_{runname}.csv    one row per candidate identity
  lineage_{runname}.txt    human-readable summary
  lineage_{runname}.png    K x K feature-trace confusion matrix

Usage example::

    python eval_lineage.py \\
        --m0_checkpoint ./checkpoint/m0.t7 \\
        --checkpoint    ./checkpoint/mt.t7 \\
        --stage 2 \\
        --num_candidates 3 \\
        --out_dir ./results \\
        --runname lineage_eval

The expected lineage prefix for stage t is {0, 1, ..., t-1}.
Threshold is calibrated on M0 decoy WSRs and is never adjusted after that.
"""
from __future__ import print_function

THIS_IS_A_DIAGNOSTIC_NOTE = (
    "Feature tracing is a trigger separability diagnostic only; "
    "it is not standalone evidence that the watermark was embedded."
)

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from eval_identity_tracing import _get_feature_extractor
from helpers.lineage_metrics import (
    compute_wsr,
    calibrate_membership_threshold,
    is_member,
    compute_membership_metrics,
    compute_prefix_match,
    compute_latest_holder,
    compute_same_target_activation,
    compute_ordered_prefix_recovery,
)
from helpers.loaders import getwmloader, getdataloader
from trainer_multi import collect_predictions


# ---------------------------------------------------------------------------
# Feature helpers
# ---------------------------------------------------------------------------

def _l2_normalize(vecs):
    """Row-wise L2 normalise a 2-D float32 array."""
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    return vecs / norms


def _compute_prototype(feats_normed):
    """Mean of L2-normalised vectors, then L2-normalise the result."""
    proto = feats_normed.mean(axis=0)
    norm = np.linalg.norm(proto)
    if norm < 1e-12:
        return proto
    return proto / norm


@torch.no_grad()
def _extract_feats_model(net, loader, device):
    """Return float32 [N, D] model feature array for all samples in loader."""
    all_feats = []
    for inputs, _ in loader:
        inputs = inputs.to(device)
        feats = net.extract_features(inputs)
        all_feats.append(feats.cpu().numpy())
    if not all_feats:
        return np.empty((0, 512), dtype=np.float32)
    return np.concatenate(all_feats, axis=0).astype(np.float32)


def _extract_feats_rgb(loader):
    """Return float32 [N, 3072] flattened RGB pixel array (no model, no grad).

    Reads images directly from the dataset's .imgs list via PIL so the
    standard wmloader normalisation is bypassed.
    """
    dataset = loader.dataset
    vecs = []
    for path, _ in dataset.imgs:
        img = Image.open(path).convert('RGB').resize((32, 32), Image.BILINEAR)
        arr = np.array(img, dtype=np.float32) / 255.0
        vecs.append(arr.flatten())
    if not vecs:
        return np.empty((0, 3072), dtype=np.float32)
    return np.stack(vecs, axis=0)


def _feature_proto_diagnostic(train_feats_list, query_feats_list, K):
    """Nearest-prototype assignment on pre-computed feature arrays.

    Parameters
    ----------
    train_feats_list : list of K float32 arrays [N_train_k, D]
    query_feats_list : list of K float32 arrays [N_query_k, D]
    K                : int

    Returns
    -------
    per_id_acc  : list of K floats
    conf_matrix : [K, K] int32 ndarray
    overall_acc : float
    """
    train_normed = [_l2_normalize(f.copy()) for f in train_feats_list]
    protos = np.stack(
        [_compute_prototype(train_normed[k]) for k in range(K)], axis=0
    )
    query_normed = [_l2_normalize(f.copy()) for f in query_feats_list]
    all_query = np.concatenate(query_normed, axis=0)
    all_true = np.concatenate(
        [np.full(len(query_feats_list[k]), k, dtype=np.int32) for k in range(K)],
        axis=0,
    )
    sim = all_query @ protos.T
    all_pred = sim.argmax(axis=1).astype(np.int32)

    per_id_acc = []
    for k in range(K):
        mask = all_true == k
        per_id_acc.append(
            float((all_pred[mask] == k).mean()) if mask.sum() > 0 else 0.0
        )

    conf_matrix = np.zeros((K, K), dtype=np.int32)
    for tr, pr in zip(all_true, all_pred):
        conf_matrix[tr, pr] += 1

    overall_acc = float((all_pred == all_true).mean()) if all_true.size > 0 else 0.0
    return per_id_acc, conf_matrix, overall_acc


# ---------------------------------------------------------------------------
# Clean accuracy
# ---------------------------------------------------------------------------

@torch.no_grad()
def _clean_accuracy(net, testloader, device):
    """Return clean test accuracy as a float in [0, 100]."""
    net.eval()
    correct = 0
    total = 0
    for inputs, targets in testloader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = net(inputs)
        _, predicted = torch.max(outputs, 1)
        correct += predicted.eq(targets).sum().item()
        total += targets.size(0)
    return 100.0 * correct / total if total > 0 else 0.0


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_confusion_matrix(conf_matrix, K, save_path, title='Lineage feature-trace confusion matrix'):
    """Save a K x K confusion-matrix heatmap PNG."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib not available; skipping PNG output.')
        return

    fig, ax = plt.subplots(figsize=(max(4, K), max(3, K)))
    try:
        import seaborn as sns
        sns.heatmap(
            conf_matrix,
            annot=True, fmt='d', cmap='Blues',
            xticklabels=['id_%d' % j for j in range(K)],
            yticklabels=['id_%d' % i for i in range(K)],
            ax=ax,
        )
    except ImportError:
        im = ax.imshow(conf_matrix, cmap='Blues', aspect='auto')
        plt.colorbar(im, ax=ax)
        ax.set_xticks(range(K))
        ax.set_xticklabels(['id_%d' % j for j in range(K)], rotation=45, ha='right')
        ax.set_yticks(range(K))
        ax.set_yticklabels(['id_%d' % i for i in range(K)])
        for i in range(K):
            for j in range(K):
                ax.text(
                    j, i, str(conf_matrix[i, j]),
                    ha='center', va='center', fontsize=8,
                    color='white' if conf_matrix[i, j] > conf_matrix.max() / 2 else 'black',
                )
    ax.set_xlabel('Predicted identity')
    ax.set_ylabel('True identity')
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Lineage watermark attribution evaluation.')

    parser.add_argument('--m0_checkpoint', required=True,
                        help='path to M0 (no-watermark) for threshold calibration')
    parser.add_argument('--checkpoint', required=True,
                        help='path to Mt (suspect model) to evaluate')
    parser.add_argument('--stage', required=True, type=int,
                        help='which stage Mt corresponds to (t)')
    parser.add_argument('--num_candidates', '-K', type=int, default=3,
                        help='number of candidate watermark identities (default 3)')
    parser.add_argument('--train_root', default='./data/lineage_train',
                        help='root dir with id_0..id_{K-1} train triggers '
                             '(default ./data/lineage_train)')
    parser.add_argument('--query_root', default='./data/lineage_query',
                        help='query trigger root, never used in training '
                             '(default ./data/lineage_query)')
    parser.add_argument('--decoy_root', default='./data/lineage_decoy',
                        help='decoy trigger root, never used in training '
                             '(default ./data/lineage_decoy)')
    parser.add_argument('--wm_lbl', default='labels.txt',
                        help='label file name inside each id_k/ directory '
                             '(default labels.txt)')
    parser.add_argument('--batch_size', type=int, default=100,
                        help='batch size for inference (default 100)')
    parser.add_argument('--membership_fpr', type=float, default=0.05,
                        help='target FPR for threshold calibration (default 0.05)')
    parser.add_argument('--out_dir', default='./results',
                        help='output directory (default ./results)')
    parser.add_argument('--runname', default='lineage_eval',
                        help='filename prefix for all output files (default lineage_eval)')
    parser.add_argument('--seed', type=int, default=0,
                        help='random seed (default 0)')
    parser.add_argument('--feature_mode', default='model', choices=['model', 'rgb'],
                        help='feature mode highlighted in TXT / PNG (default model)')
    parser.add_argument('--dataset', default='cifar10',
                        help='dataset name for clean accuracy (default cifar10)')
    parser.add_argument('--db_path', default='./data',
                        help='dataset root path (default ./data)')
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    K = args.num_candidates
    t = args.stage
    os.makedirs(args.out_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Step 1: Load M0 and Mt
    # ------------------------------------------------------------------
    print('Loading M0 checkpoint: %s' % args.m0_checkpoint)
    m0 = _get_feature_extractor(args.m0_checkpoint, device)
    print('M0 loaded.  device=%s' % device)

    print('Loading Mt checkpoint: %s' % args.checkpoint)
    mt = _get_feature_extractor(args.checkpoint, device)
    print('Mt loaded.  device=%s' % device)

    # ------------------------------------------------------------------
    # Step 2: Load DECOY loaders from decoy_root (read actual dirs)
    # ------------------------------------------------------------------
    decoy_root = args.decoy_root
    if os.path.isdir(decoy_root):
        decoy_dirs = sorted(
            d for d in os.listdir(decoy_root)
            if os.path.isdir(os.path.join(decoy_root, d)) and d.startswith('id_')
        )
    else:
        decoy_dirs = []
    num_decoys = len(decoy_dirs)
    print('Found %d decoy dirs in %s: %s' % (num_decoys, decoy_root, decoy_dirs))

    decoy_loaders = []
    decoy_target_classes = []
    for d in decoy_dirs:
        dpath = os.path.join(decoy_root, d)
        dl = getwmloader(dpath, args.batch_size, args.wm_lbl)
        decoy_loaders.append(dl)
        labels = [int(lbl) for _, lbl in dl.dataset.imgs]
        decoy_target_classes.append(labels[0] if labels else 0)

    # ------------------------------------------------------------------
    # Step 3: Compute decoy WSR on M0
    # ------------------------------------------------------------------
    decoy_wsr_m0 = []
    for i, (dl, tc) in enumerate(zip(decoy_loaders, decoy_target_classes)):
        preds = collect_predictions(m0, dl, device)
        wsr = compute_wsr(preds, tc)
        decoy_wsr_m0.append(wsr)
        print('  M0 decoy %s: target_class=%d  wsr=%.4f' % (decoy_dirs[i], tc, wsr))

    # ------------------------------------------------------------------
    # Step 4: Calibrate threshold from M0 decoy WSRs
    # ------------------------------------------------------------------
    calibration = calibrate_membership_threshold(
        decoy_wsr_m0, max_fpr=args.membership_fpr)
    threshold = calibration['threshold']
    calibration_note = (
        'Threshold calibrated on M0 decoy. '
        'Will NOT be adjusted based on Mt results.'
    )
    n_decoys_used = calibration['n_decoys']
    if n_decoys_used < 20:
        calibration_note += (
            ' WARNING: only %d decoy identities used; FPR estimate has high '
            'variance and is DIAGNOSTIC ONLY, not a formal FPR guarantee. '
            'Use >= 20 decoy identities for reliable FPR <= %.2f calibration.'
            % (n_decoys_used, args.membership_fpr)
        )
    else:
        calibration_note += (
            ' Empirical FPR estimated on %d decoy identities.' % n_decoys_used
        )
    empirical_fpr_m0 = calibration['empirical_m0_fpr']

    # ------------------------------------------------------------------
    # Step 5: Log calibration note
    # ------------------------------------------------------------------
    print('Threshold calibrated on M0 decoy. Will NOT be adjusted based on Mt results.')
    print('threshold=%.6f  comparator=%s (target_fpr=%.3f  n_decoys=%d '
          'allowed_false_positives=%d empirical_m0_fpr=%.4f)'
          % (threshold, calibration['threshold_comparator'], args.membership_fpr,
             n_decoys_used, calibration['allowed_false_positives'],
             empirical_fpr_m0))

    # ------------------------------------------------------------------
    # Load candidate QUERY and TRAIN loaders
    # ------------------------------------------------------------------
    query_loaders = []
    query_target_classes = []
    train_loaders = []
    for k in range(K):
        qpath = os.path.join(args.query_root, 'id_%d' % k)
        assert os.path.isdir(qpath), 'Missing query trigger dir %s' % qpath
        ql = getwmloader(qpath, args.batch_size, args.wm_lbl)
        query_loaders.append(ql)
        labels = [int(lbl) for _, lbl in ql.dataset.imgs]
        query_target_classes.append(labels[0] if labels else 0)

        tpath = os.path.join(args.train_root, 'id_%d' % k)
        assert os.path.isdir(tpath), 'Missing train trigger dir %s' % tpath
        tl = getwmloader(tpath, args.batch_size, args.wm_lbl)
        train_loaders.append(tl)

    all_target_classes = query_target_classes

    # ------------------------------------------------------------------
    # Step 6: Compute query WSR for each candidate on Mt
    # ------------------------------------------------------------------
    candidate_wsr_map = {}   # id -> wsr
    for k in range(K):
        preds = collect_predictions(mt, query_loaders[k], device)
        wsr = compute_wsr(preds, query_target_classes[k])
        candidate_wsr_map[k] = wsr
        print('  Mt candidate id_%d: target_class=%d  query_wsr=%.4f'
              % (k, query_target_classes[k], wsr))

    # Compute decoy WSR on Mt for membership_metrics reporting
    decoy_wsr_mt = []
    decoy_results = []
    for i, (dl, tc) in enumerate(zip(decoy_loaders, decoy_target_classes)):
        preds = collect_predictions(mt, dl, device)
        wsr = compute_wsr(preds, tc)
        decoy_wsr_mt.append(wsr)
        decoy_results.append({
            'identity': decoy_dirs[i], 'score': round(wsr, 6),
            'is_member': is_member(wsr, threshold),
        })

    # ------------------------------------------------------------------
    # Step 7: Determine active_ids
    # ------------------------------------------------------------------
    active_ids = [k for k in range(K) if is_member(candidate_wsr_map[k], threshold)]
    print('Active ids (is_member): %s' % active_ids)

    # ------------------------------------------------------------------
    # Step 8: Compute all lineage metrics
    # ------------------------------------------------------------------
    # Expected prefix for stage t: identities 0..(t-1)
    expected_prefix = list(range(t))

    prefix_match = compute_prefix_match(active_ids, expected_prefix)

    # stage_assignments: identity k was embedded at stage k+1
    stage_assignments = {k: k + 1 for k in range(K)}

    # IMPORTANT: The current protocol produces only an unordered membership set
    # (WSR threshold test).  It does NOT produce an observed authorization order.
    # Sorting active_ids by stage_assignments would be using the ledger to
    # fabricate an observed order — that is information leakage and is forbidden.
    # Instead we mark ordered recovery as unavailable for this protocol.
    _OPR_REASON = (
        "current membership-only protocol (WSR threshold) does not observe "
        "authorization order; ordered recovery requires a future codeword-based "
        "protocol that decodes stage commitments from model outputs"
    )
    ordered_recovery = {
        "ordered_recovery_available": False,
        "ordered_prefix_accepted": None,
        "observed_order": None,
        "expected_order": expected_prefix,
        "membership_detected_ids": sorted(active_ids),
        "missing_ids": sorted(set(expected_prefix) - set(active_ids)),
        "extra_ids":   sorted(set(active_ids) - set(expected_prefix)),
        "wrong_order": False,
        "has_duplicates": False,
        "ordered_recovery_reason": _OPR_REASON,
    }

    latest_holder = compute_latest_holder(active_ids, stage_assignments,
                                          expected_latest_stage=t)

    # membership_metrics: for each candidate, mark is_active = (k < t)
    candidate_wsrs_tuples = [
        (k, candidate_wsr_map[k], k < t)
        for k in range(K)
    ]
    membership_metrics = compute_membership_metrics(
        candidate_wsrs_tuples, decoy_wsr_mt, threshold
    )

    # same_target_activation: per candidate on Mt predictions
    same_target_map = {}
    raw_preds_map = {}
    for k in range(K):
        preds_k = collect_predictions(mt, query_loaders[k], device)
        raw_preds_map[k] = preds_k.tolist()
        sta = compute_same_target_activation(
            preds_k, query_target_classes[k], all_target_classes
        )
        same_target_map[k] = sta

    # Fix 3: same_target_nonmember_activation and co_target_output_rate
    # Strictly distinguish three metrics:
    #   cross_target_activation (same_target_map): for each candidate query,
    #     fraction of preds landing on OTHER identity's target classes.
    #   same_target_nonmember_activation: for INACTIVE candidates whose target
    #     class is shared with an active member, their query WSR (= fraction
    #     predicted as their own target). This is NOT cross-activation; it
    #     measures whether the model outputs the shared class for a non-member.
    #   co_target_output_rate: per inactive candidate, output rate of the shared
    #     target class (via compute_co_target_output_rate).
    from helpers.lineage_metrics import compute_co_target_output_rate
    active_target_classes_list = [query_target_classes[k]
                                  for k in range(K) if is_member(candidate_wsr_map[k], threshold)]
    stna_values = []
    stna_details = []
    co_target_details = []
    for k in range(K):
        if is_member(candidate_wsr_map[k], threshold):
            continue   # skip active members
        tc = query_target_classes[k]
        preds_k = np.array(raw_preds_map[k], dtype=np.int64)
        # same_target_nonmember_activation = query WSR of inactive identity
        # when its target class is shared with an active member
        if tc in active_target_classes_list:
            wsr_val = compute_wsr(preds_k, tc)
            stna_values.append(wsr_val)
            stna_details.append({'identity_id': k, 'target_class': tc,
                                  'query_wsr': wsr_val})
        # co_target_output_rate: uses lineage_metrics helper
        co_rate = compute_co_target_output_rate(preds_k, tc, all_target_classes)
        co_target_details.append({'identity_id': k, 'target_class': tc,
                                   'co_target_output_rate': co_rate})

    same_target_nonmember_activation_mean = (float(np.mean(stna_values))
                                              if stna_values else None)
    same_target_nonmember_activation_max  = (float(np.max(stna_values))
                                              if stna_values else None)
    from helpers.lineage_metrics import compute_wsr as _compute_wsr

    # ------------------------------------------------------------------
    # Step 9: Feature prototype diagnostic
    # ------------------------------------------------------------------
    print()
    print('--- Feature prototype diagnostic ---')
    print(THIS_IS_A_DIAGNOSTIC_NOTE)

    # Model features (mt.extract_features)
    train_feats_model = []
    query_feats_model = []
    for k in range(K):
        tf = _extract_feats_model(mt, train_loaders[k], device)
        qf = _extract_feats_model(mt, query_loaders[k], device)
        train_feats_model.append(tf)
        query_feats_model.append(qf)

    per_id_acc_model, conf_model, overall_acc_model = _feature_proto_diagnostic(
        train_feats_model, query_feats_model, K
    )
    print('Model-feature trace accuracy: overall=%.4f  per_id=%s'
          % (overall_acc_model, ['%.4f' % a for a in per_id_acc_model]))

    # RGB features (no model, flatten pixels)
    train_feats_rgb = []
    query_feats_rgb = []
    for k in range(K):
        tf = _extract_feats_rgb(train_loaders[k])
        qf = _extract_feats_rgb(query_loaders[k])
        train_feats_rgb.append(tf)
        query_feats_rgb.append(qf)

    per_id_acc_rgb, conf_rgb, overall_acc_rgb = _feature_proto_diagnostic(
        train_feats_rgb, query_feats_rgb, K
    )
    print('RGB-feature trace accuracy: overall=%.4f  per_id=%s'
          % (overall_acc_rgb, ['%.4f' % a for a in per_id_acc_rgb]))

    print()
    print('DISCLAIMER: ' + THIS_IS_A_DIAGNOSTIC_NOTE)

    # Select confusion matrix to plot based on --feature_mode
    conf_to_plot = conf_model if args.feature_mode == 'model' else conf_rgb

    # ------------------------------------------------------------------
    # Clean accuracy on Mt
    # ------------------------------------------------------------------
    print('Computing Mt clean accuracy ...')
    _, testloader, _ = getdataloader(
        args.dataset, args.db_path, args.db_path, args.batch_size
    )
    if testloader is not None:
        clean_acc_mt = _clean_accuracy(mt, testloader, device)
        print('Mt clean accuracy: %.2f%%' % clean_acc_mt)
    else:
        clean_acc_mt = None
        print('Could not load test dataset; clean_acc_mt set to None.')

    # ------------------------------------------------------------------
    # Step 10: Assemble candidate_results for outputs
    # ------------------------------------------------------------------
    candidate_results = []
    for k in range(K):
        candidate_results.append({
            'id': k,
            'target_class': query_target_classes[k],
            'query_wsr': round(candidate_wsr_map[k], 6),
            'is_member': is_member(candidate_wsr_map[k], threshold),
            'trace_acc_model': round(per_id_acc_model[k], 6),
            'trace_acc_rgb': round(per_id_acc_rgb[k], 6),
        })

    results = {
        'm0_checkpoint': os.path.abspath(args.m0_checkpoint),
        'mt_checkpoint': os.path.abspath(args.checkpoint),
        'stage': t,
        'threshold': round(threshold, 6),
        'threshold_comparator': calibration['threshold_comparator'],
        'n_decoys': calibration['n_decoys'],
        'allowed_false_positives': calibration['allowed_false_positives'],
        'empirical_m0_fpr': round(calibration['empirical_m0_fpr'], 6),
        'calibration_reason': calibration['calibration_reason'],
        'calibration_note': calibration_note,
        'n_decoys_used': n_decoys_used,
        'empirical_fpr_m0': round(empirical_fpr_m0, 6),
        'expected_latest_stage': t,
        'detected_latest_stage': latest_holder['latest_stage'],
        'latest_holder_correct': latest_holder['correct'],
        'candidate_results': candidate_results,
        'membership_detected_ids': sorted(active_ids),
        'prefix_match': prefix_match,
        # ---- ordered chain recovery ----
        # ordered_recovery_available=False because the current membership-only
        # protocol (WSR threshold) does not produce an observed authorization
        # order.  All fields that would require an observed order are None.
        # Using stage_assignments to sort active_ids would be information leakage
        # (the ledger is used to fabricate the observed order) and is forbidden.
        'ordered_recovery': {
            'ordered_recovery_available':  ordered_recovery['ordered_recovery_available'],
            'ordered_prefix_accepted':     ordered_recovery['ordered_prefix_accepted'],
            'observed_order':              ordered_recovery['observed_order'],
            'expected_order':              ordered_recovery['expected_order'],
            'membership_detected_ids':     ordered_recovery['membership_detected_ids'],
            'missing_ids':                 ordered_recovery['missing_ids'],
            'extra_ids':                   ordered_recovery['extra_ids'],
            'wrong_order':                 ordered_recovery['wrong_order'],
            'has_duplicates':              ordered_recovery['has_duplicates'],
            'ordered_recovery_reason':     ordered_recovery['ordered_recovery_reason'],
        },
        'latest_holder': latest_holder,
        'active_tpr': membership_metrics['active_tpr'],
        'decoy_fpr': membership_metrics['decoy_fpr'],
        'mt_decoy_fpr': membership_metrics['decoy_fpr'],
        'mt_decoy_results': decoy_results,
        'clean_acc_mt': (round(clean_acc_mt, 4) if clean_acc_mt is not None else None),
        'feature_diagnostic_disclaimer': THIS_IS_A_DIAGNOSTIC_NOTE,
        'cross_target_activation': {str(k): same_target_map[k] for k in range(K)},
        'same_target_nonmember_activation_mean': same_target_nonmember_activation_mean,
        'same_target_nonmember_activation_max':  same_target_nonmember_activation_max,
        'same_target_nonmember_details': stna_details,
        'co_target_output_rate_details': co_target_details,
    }

    # JSON output
    json_path = os.path.join(args.out_dir, 'lineage_%s.json' % args.runname)
    with open(json_path, 'w') as jf:
        json.dump(results, jf, indent=2)
    print('JSON -> %s' % json_path)

    # CSV output (one row per candidate)
    csv_path = os.path.join(args.out_dir, 'lineage_%s.csv' % args.runname)
    csv_fields = [
        'id', 'target_class', 'query_wsr', 'is_member',
        'trace_acc_model', 'trace_acc_rgb',
    ]
    with open(csv_path, 'w', newline='') as cf:
        writer = csv.DictWriter(cf, fieldnames=csv_fields)
        writer.writeheader()
        for row in candidate_results:
            writer.writerow(row)
    print('CSV  -> %s' % csv_path)

    # TXT summary
    txt_path = os.path.join(args.out_dir, 'lineage_%s.txt' % args.runname)
    sep = '-' * 70
    with open(txt_path, 'w') as tf:
        tf.write('Lineage Watermark Attribution Evaluation\n')
        tf.write('%s\n' % sep)
        tf.write('Run name       : %s\n' % args.runname)
        tf.write('M0 checkpoint  : %s\n' % os.path.abspath(args.m0_checkpoint))
        tf.write('Mt checkpoint  : %s\n' % os.path.abspath(args.checkpoint))
        tf.write('Stage          : %d\n' % t)
        tf.write('Num candidates : %d\n' % K)
        tf.write('Threshold      : %.6f  comparator=%s  (target_fpr=%.3f)\n'
                 % (threshold, calibration['threshold_comparator'],
                    args.membership_fpr))
        tf.write('Decoys used    : %d  allowed_false_positives=%d\n'
                 % (calibration['n_decoys'], calibration['allowed_false_positives']))
        tf.write('Empirical M0 FPR: %.4f\n' % calibration['empirical_m0_fpr'])
        tf.write('Calibration    : %s\n' % calibration_note)

        tf.write('%s\n' % sep)
        tf.write('DISCLAIMER: %s\n' % THIS_IS_A_DIAGNOSTIC_NOTE)
        tf.write('%s\n' % sep)
        tf.write('Candidate results '
                 '(query_wsr = membership signal; trace_acc = feature diagnostic):\n')
        tf.write('  %-6s  %-12s  %-10s  %-10s  %-16s  %s\n'
                 % ('id', 'target_class', 'query_wsr', 'is_member',
                    'trace_acc_model', 'trace_acc_rgb'))
        for row in candidate_results:
            tf.write('  %-6d  %-12d  %-10.4f  %-10s  %-16.4f  %.4f\n'
                     % (row['id'], row['target_class'], row['query_wsr'],
                        str(row['is_member']),
                        row['trace_acc_model'], row['trace_acc_rgb']))
        tf.write('%s\n' % sep)
        tf.write('Membership detected ids : %s\n' % sorted(active_ids))
        tf.write('Expected prefix         : %s\n' % expected_prefix)
        tf.write('Prefix match            : exact=%s  fp=%s  fn=%s\n'
                 % (prefix_match['exact_match'],
                    prefix_match['false_positives'],
                    prefix_match['false_negatives']))
        tf.write('%s\n' % sep)
        tf.write('[ORDERED CHAIN RECOVERY]\n')
        tf.write('  ordered_recovery_available : %s\n'
                 % ordered_recovery['ordered_recovery_available'])
        tf.write('  ordered_prefix_accepted    : %s\n'
                 % ordered_recovery['ordered_prefix_accepted'])
        tf.write('  observed_order             : %s\n'
                 % ordered_recovery['observed_order'])
        tf.write('  expected_order             : %s\n'
                 % ordered_recovery['expected_order'])
        tf.write('  membership_detected_ids    : %s\n'
                 % ordered_recovery['membership_detected_ids'])
        tf.write('  missing_ids                : %s\n'
                 % ordered_recovery['missing_ids'])
        tf.write('  extra_ids                  : %s\n'
                 % ordered_recovery['extra_ids'])
        tf.write('  wrong_order                : %s\n'
                 % ordered_recovery['wrong_order'])
        tf.write('  has_duplicates             : %s\n'
                 % ordered_recovery['has_duplicates'])
        tf.write('  reason                     : %s\n'
                 % ordered_recovery['ordered_recovery_reason'])
        tf.write('%s\n' % sep)
        tf.write('Expected latest stage  : %d\n' % t)
        tf.write('Detected latest stage  : %s\n' % latest_holder['latest_stage'])
        tf.write('Latest holder correct  : %s\n' % latest_holder['correct'])
        tf.write('Latest holder ids      : %s\n' % latest_holder['latest_holder_ids'])
        tpr_str = ('%.4f' % membership_metrics['active_tpr']
                   if membership_metrics['active_tpr'] is not None else 'N/A')
        tf.write('Active TPR          : %s\n' % tpr_str)
        tf.write('Decoy FPR (M0)      : %.4f  (empirical, %d decoys)\n'
                 % (empirical_fpr_m0, n_decoys_used))
        tf.write('Decoy FPR (Mt)      : %.4f\n' % membership_metrics['decoy_fpr'])
        tf.write('Mt decoy details (score, is_member):\n')
        for row in decoy_results:
            tf.write('  %-12s  %.6f  %s\n' %
                     (row['identity'], row['score'], row['is_member']))
        tf.write('Clean acc Mt        : %s\n'
                 % ('%.2f%%' % clean_acc_mt if clean_acc_mt is not None else 'N/A'))
        if same_target_nonmember_activation_mean is not None:
            tf.write('same_target_nonmember_activation_mean: %.4f\n'
                     % same_target_nonmember_activation_mean)
            tf.write('same_target_nonmember_activation_max:  %.4f\n'
                     % same_target_nonmember_activation_max)
        tf.write('%s\n' % sep)
    print('TXT  -> %s' % txt_path)

    # PNG confusion matrix (feature_mode selection)
    png_path = os.path.join(args.out_dir, 'lineage_%s.png' % args.runname)
    _plot_confusion_matrix(
        conf_to_plot, K, png_path,
        title='Lineage feature-trace confusion (%s)' % args.feature_mode,
    )
    print('PNG  -> %s' % png_path)

    # Console summary
    print()
    print(sep)
    print('Lineage Attribution Results  [%s]  stage=%d' % (args.runname, t))
    print(sep)
    print('DISCLAIMER: ' + THIS_IS_A_DIAGNOSTIC_NOTE)
    print(sep)
    print('threshold=%.6f  active_ids=%s' % (threshold, active_ids))
    print('prefix_match: exact=%s  fp=%s  fn=%s'
          % (prefix_match['exact_match'],
             prefix_match['false_positives'],
             prefix_match['false_negatives']))
    print('latest_holder: stage=%s  ids=%s'
          % (latest_holder['latest_stage'], latest_holder['latest_holder_ids']))
    tpr_str = ('%.4f' % membership_metrics['active_tpr']
               if membership_metrics['active_tpr'] is not None else 'N/A')
    print('active_tpr=%s  decoy_fpr=%.4f' % (tpr_str, membership_metrics['decoy_fpr']))
    print(sep)
    for row in candidate_results:
        print('  id_%d  target=%d  query_wsr=%.4f  is_member=%s'
              '  trace_acc_model=%.4f  trace_acc_rgb=%.4f'
              % (row['id'], row['target_class'], row['query_wsr'],
                 row['is_member'], row['trace_acc_model'], row['trace_acc_rgb']))
    print(sep)


if __name__ == '__main__':
    main()
