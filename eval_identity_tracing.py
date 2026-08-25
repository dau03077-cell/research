"""Identity-tracing evaluation for a multi-watermark WatermarkNN checkpoint.

Loads a trained .t7 checkpoint, extracts 512-d feature vectors from train and
query trigger sets, builds per-identity prototypes from train features, assigns
each query sample to its nearest prototype by cosine similarity, and reports
tracing accuracy together with a set of feature-space geometry metrics.

This evaluation uses feature-space nearest-prototype retrieval, not model
classification output.

Output files (all under --out_dir, named by --runname):
  identity_trace_{runname}.json   full results + metadata
  identity_trace_{runname}.csv    one row per identity
  identity_trace_{runname}.txt    human-readable summary
  identity_trace_{runname}.png    K×K confusion-matrix heatmap

Usage example::

    python eval_identity_tracing.py \\
        --checkpoint ./checkpoint/multi_wm.t7 \\
        --train_root ./data/trigger_identity_train \\
        --query_root ./data/trigger_identity_query \\
        --num_identities 3 \\
        --out_dir ./results \\
        --runname id_trace

Supports K=20 modulo (shared-target) scenario transparently.
"""
from __future__ import print_function

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from helpers.loaders import getwmloader
from models import ResNet18


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def _get_feature_extractor(checkpoint_path, device):
    """Load a .t7 checkpoint and return the unwrapped, eval-mode model.

    Handles:
      * Full serialised module (common with torch.save(net, path))
      * State-dict dict with key 'net' or a raw state dict
    Both DataParallel-wrapped and plain modules are unwrapped here.
    """
    # weights_only=False is required: WatermarkNN checkpoints serialise the
    # whole module object (torch.save(net.module, ...)), not just tensors.
    raw = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # ------------------------------------------------------------------
    # Resolve `raw` to a model object OR a state-dict.
    # train_multi.py saves {'net': net.module, 'acc':..., 'epoch':...} where
    # raw['net'] is a FULL ResNet MODULE (not a state dict). We must therefore
    # re-check the type of the extracted candidate, not assume it is a dict of
    # tensors. Supported layouts:
    #   1. raw is an nn.Module                       -> use directly
    #   2. raw is a dict with 'net'/'state_dict'     -> candidate = that value
    #   3. raw is a plain state-dict (dict of tensors) -> candidate = raw
    # A candidate may itself be either a Module or a state-dict.
    # ------------------------------------------------------------------
    if isinstance(raw, nn.Module):
        candidate = raw
    elif isinstance(raw, dict):
        if 'net' in raw:
            candidate = raw['net']
        elif 'state_dict' in raw:
            candidate = raw['state_dict']
        else:
            candidate = raw          # raw itself is the state-dict
    else:
        raise TypeError(
            'Unsupported checkpoint type %r at %s; expected an nn.Module or a '
            'dict containing a module / state_dict.' % (type(raw), checkpoint_path))

    if isinstance(candidate, nn.Module):
        # Full serialised module (possibly DataParallel-wrapped)
        net = candidate
    else:
        # state-dict path: instantiate ResNet18 and load weights
        state = candidate
        # locate the classifier weight to infer num_classes, tolerating a
        # 'module.' prefix from DataParallel-saved state dicts
        linear_key = None
        for key in ('module.linear.weight', 'linear.weight'):
            if key in state:
                linear_key = key
                break
        if linear_key is None:
            linear_key = next((k for k in state if k.endswith('linear.weight')), None)
        if linear_key is None:
            raise KeyError(
                'Could not find a "*linear.weight" entry in the state dict of %s; '
                'cannot infer num_classes.' % checkpoint_path)
        n_classes = state[linear_key].shape[0]
        net = ResNet18(num_classes=n_classes)
        cleaned = {k.replace('module.', '', 1): v for k, v in state.items()}
        net.load_state_dict(cleaned)

    # Unwrap DataParallel (whether from a loaded module or after construction)
    if isinstance(net, nn.DataParallel):
        net = net.module

    net = net.to(device)
    net.eval()

    # extract_features is defined on the current ResNet class; a pickled module
    # picks up methods from the live class definition, so this holds even for
    # checkpoints saved before extract_features existed.
    if not hasattr(net, 'extract_features'):
        raise AttributeError(
            'Loaded model of type %r has no extract_features(); expected a '
            'models.resnet.ResNet instance.' % type(net))
    return net


@torch.no_grad()
def _extract_features(net, loader, device):
    """Return (features, labels) numpy arrays for every sample in loader.

    features : float32 ndarray [N, D]  -- raw pre-classifier feature vectors
    labels   : int32   ndarray [N]     -- integer class labels
    """
    all_feats = []
    all_lbls  = []
    for inputs, targets in loader:
        inputs = inputs.to(device)
        feats = net.extract_features(inputs)          # [B, 512]
        all_feats.append(feats.cpu().numpy())
        all_lbls.append(targets.numpy())
    features = np.concatenate(all_feats, axis=0).astype(np.float32)
    labels   = np.concatenate(all_lbls,  axis=0).astype(np.int32)
    return features, labels


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def _l2_normalize(vecs):
    """Row-wise L2 normalise a 2-D float32 array.  In-place safe version."""
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    return vecs / norms


def _compute_prototype(feats_normed):
    """Mean of L2-normalised feature vectors, then L2-normalise the result."""
    proto = feats_normed.mean(axis=0)
    norm  = np.linalg.norm(proto)
    if norm < 1e-12:
        return proto
    return proto / norm


def _cosine_similarity(vecs, protos):
    """Return [N, K] cosine-similarity matrix.

    vecs   : [N, D] L2-normalised query features
    protos : [K, D] L2-normalised prototypes
    """
    return vecs @ protos.T     # both already unit-norm, so dot == cosine sim


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Identity-tracing evaluation via feature-space '
                    'nearest-prototype retrieval.')

    parser.add_argument('--checkpoint', required=True,
                        help='path to the trained .t7 checkpoint')
    parser.add_argument('--train_root', default='./data/trigger_identity_train',
                        help='root dir containing id_0, id_1, ... train triggers '
                             '(default ./data/trigger_identity_train)')
    parser.add_argument('--query_root', default='./data/trigger_identity_query',
                        help='root dir containing id_0, id_1, ... query triggers '
                             '(default ./data/trigger_identity_query)')
    parser.add_argument('--num_identities', '-K', type=int, default=3,
                        help='number of identities K (default 3)')
    parser.add_argument('--wm_lbl', default='labels.txt',
                        help='label file name inside each id_k/ directory '
                             '(default labels.txt)')
    parser.add_argument('--batch_size', type=int, default=100,
                        help='batch size for feature extraction (default 100)')
    parser.add_argument('--out_dir', default='./results',
                        help='directory for output files (default ./results)')
    parser.add_argument('--runname', default='id_trace',
                        help='filename prefix for all output files '
                             '(default id_trace)')
    parser.add_argument('--seed', type=int, default=0,
                        help='numpy/torch seed for reproducibility (default 0)')
    args = parser.parse_args()

    # ---- reproducibility ----
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    K = args.num_identities

    os.makedirs(args.out_dir, exist_ok=True)

    # ---- load model ----
    print('Loading checkpoint: %s' % args.checkpoint)
    net = _get_feature_extractor(args.checkpoint, device)
    print('Model loaded.  device=%s' % device)

    # ---- load trigger sets via getwmloader (same as train_multi.py) ----
    train_loaders = []
    query_loaders = []
    target_classes = []

    for k in range(K):
        train_path = os.path.join(args.train_root, 'id_%d' % k)
        query_path = os.path.join(args.query_root, 'id_%d' % k)

        assert os.path.isdir(train_path), (
            'Missing train trigger dir %s.  Run '
            'helpers/make_identity_query_sets.py first.' % train_path)
        assert os.path.isdir(query_path), (
            'Missing query trigger dir %s.  Run '
            'helpers/make_identity_query_sets.py first.' % query_path)

        tl = getwmloader(train_path, args.batch_size, args.wm_lbl)
        ql = getwmloader(query_path, args.batch_size, args.wm_lbl)
        train_loaders.append(tl)
        query_loaders.append(ql)

        # Read target class from the loader (same logic as train_multi.py L93-L101)
        labels = [int(lbl) for _, lbl in tl.dataset.imgs]
        assert labels, 'identity %d train loader is empty' % k
        target_classes.append(labels[0])

    print('Target classes: %s' % target_classes)
    has_shared_targets = len(target_classes) != len(set(target_classes))
    print('Shared targets across identities: %s' % has_shared_targets)

    # ---- extract features ----
    print('Extracting features ...')
    train_feats_raw = []   # list of [N_train_k, D]
    query_feats_raw = []   # list of [N_query_k, D]
    query_true_ids  = []   # list of [N_query_k] identity indices

    for k in range(K):
        tf, _ = _extract_features(net, train_loaders[k], device)
        qf, _ = _extract_features(net, query_loaders[k], device)
        train_feats_raw.append(tf)
        query_feats_raw.append(qf)
        query_true_ids.append(np.full(len(qf), k, dtype=np.int32))
        print('  id_%d: train feats %s  query feats %s'
              % (k, tf.shape, qf.shape))

    # ---- L2-normalise ----
    train_feats_normed = [_l2_normalize(f.copy()) for f in train_feats_raw]
    query_feats_normed = [_l2_normalize(f.copy()) for f in query_feats_raw]

    # ---- build per-identity prototypes ----
    prototypes = np.stack(
        [_compute_prototype(train_feats_normed[k]) for k in range(K)],
        axis=0)   # [K, D]

    # ---- assign query samples to nearest prototype ----
    all_query_normed = np.concatenate(query_feats_normed, axis=0)   # [N_q, D]
    all_true_ids     = np.concatenate(query_true_ids,     axis=0)   # [N_q]

    sim_matrix = _cosine_similarity(all_query_normed, prototypes)   # [N_q, K]
    all_pred_ids = sim_matrix.argmax(axis=1).astype(np.int32)       # [N_q]

    # ---- metric 1: overall trace accuracy ----
    overall_trace_acc = float((all_pred_ids == all_true_ids).mean())

    # ---- metric 2: K×K confusion matrix ----
    conf_matrix = np.zeros((K, K), dtype=np.int32)
    for true_id, pred_id in zip(all_true_ids, all_pred_ids):
        conf_matrix[true_id, pred_id] += 1

    # ---- metric 3: same-target confusion ----
    # same_target_confusion_rate = fraction of ALL query samples that are both
    #   (a) mis-traced (pred_id != true_id) AND
    #   (b) traced to an identity that shares the SAME target class.
    # Denominator is the full query set, so it satisfies
    #   same_target_confusion_rate <= 1 - overall_trace_acc.
    #
    # same_target_error_share = same_target_confusion_rate / (1 - trace_acc),
    #   i.e. the share of *errors* that are same-target. Reported separately;
    #   it does NOT replace the rate.
    if has_shared_targets:
        tgt = np.asarray(target_classes)
        pred_classes = tgt[all_pred_ids]                       # [N_q]
        true_classes = tgt[all_true_ids]                       # [N_q]
        wrong_mask = all_pred_ids != all_true_ids              # [N_q] bool
        same_target_mask = wrong_mask & (pred_classes == true_classes)

        n_total = int(all_true_ids.shape[0])
        same_target_confusion_rate = (
            float(same_target_mask.sum()) / n_total if n_total else 0.0)

        n_wrong = int(wrong_mask.sum())
        same_target_error_share = (
            float(same_target_mask.sum()) / n_wrong if n_wrong > 0 else None)

        same_target_confusion_rate_str = '%.4f' % same_target_confusion_rate
        same_target_error_share_str = (
            '%.4f' % same_target_error_share
            if same_target_error_share is not None else 'N/A (no errors)')
    else:
        same_target_confusion_rate = None
        same_target_error_share = None
        same_target_confusion_rate_str = 'N/A (no shared targets)'
        same_target_error_share_str = 'N/A (no shared targets)'

    # ---- metric 4: mean_intra_dist ----
    # For each identity: mean L2 distance from query features to prototype.
    intra_dists = []
    for k in range(K):
        proto_k = prototypes[k]                           # [D]
        q_k     = query_feats_normed[k]                   # [N_q_k, D]
        diffs   = q_k - proto_k[np.newaxis, :]            # [N_q_k, D]
        dists   = np.linalg.norm(diffs, axis=1)           # [N_q_k]
        intra_dists.append(float(dists.mean()))
    mean_intra_dist = float(np.mean(intra_dists))

    # ---- metric 5: mean_inter_dist ----
    # Mean L2 distance between all distinct pairs of prototypes.
    inter_dists = []
    for i in range(K):
        for j in range(i + 1, K):
            inter_dists.append(
                float(np.linalg.norm(prototypes[i] - prototypes[j])))
    mean_inter_dist = float(np.mean(inter_dists)) if inter_dists else 0.0

    # ---- metric 6: inter_intra_ratio ----
    inter_intra_ratio = (mean_inter_dist / mean_intra_dist
                         if mean_intra_dist > 1e-12 else float('inf'))

    # ---- metric 7: per_identity breakdown ----
    per_identity = []
    for k in range(K):
        mask_k      = all_true_ids == k
        n_query_k   = int(mask_k.sum())
        trace_acc_k = float((all_pred_ids[mask_k] == k).mean()) \
                      if n_query_k > 0 else 0.0
        per_identity.append({
            'identity_id':   k,
            'target_class':  target_classes[k],
            'n_query':        n_query_k,
            'trace_acc':     round(trace_acc_k, 6),
        })

    # ---- assemble results dict ----
    results = {
        'runname':                  args.runname,
        'checkpoint':               os.path.abspath(args.checkpoint),
        'train_root':               os.path.abspath(args.train_root),
        'query_root':               os.path.abspath(args.query_root),
        'num_identities':           K,
        'target_classes':           target_classes,
        'has_shared_targets':       has_shared_targets,
        'overall_trace_acc':        round(overall_trace_acc, 6),
        'same_target_confusion_rate': (round(same_target_confusion_rate, 6)
                                       if same_target_confusion_rate is not None
                                       else None),
        'same_target_error_share':  (round(same_target_error_share, 6)
                                     if same_target_error_share is not None
                                     else None),
        'mean_intra_dist':          round(mean_intra_dist, 6),
        'mean_inter_dist':          round(mean_inter_dist, 6),
        'inter_intra_ratio':        round(float(inter_intra_ratio), 6)
                                    if not isinstance(inter_intra_ratio, float)
                                       or not (inter_intra_ratio == float('inf'))
                                    else None,
        'confusion_matrix':         conf_matrix.tolist(),
        'per_identity':             per_identity,
        'note': ('This evaluation uses feature-space nearest-prototype '
                 'retrieval, not model classification output.'),
    }
    # fix the inf serialisation
    if inter_intra_ratio == float('inf'):
        results['inter_intra_ratio'] = None
    else:
        results['inter_intra_ratio'] = round(float(inter_intra_ratio), 6)

    # ---- output: JSON ----
    json_path = os.path.join(args.out_dir,
                             'identity_trace_%s.json' % args.runname)
    with open(json_path, 'w') as jf:
        json.dump(results, jf, indent=2)
    print('JSON  -> %s' % json_path)

    # ---- output: CSV ----
    csv_path = os.path.join(args.out_dir,
                            'identity_trace_%s.csv' % args.runname)
    with open(csv_path, 'w', newline='') as cf:
        writer = csv.DictWriter(
            cf, fieldnames=['identity_id', 'target_class', 'n_query', 'trace_acc'])
        writer.writeheader()
        for row in per_identity:
            writer.writerow(row)
    print('CSV   -> %s' % csv_path)

    # ---- output: TXT summary ----
    txt_path = os.path.join(args.out_dir,
                            'identity_trace_%s.txt' % args.runname)
    sep = '-' * 60
    with open(txt_path, 'w') as tf:
        tf.write('Identity Tracing Evaluation\n')
        tf.write('%s\n' % sep)
        tf.write('Run name       : %s\n' % args.runname)
        tf.write('Checkpoint     : %s\n' % os.path.abspath(args.checkpoint))
        tf.write('Train root     : %s\n' % os.path.abspath(args.train_root))
        tf.write('Query root     : %s\n' % os.path.abspath(args.query_root))
        tf.write('Num identities : %d\n' % K)
        tf.write('Target classes : %s\n' % target_classes)
        tf.write('Shared targets : %s\n' % has_shared_targets)
        tf.write('%s\n' % sep)
        tf.write('This evaluation uses feature-space nearest-prototype '
                 'retrieval, not model classification output.\n')
        tf.write('%s\n' % sep)
        tf.write('overall_trace_acc          : %.4f\n' % overall_trace_acc)
        tf.write('same_target_confusion_rate : %s  (<= 1 - trace_acc)\n'
                 % same_target_confusion_rate_str)
        tf.write('same_target_error_share    : %s  (rate / (1 - trace_acc))\n'
                 % same_target_error_share_str)
        tf.write('mean_intra_dist            : %.4f\n' % mean_intra_dist)
        tf.write('mean_inter_dist            : %.4f\n' % mean_inter_dist)
        ratio_str = ('%.4f' % inter_intra_ratio
                     if inter_intra_ratio != float('inf') else 'inf')
        tf.write('inter_intra_ratio          : %s  (>1.0 = well separated)\n'
                 % ratio_str)
        tf.write('%s\n' % sep)
        tf.write('Per-identity breakdown:\n')
        tf.write('  %-8s  %-12s  %-8s  %s\n'
                 % ('id', 'target_class', 'n_query', 'trace_acc'))
        for row in per_identity:
            tf.write('  %-8d  %-12d  %-8d  %.4f\n'
                     % (row['identity_id'], row['target_class'],
                        row['n_query'],     row['trace_acc']))
        tf.write('%s\n' % sep)
        tf.write('Confusion matrix (rows=true identity, cols=predicted):\n')
        header = '       ' + ''.join('  id_%d' % j for j in range(K))
        tf.write(header + '\n')
        for i in range(K):
            row_str = ('  id_%d  ' % i +
                       ''.join('%6d' % conf_matrix[i, j] for j in range(K)))
            tf.write(row_str + '\n')
        tf.write('%s\n' % sep)
    print('TXT   -> %s' % txt_path)

    # ---- output: confusion matrix heatmap PNG ----
    png_path = os.path.join(args.out_dir,
                            'identity_trace_%s.png' % args.runname)
    _plot_confusion_matrix(conf_matrix, K, png_path)
    print('PNG   -> %s' % png_path)

    # ---- console summary ----
    print()
    print(sep)
    print('Identity Tracing Results  [%s]' % args.runname)
    print(sep)
    print('This evaluation uses feature-space nearest-prototype retrieval, '
          'not model classification output.')
    print(sep)
    print('overall_trace_acc          : %.4f' % overall_trace_acc)
    print('same_target_confusion_rate : %s  (<= 1 - trace_acc)'
          % same_target_confusion_rate_str)
    print('same_target_error_share    : %s  (rate / (1 - trace_acc))'
          % same_target_error_share_str)
    print('mean_intra_dist            : %.4f' % mean_intra_dist)
    print('mean_inter_dist            : %.4f' % mean_inter_dist)
    print('inter_intra_ratio          : %s'   % ratio_str)
    print(sep)
    for row in per_identity:
        print('  id_%d  target=%d  n_query=%d  trace_acc=%.4f'
              % (row['identity_id'], row['target_class'],
                 row['n_query'],     row['trace_acc']))
    print(sep)


# ---------------------------------------------------------------------------
# Plotting helper
# ---------------------------------------------------------------------------

def _plot_confusion_matrix(conf_matrix, K, save_path):
    """Save a K×K confusion-matrix heatmap PNG.

    Uses seaborn if available; falls back to plain matplotlib imshow.
    """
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
            ax=ax)
    except ImportError:
        im = ax.imshow(conf_matrix, cmap='Blues', aspect='auto')
        plt.colorbar(im, ax=ax)
        ax.set_xticks(range(K))
        ax.set_xticklabels(['id_%d' % j for j in range(K)], rotation=45, ha='right')
        ax.set_yticks(range(K))
        ax.set_yticklabels(['id_%d' % i for i in range(K)])
        # annotate cells
        for i in range(K):
            for j in range(K):
                ax.text(j, i, str(conf_matrix[i, j]),
                        ha='center', va='center', fontsize=8,
                        color='white' if conf_matrix[i, j] > conf_matrix.max() / 2
                        else 'black')

    ax.set_xlabel('Predicted identity')
    ax.set_ylabel('True identity')
    ax.set_title('Identity tracing confusion matrix\n'
                 '(feature-space nearest-prototype)')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
