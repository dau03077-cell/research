"""Multi-identity watermark BASELINE for WatermarkNN.

Trains a single CIFAR-10 / ResNet18 model that simultaneously carries K
independent backdoor watermarks (one per "identity"), by mixing every
identity's trigger batch into the clean training batch. This is a plain
multi-watermark baseline: NO feature isolation, NO IPSP/ITPA, NO LVLM. The goal
is to observe whether K co-existing watermarks degrade each other.

Design (confirmed):
  * Each identity k is watermarked to ONE dedicated target class c_k = k.
  * The official 100-image trigger set is split into K disjoint subsets, one per
    identity (see helpers/make_multi_triggerset.py).

Original single-watermark files (train.py, trainer.py, predict.py, fine-tune.py)
are NOT modified or imported here; the original method is preserved intact.

Modernized for Python 3.10 + PyTorch 2.x.
"""
from __future__ import print_function

import argparse
import csv
import json
import os

import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim

from helpers.loaders import getdataloader, getwmloader
from helpers.metrics_multi import compute_multi_metrics
from helpers.utils import adjust_learning_rate
from models import ResNet18
from trainer_multi import collect_predictions, test_clean, train_multi

parser = argparse.ArgumentParser(description='Multi-identity watermark baseline (CIFAR-10 / ResNet18).')
parser.add_argument('--lr', default=0.01, type=float, help='learning rate')
parser.add_argument('--train_db_path', default='./data', help='root folder of the training data')
parser.add_argument('--test_db_path', default='./data', help='root folder of the test data')
parser.add_argument('--dataset', default='cifar10', help='dataset to train on [cifar10]')
parser.add_argument('--num_identities', '-K', default=3, type=int, help='number of identities / watermarks')
parser.add_argument('--wm_root', default='./data/trigger_multi', help='root dir holding id_0/, id_1/, ...')
parser.add_argument('--wm_lbl', default='labels.txt', help='per-identity label file name (inside each id_k/)')
parser.add_argument('--batch_size', default=100, type=int, help='clean batch size')
parser.add_argument('--wm_batch_size', default=2, type=int, help='per-identity wm batch size')
parser.add_argument('--max_epochs', default=60, type=int, help='max number of epochs')
parser.add_argument('--lradj', default=20, type=int, help='multiply lr by 0.1 every n epochs')
parser.add_argument('--save_dir', default='./checkpoint/', help='model dir')
parser.add_argument('--save_model', default='multi_wm.t7', help='model name')
parser.add_argument('--log_dir', default='./log', help='log dir')
parser.add_argument('--results_dir', default='./results', help='results (summary) dir')
parser.add_argument('--runname', default='multi_wm', help='experiment name')
args = parser.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# ---- dirs ----
for d in (args.log_dir, args.save_dir, args.results_dir):
    if not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)
logfile = os.path.join(args.log_dir, 'log_' + str(args.runname) + '.txt')
confgfile = os.path.join(args.log_dir, 'conf_' + str(args.runname) + '.txt')

with open(confgfile, 'w') as f:
    for arg in vars(args):
        f.write('{}: {}\n'.format(arg, getattr(args, arg)))

# ---- data ----
trainloader, testloader, n_classes = getdataloader(
    args.dataset, args.train_db_path, args.test_db_path, args.batch_size)

# Each identity k -> its own trigger dir data/trigger_multi/id_k/.
# NOTE: K may exceed n_classes (e.g. K=20 on CIFAR-10). In that case several
# identities share a target class (modulo scheme). We therefore do NOT assume
# target class == k; instead we read each identity's actual target class from
# its labels.txt (loaded into wmloader.dataset.imgs by getwmloader).
K = args.num_identities

wmloaders = []
target_classes = []
for k in range(K):
    wm_path = os.path.join(args.wm_root, 'id_%d' % k)
    assert os.path.isdir(wm_path), (
        'Missing trigger dir %s. Run: python helpers/make_multi_triggerset.py '
        '--num_identities %d first.' % (wm_path, K))
    print('Loading watermark images for identity %d from %s' % (k, wm_path))
    wmloader = getwmloader(wm_path, args.wm_batch_size, args.wm_lbl)
    wmloaders.append(wmloader)

    # Derive this identity's target class from its (already label-overridden)
    # samples and validate that every label is a legal class in [0, n_classes-1].
    labels = [int(lbl) for _, lbl in wmloader.dataset.imgs]
    assert labels, 'identity %d (%s) has no trigger images' % (k, wm_path)
    for lbl in labels:
        if lbl < 0 or lbl >= n_classes:
            raise ValueError(
                'identity %d has illegal label %d in %s; labels must be in '
                '[0, %d]. Regenerate the trigger set with a valid --num_classes.'
                % (k, lbl, os.path.join(wm_path, args.wm_lbl), n_classes - 1))
    target_classes.append(labels[0])

print('Target class per identity: %s' % target_classes)

# ---- model ----
print('==> Building model..')
net = ResNet18(num_classes=n_classes)
net = net.to(device)
if device == 'cuda':
    print('Using CUDA')
    print('Parallel training on {0} GPUs.'.format(torch.cuda.device_count()))
    net = torch.nn.DataParallel(net, device_ids=range(torch.cuda.device_count()))
    cudnn.benchmark = True

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(net.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)


def evaluate_and_record(epoch, clean_acc, history):
    """Run all trigger sets, compute the multi-identity metrics, log + append."""
    preds_per_identity = [collect_predictions(net, wmloaders[k], device) for k in range(K)]
    m = compute_multi_metrics(preds_per_identity, target_classes)
    m['epoch'] = epoch
    m['clean_acc'] = clean_acc

    # console
    _id_trace_str = ('%.3f' % m['identity_tracing_acc']) if m['identity_tracing_acc'] is not None else 'N/A'
    print('[epoch %d] clean_acc=%.3f  WSR_mean=%.3f  WSR_min=%.3f  WSR_std=%.3f  '
          'cross_act=%.3f  id_trace=%s'
          % (epoch, clean_acc, m['wsr_mean'], m['wsr_min'], m['wsr_std'],
             m['cross_activation_rate'], _id_trace_str))
    for k in range(K):
        print('    WSR_ID%d=%.3f' % (k, m['wsr_per_id'][k]))

    # log file
    with open(logfile, 'a') as f:
        f.write('=== metrics epoch %d ===\n' % epoch)
        f.write('clean_acc: %.4f\n' % clean_acc)
        for k in range(K):
            f.write('WSR_ID%d: %.4f\n' % (k, m['wsr_per_id'][k]))
        f.write('WSR_mean: %.4f\nWSR_min: %.4f\nWSR_std: %.4f\n'
                % (m['wsr_mean'], m['wsr_min'], m['wsr_std']))
        f.write('cross_activation_rate: %.4f\n' % m['cross_activation_rate'])
        _it = m['identity_tracing_acc']
        f.write('identity_tracing_acc: %s\n' % (
            '%.4f' % _it if _it is not None else 'N/A (shared targets)'))
        if m.get('target_collision'):
            f.write('target_collision: True | collision_groups: %s\n'
                    % m.get('collision_groups', {}))

    history.append(m)
    return m


def dump_summary(history):
    """Write summary as json + csv into results_dir."""
    json_path = os.path.join(args.results_dir, 'summary_' + str(args.runname) + '.json')
    csv_path = os.path.join(args.results_dir, 'summary_' + str(args.runname) + '.csv')
    txt_path = os.path.join(args.results_dir, 'summary_' + str(args.runname) + '.txt')

    with open(json_path, 'w') as f:
        json.dump({'num_identities': K, 'target_classes': target_classes,
                   'history': history}, f, indent=2)

    # flat columns for csv
    cols = ['epoch', 'clean_acc'] + ['WSR_ID%d' % k for k in range(K)] + \
           ['wsr_mean', 'wsr_min', 'wsr_std', 'cross_activation_rate', 'identity_tracing_acc']
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for m in history:
            row = [m['epoch'], m['clean_acc']] + [m['wsr_per_id'][k] for k in range(K)] + \
                  [m['wsr_mean'], m['wsr_min'], m['wsr_std'],
                   m['cross_activation_rate'],
                   m['identity_tracing_acc'] if m['identity_tracing_acc'] is not None else '']
            w.writerow(row)

    if history:
        last = history[-1]
        with open(txt_path, 'w') as f:
            f.write('Multi-identity watermark baseline summary\n')
            f.write('run: %s\n' % args.runname)
            f.write('num_identities (K): %d\n' % K)
            f.write('target_classes: %s\n' % target_classes)
            f.write('epochs run: %d\n\n' % len(history))
            f.write('FINAL (epoch %d):\n' % last['epoch'])
            f.write('  clean_acc: %.4f\n' % last['clean_acc'])
            for k in range(K):
                f.write('  WSR_ID%d: %.4f\n' % (k, last['wsr_per_id'][k]))
            f.write('  WSR_mean: %.4f\n  WSR_min: %.4f\n  WSR_std: %.4f\n'
                    % (last['wsr_mean'], last['wsr_min'], last['wsr_std']))
            f.write('  cross_activation_rate: %.4f\n' % last['cross_activation_rate'])
            _it = last['identity_tracing_acc']
            f.write('  identity_tracing_acc: %s\n' % (
                '%.4f' % _it if _it is not None else 'N/A (shared targets)'))
            if last.get('target_collision'):
                f.write('  target_collision: True | collision_groups: %s\n'
                        % last.get('collision_groups', {}))
    print('Summary written to %s , %s , %s' % (json_path, csv_path, txt_path))


def dump_report(history):
    """Write a concise, report-ready summary (results/report_<runname>.txt).

    This is purely a presentation layer on top of the metrics already computed
    in `history`; it does not touch the model, training, or metric computation,
    and the detailed json/csv/txt summaries are still written by dump_summary().
    """
    report_path = os.path.join(args.results_dir, 'report_' + str(args.runname) + '.txt')
    if not history:
        return report_path

    last = history[-1]
    trained = [m for m in history if m['epoch'] >= 0]
    epochs_run = len(trained)

    wsr_per_id = ', '.join('ID%d=%.4f' % (k, last['wsr_per_id'][k]) for k in range(K))

    # actual number of trigger images per identity (from the loaded datasets),
    # not the per-batch wm_batch_size
    try:
        triggers_per_id = len(wmloaders[0].dataset)
    except Exception:
        triggers_per_id = 'n/a'

    # short automatic conclusion based on the final metrics.
    # This is presentation only: no metric is (re)computed here, we only phrase
    # the already-computed numbers. A 1-epoch run is treated as a smoke test and
    # deliberately avoids drawing a real conclusion.
    wsr_min = last['wsr_min']
    wsr_mean = last['wsr_mean']
    cross_act = last['cross_activation_rate']
    trace_acc = last['identity_tracing_acc']
    shared = last.get('tracing_ambiguous', False)
    coll_groups = last.get('collision_groups', {})

    if epochs_run <= 1:
        conclusion = ('This smoke test verifies the pipeline and report '
                      'generation; final conclusions require full training.')
    elif shared:
        # Shared-target scenario: tracing from class labels is structurally impossible.
        # Do NOT characterise the outcome as model failure or cross-activation problem.
        if wsr_min >= 0.95:
            embed_stmt = ('All identities are reliably embedded '
                          '(WSR_min=%.4f, WSR_mean=%.4f).' % (wsr_min, wsr_mean))
        elif wsr_min < 0.95:
            embed_stmt = ('Some identities are successfully embedded '
                          '(WSR_mean=%.4f), but the weakest is unreliable '
                          '(WSR_min=%.4f).' % (wsr_mean, wsr_min))
        else:
            embed_stmt = ('Identities embedded with WSR_min=%.4f.' % wsr_min)
        conclusion = (
            '%s '
            'NOTE: label-only identity tracing is structurally ambiguous -- '
            '%d identities share %d target classes, so predicting the correct '
            'class does not uniquely identify the owner. '
            'Cross-activation (%.4f) reflects leakage to DIFFERENT target '
            'classes only (co-class identities excluded).'
            % (embed_stmt, len(target_classes), len(set(target_classes)), cross_act)
        )
    else:
        # Non-shared scenario: standard conclusion rules.
        if wsr_min >= 0.95 and cross_act <= 0.05:
            parts = ['All identities are reliably embedded with negligible '
                     'cross activation.']
        elif wsr_min < 0.95:
            parts = ['Some identities are successfully embedded (WSR_mean=%.4f), '
                     'but the weakest identity remains unreliable '
                     '(WSR_min=%.4f).' % (wsr_mean, wsr_min)]
        else:
            parts = ['All identities meet the WSR threshold (WSR_min=%.4f).'
                     % wsr_min]
        if cross_act > 0.1:
            parts.append('Cross activation is non-negligible / high (%.4f).'
                         % cross_act)
        if trace_acc is not None and trace_acc < 0.8:
            parts.append('Identity tracing is unreliable (%.4f).' % trace_acc)
        conclusion = ' '.join(parts)

    # Format identity-tracing line and optional collision block
    if trace_acc is not None:
        trace_line = 'Identity Tracing Acc  : %.4f' % trace_acc
    else:
        trace_line = ('Identity Tracing Acc  : N/A '
                      '(not identifiable from class labels: shared targets)')
    collision_lines = []
    if shared:
        n_ids = len(target_classes)
        n_cls = len(set(target_classes))
        collision_lines = [
            'Target-label collision: %d identities -> %d classes '
            '(%d identities share each class on average)' % (
                n_ids, n_cls, n_ids // n_cls if n_cls else 0),
            'Collision detail      : %s' % (
                ', '.join('class %d: IDs %s' % (c, ids)
                          for c, ids in sorted(coll_groups.items()))),
        ]

    lines = [
        '==================== Multi-Watermark Experiment Report ====================',
        'Experiment name       : %s' % args.runname,
        'Dataset               : %s' % args.dataset,
        'Model                 : ResNet18',
        'Method                : Multi-identity backdoor watermark (WatermarkNN baseline)',
        'K (identities)        : %d' % K,
        'Triggers per identity : %s' % triggers_per_id,
        'Epochs                : %d' % epochs_run,
        'LR                    : %g' % args.lr,
        '---------------------------------------------------------------------------',
        'Final Clean Acc       : %.2f%%' % last['clean_acc'],
        'WSR per identity      : %s' % wsr_per_id,
        'WSR_mean              : %.4f' % last['wsr_mean'],
        'WSR_min               : %.4f' % last['wsr_min'],
        'WSR_std               : %.4f' % last['wsr_std'],
        'Cross Activation      : %.4f' % last['cross_activation_rate'],
        trace_line,
    ] + collision_lines + [
        '---------------------------------------------------------------------------',
        'Conclusion            : %s' % conclusion,
        '===========================================================================',
    ]
    with open(report_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('Report written to %s' % report_path)
    return report_path


# ---- baseline (epoch -1): metrics before any watermark training ----
history = []
print('WM acc before training:')
clean0 = test_clean(net, criterion, logfile, testloader, device)
evaluate_and_record(-1, clean0, history)

# ---- training ----
for epoch in range(args.max_epochs):
    adjust_learning_rate(args.lr, optimizer, epoch, args.lradj)
    train_multi(epoch, net, criterion, optimizer, logfile, trainloader, device, wmloaders)

    print('Clean test acc:')
    clean_acc = test_clean(net, criterion, logfile, testloader, device)
    evaluate_and_record(epoch, clean_acc, history)

    print('Saving..')
    state = {
        'net': net.module if device == 'cuda' else net,
        'acc': clean_acc,
        'epoch': epoch,
        'num_identities': K,
        'target_classes': target_classes,
    }
    torch.save(state, os.path.join(args.save_dir, args.save_model))
    dump_summary(history)

print('Done. Final summary:')
dump_summary(history)
dump_report(history)
