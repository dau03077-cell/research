"""Sequential lineage watermark training entry point.

Trains a chain of models M_1, M_2, ..., M_{num_stages} starting from a
pre-trained no-watermark checkpoint M_0. Each stage t embeds watermark
identity (t-1) into the model, optionally replaying all prior identities
depending on --method.

Methods
-------
baseline   : replay ALL active identities at each stage (even split).
no_replay  : train ONLY the new identity at each stage (no budget sharing).
proposed   : same replay as baseline, plus a prototype pull/push loss in
             feature space to improve inter-identity separability.

Budget contract
---------------
Total wm samples per epoch == --wm_budget (default 1000), regardless of K.
query_root and decoy_root are NEVER passed to training loaders.
M_0 and prior-stage checkpoints are NEVER overwritten.
"""
from __future__ import print_function

import argparse
import collections
import datetime
import hashlib
import json
import os

import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim

from helpers.loaders import getdataloader, getwmloader
from helpers.utils import adjust_learning_rate
from trainer_lineage import (
    fix_all_seeds,
    preload_trigger_images,
    compute_budget_split,
    make_wm_budget_loader,
    make_mixed_step_schedule,
    train_lineage_epoch,
    train_clean_only_epoch,
    compute_stage_prototypes,
    _N_MIX_STEPS,
)
from trainer_multi import test_clean


def _sha256(path):
    """Return hex SHA-256 of a file, or 'missing' if not found."""
    if not os.path.isfile(path):
        return 'missing'
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def _build_parser():
    p = argparse.ArgumentParser(
        description='Sequential lineage watermark training (WatermarkNN).')

    p.add_argument('--base_checkpoint', required=True,
                   help='Path to M0 (no-watermark) .t7 checkpoint.')

    # Stage / budget
    p.add_argument('--num_stages', type=int, default=3,
                   help='Number of watermark stages (one identity per stage). '
                        'Default: 3.')
    p.add_argument('--stage_epochs', type=int, default=3,
                   help='Training epochs per stage. Default: 3.')
    p.add_argument('--wm_budget', type=int, default=1000,
                   help='Total wm samples per epoch (fixed). Default: 1000.')

    # Method
    p.add_argument('--method', default='baseline',
                   choices=['baseline', 'no_replay', 'proposed'],
                   help='Replay / loss method. Default: baseline.')
    p.add_argument('--lambda_pull', type=float, default=0.1)
    p.add_argument('--lambda_push', type=float, default=0.05)
    p.add_argument('--prototype_margin', type=float, default=0.5)

    # Data paths (query_root / decoy_root are listed for CLI completeness but
    # are NEVER passed to any training loader)
    p.add_argument('--train_root', default='./data/lineage_train',
                   help='Root dir of training trigger sets (id_0/, id_1/, ...).')
    p.add_argument('--query_root', default='./data/lineage_query',
                   help='Query trigger root -- NOT used in training.')
    p.add_argument('--decoy_root', default='./data/lineage_decoy',
                   help='Decoy trigger root -- NOT used in training.')
    p.add_argument('--dataset', default='cifar10')
    p.add_argument('--train_db_path', default='./data')
    p.add_argument('--test_db_path', default='./data')
    p.add_argument('--batch_size', type=int, default=100)
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--lradj', type=int, default=20)
    p.add_argument('--m0_lr', type=float, default=None,
                   help='Documented M0 initial LR; not inferred from the checkpoint.')
    p.add_argument('--m0_epochs', type=int, default=60,
                   help='Documented M0 epoch count for LR audit (default: 60).')
    p.add_argument('--wm_lbl', default='labels.txt')
    p.add_argument('--clean_only_control', action='store_true',
                   help='Run an independent clean-only continuation with the same stage schedule.')
    p.add_argument('--clean_control_dir', default=None,
                   help='Output directory for clean-only control checkpoints.')

    # Output
    p.add_argument('--save_dir', default='./checkpoint/lineage')
    p.add_argument('--log_dir', default='./log')
    p.add_argument('--results_dir', default='./results')
    p.add_argument('--runname', default='lineage')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num_classes', type=int, default=10)

    return p


def _audit_learning_rates(stage_lr, lradj, m0_epochs=60, m0_lr=None):
    """Return auditable LR facts without changing the requested optimizer LR."""
    current = float(stage_lr)
    m0_terminal = None
    if m0_lr is not None and m0_epochs > 0:
        m0_terminal = float(m0_lr) * (0.1 ** ((m0_epochs - 1) // lradj))
    return {
        'm0_initial_lr': None if m0_lr is None else float(m0_lr),
        'm0_epochs': int(m0_epochs),
        'm0_terminal_lr': m0_terminal,
        'lineage_stage_initial_lr': current,
        'suggested_stage_finetune_lr': m0_terminal,
        'note': ('checkpoint has no optimizer metadata; M0 values are documented inputs'
                 if m0_lr is None else 'suggestion is reported only, never applied'),
    }


def _run_clean_only(args, net, trainloader, testloader, criterion, device,
                    lr_audit):
    """Execute the mutually-exclusive M0 clean-only continuation."""
    control_dir = args.clean_control_dir or os.path.join(
        args.save_dir, 'clean_only_%s' % args.runname)
    os.makedirs(control_dir, exist_ok=True)
    logfile = os.path.join(control_dir, 'clean_only_%s.txt' % args.runname)
    ledger_path = os.path.join(control_dir, 'ledger_%s.jsonl' % args.runname)
    with open(logfile, 'w') as f:
        f.write('run_type=clean_only\n')
        f.write('wm_bn_policy=not_applicable_clean_only\n')
        f.write('n_wm=0 wm_loss=N/A wsr=N/A\n')
        f.write('LR audit: %s\n' % json.dumps(lr_audit, sort_keys=True))

    plain_net = net.module if isinstance(net, nn.DataParallel) else net
    for stage in range(1, args.num_stages + 1):
        optimizer = optim.SGD(net.parameters(), lr=args.lr,
                              momentum=0.9, weight_decay=5e-4)
        stage_lr_records = []
        for epoch in range(args.stage_epochs):
            global_epoch = (stage - 1) * args.stage_epochs + epoch
            adjust_learning_rate(args.lr, optimizer, global_epoch, args.lradj)
            actual_lr = optimizer.param_groups[0]['lr']
            stage_lr_records.append({'epoch': global_epoch, 'lr': actual_lr})
            print('Clean-only stage %d epoch %d actual_lr=%.12g' %
                  (stage, global_epoch, actual_lr))
            with open(logfile, 'a') as f:
                f.write('run_type=clean_only stage=%d epoch=%d actual_lr=%.12g '
                        'n_wm=0 wm_loss=N/A wsr=N/A\n' %
                        (stage, global_epoch, actual_lr))
            stats = train_clean_only_epoch(
                global_epoch, net, criterion, optimizer, logfile,
                trainloader, device, actual_lr=actual_lr)

        clean_acc = test_clean(plain_net, criterion, logfile, testloader, device)
        ckpt_path = os.path.join(
            control_dir, 'M_%d_%s_clean_only.t7' % (stage, args.runname))
        torch.save({
            'net': plain_net,
            'run_type': 'clean_only',
            'stage': stage,
            'epoch': stage * args.stage_epochs - 1,
            'clean_acc': clean_acc,
            'wm_bn_policy': 'not_applicable_clean_only',
            'actual_lr': stage_lr_records[-1]['lr'],
            'n_wm': 0,
            'wm_loss': None,
            'wsr': None,
            'lr_audit': lr_audit,
            'stage_lr_records': stage_lr_records,
        }, ckpt_path)
        entry = {
            'run_type': 'clean_only',
            'runname': args.runname,
            'stage': stage,
            'checkpoint': os.path.abspath(ckpt_path),
            'checkpoint_sha256': _sha256(ckpt_path),
            'clean_acc_post_stage': clean_acc,
            'wm_bn_policy': 'not_applicable_clean_only',
            'actual_lr': stage_lr_records[-1]['lr'],
            'stage_lr_records': stage_lr_records,
            'n_wm': 0,
            'wm_loss': None,
            'wsr': None,
        }
        with open(ledger_path, 'a') as f:
            f.write(json.dumps(entry) + '\n')
        print('Clean-only control stage %d clean acc: %.4f | checkpoint: %s' %
              (stage, clean_acc, ckpt_path))
    print('Clean-only continuation complete. Log: %s' % logfile)


# ---------------------------------------------------------------------------
# Checkpoint loading (same logic as eval_identity_tracing._get_feature_extractor)
# ---------------------------------------------------------------------------

def _load_checkpoint(checkpoint_path, device):
    """Load a .t7 checkpoint and return an unwrapped, train-ready nn.Module.

    Handles:
      * Full serialised module (torch.save(net, path))
      * Dict with 'net' key whose value is a Module or a state-dict
      * Raw state-dict (dict of tensors)
    DataParallel wrappers are unwrapped so the caller always sees a plain
    Module.
    """
    from models import ResNet18

    raw = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if isinstance(raw, nn.Module):
        candidate = raw
    elif isinstance(raw, dict):
        if 'net' in raw:
            candidate = raw['net']
        elif 'state_dict' in raw:
            candidate = raw['state_dict']
        else:
            candidate = raw
    else:
        raise TypeError(
            'Unsupported checkpoint type %r at %s; expected nn.Module or dict.'
            % (type(raw), checkpoint_path))

    if isinstance(candidate, nn.Module):
        net = candidate
    else:
        # state-dict path: infer num_classes and build ResNet18
        state = candidate
        linear_key = None
        for key in ('module.linear.weight', 'linear.weight'):
            if key in state:
                linear_key = key
                break
        if linear_key is None:
            linear_key = next(
                (k for k in state if k.endswith('linear.weight')), None)
        if linear_key is None:
            raise KeyError(
                'Could not find "*linear.weight" in state dict of %s.'
                % checkpoint_path)
        n_classes = state[linear_key].shape[0]
        net = ResNet18(num_classes=n_classes)
        cleaned = {k.replace('module.', '', 1): v for k, v in state.items()}
        net.load_state_dict(cleaned)

    if isinstance(net, nn.DataParallel):
        net = net.module

    net = net.to(device)
    return net


# ---------------------------------------------------------------------------
# WM accuracy helper
# ---------------------------------------------------------------------------

def _watermark_loader_metrics(net, loader, device):
    """Compute watermark CE and accuracy from each batch's one logits tensor."""
    was_training = net.training
    total_ce = 0.0
    total_correct = 0
    total = 0
    labels = []
    try:
        net.eval()
        with torch.no_grad():
            for inputs, targets in loader:
                inputs = inputs.to(device)
                targets = targets.to(device).long()
                logits = net(inputs)
                ce = nn.functional.cross_entropy(logits, targets)
                total_ce += ce.item() * targets.size(0)
                total_correct += logits.argmax(dim=1).eq(targets).sum().item()
                total += targets.size(0)
                labels.extend(targets.cpu().tolist())
    finally:
        net.train(was_training)
    return {
        'ce': total_ce / total if total else 0.0,
        'acc': total_correct / total if total else 0.0,
        'n': total,
        'label_hist': dict(sorted(collections.Counter(labels).items())),
    }


def _watermark_label_contract(loader, target_class):
    """Validate labels.txt, loader labels, and target-class mapping together."""
    labels = [int(label) for _, label in loader.dataset.imgs]
    wm_targets = getattr(loader.dataset, 'wm_targets', None)
    if wm_targets is None:
        raise ValueError('Watermark loader does not expose labels.txt wm_targets.')
    wm_targets = [int(label) for label in wm_targets]
    label_hist = dict(sorted(collections.Counter(labels).items()))
    if not labels:
        raise ValueError('Watermark loader has no labels.')
    if labels != wm_targets:
        raise ValueError(
            'Loader labels do not match labels.txt wm_targets: loader=%s wm_targets=%s.'
            % (label_hist, dict(sorted(collections.Counter(wm_targets).items()))))
    if set(labels) != {int(target_class)}:
        raise ValueError(
            'Watermark labels %s do not match target-class mapping %d.'
            % (label_hist, target_class))
    return {
        'target_class': int(target_class),
        'label_hist': label_hist,
        'wm_targets_hist': dict(sorted(collections.Counter(wm_targets).items())),
        'labels_path': getattr(loader.dataset, 'wm_labels_path', None),
        'transform': repr(loader.dataset.transform),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = _build_parser()
    args = parser.parse_args()

    # ---- reproducibility ----
    fix_all_seeds(args.seed)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # ---- directories ----
    for d in (args.save_dir, args.log_dir, args.results_dir):
        os.makedirs(d, exist_ok=True)

    logfile = os.path.join(args.log_dir, 'log_%s.txt' % args.runname)
    confgfile = os.path.join(args.log_dir, 'conf_%s.txt' % args.runname)

    with open(confgfile, 'w') as f:
        for arg in vars(args):
            f.write('%s: %s\n' % (arg, getattr(args, arg)))

    with open(logfile, 'w') as f:
        f.write('=== Lineage training run: %s ===\n' % args.runname)
        f.write('run_type=%s\n' % ('clean_only' if args.clean_only_control else 'watermark'))
        f.write('method=%s  num_stages=%d  stage_epochs=%d  wm_budget=%d\n'
                % (args.method, args.num_stages, args.stage_epochs,
                   args.wm_budget))
        if args.clean_only_control:
            f.write('TRAINING SCHEDULE: clean_only continuation; no watermark '
                    'loader, budget, forward, loss, WSR, or mixed steps.\n')
            f.write('wm_bn_policy=not_applicable_clean_only\n')
        else:
            f.write(
                'TRAINING SCHEDULE: mixed_fixed_budget. '
                'Each epoch processes all N_clean clean batches (full trainloader). '
                'Exactly %d of those batches are mixed steps: clean CE + '
                'watermark CE computed in one forward pass and one optimizer.step(). '
                'Mixed steps are spaced uniformly at int(i*N_clean/%d) for i=0..%d-1. '
                'Each mixed step draws wm_budget//%d consecutive samples from the '
                'pre-shuffled wm_tensors list. '
                'Total wm samples per epoch == wm_budget (fixed). '
                'baseline/no_replay/proposed use identical step schedule; proposed '
                'adds prototype loss only at mixed steps. '
                'BatchNorm running stats remain dominated by clean data.\n'
                % (_N_MIX_STEPS, _N_MIX_STEPS, _N_MIX_STEPS, _N_MIX_STEPS)
            )
            f.write('wm_bn_policy=freeze_bn_stats\n')

        lr_audit = _audit_learning_rates(
            args.lr, args.lradj, args.m0_epochs, args.m0_lr)
        f.write('LR audit: %s\n' % json.dumps(lr_audit, sort_keys=True))

    # ---- clean data loaders ----
    print('==> Loading clean dataset: %s' % args.dataset)
    trainloader, testloader, n_classes = getdataloader(
        args.dataset, args.train_db_path, args.test_db_path, args.batch_size)
    if trainloader is None:
        raise RuntimeError('getdataloader returned None for dataset=%s'
                           % args.dataset)

    # ---- load M0 ----
    print('==> Loading base checkpoint: %s' % args.base_checkpoint)
    net = _load_checkpoint(args.base_checkpoint, device)

    lr_audit = _audit_learning_rates(
        args.lr, args.lradj, args.m0_epochs, args.m0_lr)
    print('LR audit: M0 terminal=%s | lineage current=%s | suggested stage=%s'
          % (lr_audit['m0_terminal_lr'], lr_audit['lineage_stage_initial_lr'],
             lr_audit['suggested_stage_finetune_lr']))
    if args.m0_lr is None:
        print('LR audit note: M0 optimizer state is not present in the checkpoint; '
              'pass --m0_lr to record its documented initial LR. No LR was changed.')

    if device == 'cuda':
        print('Using CUDA (%d GPU(s)).' % torch.cuda.device_count())
        net = nn.DataParallel(net, device_ids=list(range(torch.cuda.device_count())))
        cudnn.benchmark = True

    criterion = nn.CrossEntropyLoss()

    if args.clean_only_control:
        _run_clean_only(args, net, trainloader, testloader, criterion, device,
                        lr_audit)
        return

    # Stage prototypes: populated after each stage when method == 'proposed'.
    # Keys are identity ids (int), values are [D] CPU tensors.
    prototypes: dict = {}

    # ---- sequential stages ----
    for stage in range(1, args.num_stages + 1):
        print('\n' + '=' * 70)
        print('STAGE %d / %d   method=%s' % (stage, args.num_stages, args.method))
        print('=' * 70)

        # Active identities for this stage: [0, 1, ..., stage-1]
        active_ids = list(range(stage))
        new_id = stage - 1  # identity introduced at this stage

        # Identities to actually replay during training
        if args.method == 'no_replay':
            replay_ids = [new_id]
        else:
            # baseline and proposed: replay all active identities
            replay_ids = active_ids

        # ---- build wm loaders for replay ids ----
        wm_loaders: dict = {}
        target_classes: dict = {}  # {id -> target_class_int}, covers ALL active_ids

        for id_ in replay_ids:
            id_path = os.path.join(args.train_root, 'id_%d' % id_)
            assert os.path.isdir(id_path), (
                'Missing training trigger dir %s.  '
                'Run helpers/make_lineage_trigger_sets.py first.' % id_path)
            loader = getwmloader(id_path, args.batch_size, args.wm_lbl)
            wm_loaders[id_] = loader
            labels = [int(lbl) for _, lbl in loader.dataset.imgs]
            assert labels, 'Identity %d trigger set is empty: %s' % (id_, id_path)
            target_classes[id_] = labels[0]

        # For non-replay active identities (e.g. historical ids in no_replay mode),
        # read their target class from labels.txt without building a full wmloader.
        # This ensures ledger, checkpoint and eval always have the full picture.
        for id_ in active_ids:
            if id_ in target_classes:
                continue
            _id_path = os.path.join(args.train_root, 'id_%d' % id_)
            _lbl_file = os.path.join(_id_path, args.wm_lbl)
            if os.path.isfile(_lbl_file):
                import numpy as _np_lbl
                _arr = _np_lbl.loadtxt(_lbl_file)
                target_classes[id_] = int(_arr.flat[0])
            elif os.path.isdir(_id_path):
                print('  WARNING: labels file not found for id_%d; '
                      'target class unknown.' % id_)

        print('Stage %d | active_ids=%s | replay_ids=%s | target_classes=%s'
              % (stage, active_ids, replay_ids, target_classes))

        # This contract ties every training/WSR label to the identity's mapped
        # target class and records the transform used to create preloaded tensors.
        watermark_contracts = {}
        for id_, loader in wm_loaders.items():
            watermark_contracts[id_] = _watermark_label_contract(
                loader, target_classes[id_])
            contract_msg = (
                'WM label contract id_%d: target=%d label_hist=%s transform=%s'
                % (id_, watermark_contracts[id_]['target_class'],
                   watermark_contracts[id_]['label_hist'],
                   watermark_contracts[id_]['transform']))
            print(contract_msg)

        with open(logfile, 'a') as f:
            f.write('\n--- Stage %d ---\n' % stage)
            f.write('active_ids=%s  replay_ids=%s  target_classes=%s\n'
                    % (active_ids, replay_ids, target_classes))
            for id_ in replay_ids:
                contract = watermark_contracts[id_]
                f.write(
                    'WM label contract id_%d: target=%d label_hist=%s '
                    'transform=%s\n'
                    % (id_, contract['target_class'], contract['label_hist'],
                       contract['transform']))

        # ---- preload trigger images ----
        preloaded: dict = {}  # {id -> list of (img_tensor, lbl_tensor)}
        for id_, loader in wm_loaders.items():
            preloaded[id_] = preload_trigger_images(loader)
            print('  id_%d: %d trigger images preloaded.' % (id_, len(preloaded[id_])))

        # ---- proposed: init new_id prototype BEFORE training ----
        # For proposed method, all active identities need a prototype anchor before
        # the first epoch. Previously-trained identities already have their prototype
        # in `prototypes` from the end of their own stage. The NEW identity (new_id)
        # is being embedded for the first time; we compute its initial prototype from
        # the current (pre-training) model so that prototype_loss() does not crash.
        # This also ensures ID1's anchor is ID1's features, never ID0's.
        if args.method == 'proposed':
            plain_net_for_init = net.module if isinstance(net, nn.DataParallel) else net
            # Load train loader for new_id (may not be in wm_loaders for no_replay)
            new_id_path = os.path.join(args.train_root, 'id_%d' % new_id)
            if os.path.isdir(new_id_path):
                new_id_loader = wm_loaders.get(new_id) or getwmloader(
                    new_id_path, args.batch_size, args.wm_lbl)
                new_id_protos = compute_stage_prototypes(
                    plain_net_for_init, {new_id: new_id_loader}, device)
                prototypes.update(new_id_protos)
                print('  [proposed] Initialized prototype for new id_%d (pre-training).'
                      % new_id)
                with open(logfile, 'a') as f:
                    f.write('proposed: initialized prototype for id_%d\n' % new_id)
            else:
                print('  WARNING: train dir for new_id=%d not found; '
                      'prototype not initialized.' % new_id)

        # ---- compute budget split ----
        counts = compute_budget_split(len(replay_ids), args.wm_budget)
        # counts[i] corresponds to replay_ids[i]
        counts_by_id = {id_: counts[i] for i, id_ in enumerate(replay_ids)}

        print('Budget split: %s' % counts_by_id)
        with open(logfile, 'a') as f:
            f.write('budget_split=%s\n' % counts_by_id)

        # ---- fresh optimizer for this stage ----
        optimizer = optim.SGD(net.parameters(), lr=args.lr,
                              momentum=0.9, weight_decay=5e-4)
        stage_lr_records = []

        # ---- epoch loop ----
        for epoch in range(args.stage_epochs):
            global_epoch = (stage - 1) * args.stage_epochs + epoch
            adjust_learning_rate(args.lr, optimizer, global_epoch, args.lradj)
            actual_lr = optimizer.param_groups[0]['lr']
            stage_lr_records.append({'epoch': global_epoch, 'lr': actual_lr})
            print('Stage %d epoch %d actual_lr=%.12g' %
                  (stage, global_epoch, actual_lr))
            with open(logfile, 'a') as f:
                f.write('stage=%d epoch=%d actual_lr=%.12g\n' %
                        (stage, global_epoch, actual_lr))

            # Build epoch-level wm tensor list and corresponding id list
            sample_lists = [preloaded[id_] for id_ in replay_ids]
            counts_list = [counts_by_id[id_] for id_ in replay_ids]

            wm_tensors = make_wm_budget_loader(
                sample_lists, counts_list,
                seed=args.seed + global_epoch,
            )

            # Build feat_extract_ids: one identity id per sample in wm_tensors,
            # in the same order as make_wm_budget_loader assembled them (before
            # final shuffle).  We reconstruct it post-shuffle by tracking ids.
            if args.method == 'proposed':
                # Rebuild the pre-shuffle id list matching make_wm_budget_loader
                # internals: collect in same order, then apply same permutation.
                import numpy as np
                pre_shuffle_ids: list[int] = []
                for id_, count in zip(replay_ids, counts_list):
                    n = len(preloaded[id_])
                    if n == 0 or count == 0:
                        continue
                    for i in range(count):
                        pre_shuffle_ids.append(id_)
                rng = np.random.RandomState(args.seed + global_epoch)
                perm = rng.permutation(len(pre_shuffle_ids)).tolist()
                feat_extract_ids = [pre_shuffle_ids[i] for i in perm]
            else:
                feat_extract_ids = None

            # Unwrap for training functions that expect a plain module
            train_net = net.module if isinstance(net, nn.DataParallel) else net

            stats = train_lineage_epoch(
                epoch=global_epoch,
                net=train_net,
                criterion=criterion,
                optimizer=optimizer,
                logfile=logfile,
                trainloader=trainloader,
                wm_tensors=wm_tensors,
                device=device,
                method=args.method,
                proto_anchors=prototypes if args.method == 'proposed' else None,
                lambda_pull=args.lambda_pull,
                lambda_push=args.lambda_push,
                margin=args.prototype_margin,
                feat_extract_ids=feat_extract_ids,
                freeze_bn=True,
            )

            # Per-epoch per-identity sample counts
            count_log = '  epoch %d | ' % global_epoch
            count_log += '  '.join('id_%d=%d' % (id_, counts_by_id[id_])
                                    for id_ in replay_ids)
            count_log += ('  | wm_loss=%.4f  proto_loss=%.4f  n_wm=%d'
                          % (stats['wm_loss'], stats['proto_loss'],
                             stats['n_wm_samples']))
            wsr_plm = stats.get('wsr_post_last_mix')
            wsr_pe  = stats.get('wsr_post_epoch', 0.0)
            count_log += ('  | wsr_post_last_mix=%s  wsr_post_epoch=%.4f'
                          % ('%.4f' % wsr_plm if wsr_plm is not None else 'N/A',
                             wsr_pe))
            print(count_log)
            with open(logfile, 'a') as f:
                f.write(count_log + '\n')

        # ---- post-stage: compute prototypes if proposed ----
        if args.method == 'proposed':
            print('Computing stage prototypes...')
            plain_net = net.module if isinstance(net, nn.DataParallel) else net
            stage_protos = compute_stage_prototypes(
                plain_net, wm_loaders, device)
            prototypes.update(stage_protos)
            print('Prototypes updated for ids: %s' % list(stage_protos.keys()))
            with open(logfile, 'a') as f:
                f.write('prototypes updated for ids: %s\n'
                        % list(stage_protos.keys()))

        # ---- evaluate: clean acc ----
        plain_net = net.module if isinstance(net, nn.DataParallel) else net
        print('Clean test acc (stage %d):' % stage)
        clean_acc = test_clean(plain_net, criterion, logfile, testloader, device)

        # ---- evaluate: wm acc per active identity ----
        # Query triggers are held out from training and must be used here.
        print('Stage %d watermark accuracy:' % stage)
        with open(logfile, 'a') as f:
            f.write('=== Stage %d evaluation ===\n' % stage)
            f.write('clean_acc: %.4f\n' % clean_acc)

        for id_ in active_ids:
            id_path = os.path.join(args.query_root, 'id_%d' % id_)
            if not os.path.isdir(id_path):
                print('  id_%d: query trigger dir not found, skipping eval.' % id_)
                continue
            eval_loader = getwmloader(id_path, args.batch_size, args.wm_lbl)
            tgt = target_classes.get(id_)
            if tgt is None:
                labels = [int(lbl) for _, lbl in eval_loader.dataset.imgs]
                tgt = labels[0] if labels else 0
            eval_contract = _watermark_label_contract(eval_loader, tgt)
            if id_ in watermark_contracts:
                if eval_contract['transform'] != watermark_contracts[id_]['transform']:
                    raise ValueError('Stage watermark transform differs from training '
                                     'transform for id_%d.' % id_)
            wm_metrics = _watermark_loader_metrics(plain_net, eval_loader, device)
            if wm_metrics['label_hist'] != eval_contract['label_hist']:
                raise ValueError('Stage watermark labels changed while evaluating id_%d.'
                                 % id_)
            msg = ('  id_%d: target=%d  wm_ce=%.4f  wm_acc=%.4f  n_samples=%d '
                   'label_hist=%s'
                   % (id_, tgt, wm_metrics['ce'], wm_metrics['acc'],
                      wm_metrics['n'], wm_metrics['label_hist']))
            print(msg)
            with open(logfile, 'a') as f:
                f.write(msg + '\n')

        # ---- save checkpoint ----
        ckpt_name = 'M_%d_%s.t7' % (stage, args.runname)
        ckpt_path = os.path.join(args.save_dir, ckpt_name)

        # Safety: never overwrite M0 or a prior stage
        assert not os.path.samefile(ckpt_path, args.base_checkpoint) \
            if os.path.exists(ckpt_path) else True, \
            'Refusing to overwrite M0 checkpoint.'

        save_dict = {
            'net': plain_net,
            'run_type': 'watermark',
            'stage': stage,
            'active_ids': active_ids,
            'target_classes': target_classes,
            'method': args.method,
            'epoch': (stage * args.stage_epochs) - 1,
            'clean_acc': clean_acc,
            'wm_bn_policy': 'freeze_bn_stats',
            'actual_lr': stage_lr_records[-1]['lr'],
            'n_wm': stats.get('n_wm_samples'),
        }
        if args.method == 'proposed' and prototypes:
            save_dict['prototypes'] = prototypes

        torch.save(save_dict, ckpt_path)
        print('Checkpoint saved: %s' % ckpt_path)
        with open(logfile, 'a') as f:
            f.write('checkpoint: %s\n' % ckpt_path)

        # ---- lineage ledger entry ----
        ledger_entry = {
            'run_type': 'watermark',
            'runname': args.runname,
            'method': args.method,
            'wm_bn_policy': 'freeze_bn_stats',
            'actual_lr': stage_lr_records[-1]['lr'],
            'n_wm': stats.get('n_wm_samples'),
            'seed': args.seed,
            'stage': stage,
            'active_ids': active_ids,
            'replay_ids': replay_ids,
            'all_active_target_classes': {str(k): target_classes.get(k) for k in active_ids},
            'target_classes': {str(k): v for k, v in target_classes.items()},
            'expected_latest_stage': stage,
            'prototype_ids': sorted(prototypes.keys()) if prototypes else [],
            'parent_checkpoint': os.path.abspath(
                args.base_checkpoint if stage == 1
                else os.path.join(args.save_dir,
                                  'M_%d_%s.t7' % (stage - 1, args.runname))),
            'parent_sha256': _sha256(
                args.base_checkpoint if stage == 1
                else os.path.join(args.save_dir,
                                  'M_%d_%s.t7' % (stage - 1, args.runname))),
            'checkpoint': os.path.abspath(ckpt_path),
            'checkpoint_sha256': _sha256(ckpt_path),
            'timestamp_utc': datetime.datetime.utcnow().isoformat() + 'Z',
            'stage_epochs': args.stage_epochs,
            'wm_budget_per_epoch': args.wm_budget,
            'training_schedule': 'mixed_fixed_budget',
            'n_mix_steps_per_epoch': _N_MIX_STEPS,
            'wm_per_mix_step': args.wm_budget // _N_MIX_STEPS,
            'clean_acc_post_stage': clean_acc,
            'budget_split': {str(k): v for k, v in counts_by_id.items()},
            'last_epoch_stats': {
                'n_clean_batches': stats.get('n_clean_batches'),
                'n_mixed_steps': stats.get('n_mixed_steps'),
                'mixed_step_indices': stats.get('mixed_step_indices'),
                'n_wm_samples': stats.get('n_wm_samples'),
                'wm_budget_per_epoch': args.wm_budget,
                'identity_budget_split': {str(k): v for k, v in counts_by_id.items()},
                'last_mix_raw_ce': stats.get('last_mix_raw_ce'),
                'last_mix_batch_acc': stats.get('last_mix_batch_acc'),
                'wm_paired_diag_post_last_mix': stats.get(
                    'wm_paired_diag_post_last_mix'),
                'wm_paired_diag_post_epoch': stats.get('wm_paired_diag_post_epoch'),
                'wm_bn_policy': stats.get('wm_bn_policy', 'freeze_bn_stats'),
                'run_type': 'watermark',
                'actual_lr': stage_lr_records[-1]['lr'],
                'n_wm': stats.get('n_wm_samples'),
            },
            'wm_bn_policy': 'freeze_bn_stats',
            'lr_audit': lr_audit,
            'stage_lr_records': stage_lr_records,
            'watermark_label_contracts': {
                str(k): v for k, v in watermark_contracts.items()},
            'note_query_decoy': (
                'query_root and decoy_root are NEVER passed to training loaders. '
                'Only train_root is used for watermark training samples.'
            ),
        }
        ledger_path = os.path.join(args.results_dir,
                                   'ledger_%s.jsonl' % args.runname)
        with open(ledger_path, 'a') as lf:
            lf.write(json.dumps(ledger_entry) + '\n')
        print('Ledger updated: %s' % ledger_path)

    print('\nLineage training complete.')
    print('Log: %s' % logfile)


if __name__ == '__main__':
    main()
