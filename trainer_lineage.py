"""Stage training with a mixed_fixed_budget schedule.

Design constraints
------------------
- Total wm samples per epoch == wm_budget (default 1000), FIXED regardless of K.
- baseline / proposed : budget split evenly among active_k identities;
  remainder goes to identities 0 .. remainder-1 (max diff between any two = 1).
- no_replay : all wm_budget samples from the single NEW identity only.
- Query triggers and decoy triggers must never appear in training (callers are
  responsible for keeping train / query / decoy trigger sets disjoint).

Mixed-budget schedule (replaces the old sequential schedule)
------------------------------------------------------------
Every epoch has N_clean clean batches (all of trainloader, typically 500).
_N_MIX_STEPS (10) of those batches are "mixed steps": they compute clean CE
AND watermark CE in the same forward pass and the same optimizer.step().
The remaining N_clean - _N_MIX_STEPS steps are clean-only.

Mixed steps are spaced uniformly: step i fires at int(i * N_clean / _N_MIX_STEPS).
Each mixed step draws wm_budget // _N_MIX_STEPS = 100 consecutive samples from
the pre-shuffled wm_tensors list.  Total watermark samples per epoch is exactly
_N_MIX_STEPS * (wm_budget // _N_MIX_STEPS) == wm_budget.

Clean forwards update BatchNorm running stats; watermark forwards use the
current running stats without updating them (``freeze_bn_stats`` by default).
"""

import random
from contextlib import contextmanager, nullcontext

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from helpers.utils import progress_bar


# ---------------------------------------------------------------------------
# Seed helper
# ---------------------------------------------------------------------------

def fix_all_seeds(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Budget helpers
# ---------------------------------------------------------------------------

def compute_budget_split(active_k: int, total_budget: int) -> list[int]:
    """Split *total_budget* samples evenly across *active_k* identities.

    The remainder (total_budget % active_k) is distributed one extra sample
    to the first *remainder* identities, so max - min <= 1.

    Example
    -------
    >>> compute_budget_split(3, 1000)
    [334, 333, 333]
    """
    if active_k <= 0:
        raise ValueError(f"active_k must be >= 1, got {active_k}")
    base = total_budget // active_k
    remainder = total_budget % active_k
    return [base + 1] * remainder + [base] * (active_k - remainder)


def make_wm_budget_loader(
    wm_sample_lists: list[list[tuple]],
    counts_per_id: list[int],
    seed: int,
) -> list[tuple]:
    """Build a shuffled flat list of (img_tensor, label_tensor) for one epoch.

    Parameters
    ----------
    wm_sample_lists:
        Outer list has one entry per identity.  Each inner list is a sequence
        of (img_tensor, label_tensor) pre-loaded CPU tensors.
    counts_per_id:
        How many samples to draw from each identity this epoch.  If
        counts_per_id[i] > len(wm_sample_lists[i]) the identity's samples are
        cycled (sampled with replacement via modulo index) so the budget is
        always met.
    seed:
        Integer seed for np.random.RandomState used for the final shuffle.

    Returns
    -------
    List of (img_tensor, label_tensor) tuples of length sum(counts_per_id),
    shuffled with np.random.RandomState(seed).
    """
    collected: list[tuple] = []
    for identity_idx, (samples, count) in enumerate(
        zip(wm_sample_lists, counts_per_id)
    ):
        n = len(samples)
        if n == 0 or count == 0:
            continue
        for i in range(count):
            collected.append(samples[i % n])

    # Shuffle with a seeded RNG so the order is deterministic but varied
    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(collected)).tolist()
    return [collected[i] for i in indices]


# ---------------------------------------------------------------------------
# Trigger pre-loading
# ---------------------------------------------------------------------------

def preload_trigger_images(
    wmloader,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Iterate *wmloader* and collect every (img, label) pair as a CPU tensor.

    DataLoader batches are unbatched into individual sample tuples so that the
    returned list can be used directly by make_wm_budget_loader.

    Returns
    -------
    List of (img_tensor [C,H,W], label_tensor []) CPU tensors.
    """
    samples: list[tuple[torch.Tensor, torch.Tensor]] = []
    for inputs, labels in wmloader:
        # inputs: [B, C, H, W], labels: [B]
        inputs_cpu = inputs.cpu()
        labels_cpu = labels.cpu()
        for i in range(inputs_cpu.shape[0]):
            samples.append((inputs_cpu[i], labels_cpu[i]))
    return samples


# ---------------------------------------------------------------------------
# Prototype loss
# ---------------------------------------------------------------------------

def prototype_loss(
    features: torch.Tensor,
    proto_anchors: dict,
    target_ids: torch.Tensor,
    lambda_pull: float,
    lambda_push: float,
    margin: float,
) -> torch.Tensor:
    """Compute pull + push prototype loss.

    Parameters
    ----------
    features:
        [B, D] float32, L2-normalised feature vectors.
    proto_anchors:
        Mapping {identity_id -> [D] L2-normalised prototype tensor}.
        Anchors are expected to live on CPU; they are moved to *features.device*
        inside this function.
    target_ids:
        [B] int64 tensor identifying which identity each feature belongs to.
    lambda_pull, lambda_push:
        Scalar loss weights.
    margin:
        Push-loss hinge margin.

    Returns
    -------
    Scalar loss tensor on the same device as *features*.

    Notes
    -----
    Pull loss  : mean L2 distance from each feature to its own anchor.
    Push loss  : for each (feature, other-anchor) pair,
                 mean max(0, margin - dist_to_other_proto).
    """
    device = features.device
    B = features.shape[0]

    identity_ids = list(proto_anchors.keys())
    num_ids = len(identity_ids)

    if num_ids == 0 or B == 0:
        return torch.tensor(0.0, device=device, requires_grad=True)

    # Build anchor matrix on the correct device  [num_ids, D]
    anchors = torch.stack([proto_anchors[k].to(device) for k in identity_ids])

    id_to_idx: dict = {k: i for i, k in enumerate(identity_ids)}

    # Map each sample's identity to a row index in `anchors`.
    # Raise immediately if an unknown identity id appears -- silent fallback
    # to index 0 would silently pull features toward the wrong prototype.
    own_idx_list = []
    for tid in target_ids:
        tid_int = int(tid.item())
        if tid_int not in id_to_idx:
            raise ValueError(
                'prototype_loss: identity id %d not found in proto_anchors '
                '(available: %s). Each active identity must have an anchor '
                'before training begins.' % (tid_int, list(id_to_idx.keys()))
            )
        own_idx_list.append(id_to_idx[tid_int])
    own_idx = torch.tensor(own_idx_list, dtype=torch.long, device=device)  # [B]

    # Pairwise L2 distances [B, num_ids]
    diff = features.unsqueeze(1) - anchors.unsqueeze(0)  # [B, num_ids, D]
    dists = torch.norm(diff, p=2, dim=2)                  # [B, num_ids]

    # --- Pull loss: distance to OWN anchor ---
    pull_dists = dists[torch.arange(B, device=device), own_idx]  # [B]
    pull_loss = pull_dists.mean()

    # --- Push loss: hinge on distances to every OTHER anchor ---
    if num_ids > 1:
        # Build boolean mask: True for other-identity columns  [B, num_ids]
        own_mask = torch.zeros(B, num_ids, dtype=torch.bool, device=device)
        own_mask[torch.arange(B, device=device), own_idx] = True
        other_mask = ~own_mask  # [B, num_ids]

        # Gather other distances  [B, num_ids-1]
        other_dists = dists[other_mask].view(B, num_ids - 1)
        push_vals = torch.clamp(margin - other_dists, min=0.0)
        push_loss = push_vals.mean()
    else:
        push_loss = torch.tensor(0.0, device=device)

    return lambda_pull * pull_loss + lambda_push * push_loss


# ---------------------------------------------------------------------------
# Epoch training
# ---------------------------------------------------------------------------

_N_MIX_STEPS = 10  # watermark injection points per epoch


@contextmanager
def freeze_bn_stats(net: nn.Module):
    """Use BN running statistics for one forward while preserving all states."""
    batch_norms = [m for m in net.modules()
                   if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    prior = [m.training for m in batch_norms]
    try:
        for module in batch_norms:
            module.eval()
        yield
    finally:
        for module, was_training in zip(batch_norms, prior):
            module.train(was_training)


def watermark_forward(net: nn.Module, inputs: torch.Tensor,
                      freeze_bn: bool = True) -> torch.Tensor:
    """Forward watermark inputs under the configured BN policy (with autograd)."""
    with freeze_bn_stats(net) if freeze_bn else nullcontext():
        return net(inputs)


def train_clean_only_epoch(epoch: int, net: nn.Module, criterion, optimizer,
                           logfile: str, trainloader, device,
                           actual_lr: float | None = None) -> dict:
    """Run one clean-only epoch without accepting or touching WM data."""
    net.train()
    train_loss = 0.0
    correct = 0
    total = 0
    for batch_idx, (inputs, targets) in enumerate(trainloader):
        inputs = inputs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        correct += outputs.argmax(dim=1).eq(targets).sum().item()
        total += targets.size(0)
        progress_bar(batch_idx, len(trainloader),
                     'Loss: %.3f | Acc: %.3f%% (%d/%d)' %
                     (train_loss / (batch_idx + 1),
                      100.0 * correct / max(total, 1), correct, total))
    result = {
        'train_loss': train_loss / max(len(trainloader), 1),
        'clean_acc': correct / max(total, 1),
        'n_clean_batches': len(trainloader),
        'n_wm_samples': 0,
        'wm_loss': None,
        'wsr_post_last_mix': None,
        'wsr_post_epoch': None,
        'wm_bn_policy': 'not_applicable_clean_only',
        'run_type': 'clean_only',
        'actual_lr': actual_lr,
    }
    with open(logfile, 'a') as f:
        f.write('run_type=clean_only epoch=%d actual_lr=%.12g n_wm=0 '
                'wm_loss=N/A wsr=N/A wm_bn_policy=not_applicable_clean_only\n' %
                (epoch, actual_lr if actual_lr is not None else float('nan')))
    return result


def make_mixed_step_schedule(n_clean: int, n_mix: int, wm_budget: int) -> tuple:
    """Compute mixed-step positions so the LAST step is always the final batch.

    Positions are the last batch of each equally-sized block of n_clean/n_mix
    batches:  pos_i = (i+1)*n_clean//n_mix - 1  for i=0..n_mix-1.

    With n_clean=500, n_mix=10 this gives [49,99,149,199,249,299,349,399,449,499].
    The final mixed step is always batch n_clean-1, so there is NO clean-only
    tail after the last watermark update.

    Returns
    -------
    (mixed_step_set, wm_per_step)
    mixed_step_set : set of int  -- exactly min(n_mix, n_clean) unique positions
    wm_per_step   : int          -- wm_budget // n_mix samples per mixed step
    """
    actual_mix = min(n_mix, n_clean)
    step_set = {(i + 1) * n_clean // actual_mix - 1 for i in range(actual_mix)}
    wm_per_step = wm_budget // n_mix
    return step_set, wm_per_step


def _watermark_metrics_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Return mean CE and correct count from one watermark forward pass."""
    ce = F.cross_entropy(logits, targets)
    correct = logits.argmax(dim=1).eq(targets).sum().item()
    return ce, correct


def _snapshot_module_state(net: nn.Module) -> dict[str, torch.Tensor]:
    """Clone module state so a train-mode diagnostic cannot mutate BN buffers."""
    return {name: value.detach().clone() for name, value in net.state_dict().items()}


def _restore_module_state(net: nn.Module, snapshot: dict[str, torch.Tensor]) -> None:
    net.load_state_dict(snapshot, strict=True)


@torch.no_grad()
def _compute_wsr_on_tensors(
    net: nn.Module,
    wm_tensors: list[tuple[torch.Tensor, torch.Tensor]],
    device,
    batch_size: int = 128,
) -> float:
    """Evaluate watermark success rate on pre-loaded (img, label) tuples.

    Switches to eval mode, runs inference, restores the original mode.
    Returns fraction of samples whose argmax prediction matches the label.
    """
    was_training = net.training
    state_snapshot = _snapshot_module_state(net)
    correct = 0
    total = 0
    try:
        net.eval()
        for start in range(0, len(wm_tensors), batch_size):
            batch = wm_tensors[start:start + batch_size]
            imgs = torch.stack([s[0] for s in batch]).to(device)
            lbls = torch.stack([s[1] for s in batch]).to(device).long()
            if lbls.dim() == 0:
                lbls = lbls.unsqueeze(0)
            logits = net(imgs)
            _, batch_correct = _watermark_metrics_from_logits(logits, lbls)
            correct += batch_correct
            total += lbls.size(0)
    finally:
        _restore_module_state(net, state_snapshot)
        net.train(was_training)
    return correct / total if total > 0 else 0.0


@torch.no_grad()
def _wm_paired_diag(
    net: nn.Module,
    wm_tensors: list[tuple[torch.Tensor, torch.Tensor]],
    device,
    logfile: str,
    tag: str,
    batch_size: int = 256,
    wm_bn_policy: str = 'freeze_bn_stats',
) -> dict:
    """Print and log paired train-mode / eval-mode WM diagnostics.

    For each mode prints to stdout AND appends to logfile:
        [WM paired diag]
        wm_bn_policy=<freeze_bn_stats|train_stats>
        mode=train_bn_batch_stats/train_freeze_bn_stats/eval
        ce=<cross-entropy>
        acc=<accuracy>
        n=<count>
        target_hist=<{class: count}>
        pred_hist=<{class: count}>
        first10_targets=<list>
        first10_preds=<list>

    Both modes use the SAME imgs/lbls tensors built once; the only difference
    is the net.train() / net.eval() call before forward().
    The original training mode is restored on exit.
    """
    import collections

    if not wm_tensors:
        return {'tag': tag, 'modes': {}}

    was_training = net.training
    state_snapshot = _snapshot_module_state(net)
    # Build full-batch tensors once (reused for both modes)
    all_imgs = torch.stack([s[0] for s in wm_tensors]).to(device)  # [N, C, H, W]
    all_lbls = torch.stack([s[1] for s in wm_tensors]).to(device).long()  # [N]
    if all_lbls.dim() == 0:
        all_lbls = all_lbls.unsqueeze(0)
    n = all_lbls.size(0)

    target_hist = dict(sorted(
        collections.Counter(all_lbls.cpu().tolist()).items()))
    first10_tgt = all_lbls[:10].cpu().tolist()

    lines_all = ['wm_bn_policy=%s' % wm_bn_policy]
    result = {'tag': tag, 'wm_bn_policy': wm_bn_policy, 'modes': {}}
    try:
        modes = [
            ('train_bn_batch_stats', True, False),
            ('train_freeze_bn_stats', True, True),
            ('eval', False, False),
        ]
        for mode_name, train_flag, freeze_bn in modes:
            # Both forwards start from exactly the same parameters and buffers.
            _restore_module_state(net, state_snapshot)
            net.train(train_flag)

            # CE and accuracy are both derived from each batch's one logits tensor.
            total_ce = 0.0
            total_correct = 0
            all_preds = []
            for start in range(0, n, batch_size):
                imgs_b = all_imgs[start:start + batch_size]
                lbls_b = all_lbls[start:start + batch_size]
                if freeze_bn:
                    logits = watermark_forward(net, imgs_b, freeze_bn=True)
                else:
                    logits = net(imgs_b)
                ce_b, correct_b = _watermark_metrics_from_logits(logits, lbls_b)
                total_ce += ce_b.item() * lbls_b.size(0)
                total_correct += correct_b
                all_preds.extend(logits.argmax(dim=1).cpu().tolist())

            ce_avg = total_ce / n if n > 0 else float('nan')
            acc = total_correct / n if n > 0 else 0.0
            pred_hist = dict(sorted(collections.Counter(all_preds).items()))
            first10_pred = all_preds[:10]
            mode_result = {
                'ce': ce_avg, 'acc': acc, 'n': n, 'target_hist': target_hist,
                'pred_hist': pred_hist, 'first10_targets': first10_tgt,
                'first10_preds': first10_pred,
            }
            result['modes'][mode_name] = mode_result
            lines_all.extend([
                '[WM paired diag]',
                'mode=%s' % mode_name,
                'ce=%.4f' % ce_avg,
                'acc=%.4f' % acc,
                'n=%d' % n,
                'target_hist=%s' % target_hist,
                'pred_hist=%s' % pred_hist,
                'first10_targets=%s' % first10_tgt,
                'first10_preds=%s' % first10_pred,
            ])
    finally:
        _restore_module_state(net, state_snapshot)
        net.train(was_training)

    with open(logfile, 'a') as f:
        for line in lines_all:
            f.write(line + '\n')
    for line in lines_all:
        print(line)
    return result


def train_lineage_epoch(
    epoch: int,
    net: nn.Module,
    criterion,
    optimizer,
    logfile: str,
    trainloader,
    wm_tensors: list[tuple[torch.Tensor, torch.Tensor]],
    device,
    method: str,
    proto_anchors: dict | None = None,
    lambda_pull: float = 0.1,
    lambda_push: float = 0.05,
    margin: float = 0.5,
    feat_extract_ids: list[int] | None = None,
    freeze_bn: bool = True,
) -> dict:
    """Train one epoch with the mixed_fixed_budget schedule.

    Parameters
    ----------
    wm_tensors:
        Pre-shuffled list of (img_tensor [C,H,W], label_tensor []) CPU tuples
        for this epoch.  Length == wm_budget (default 1000).
    method:
        'baseline' | 'no_replay' | 'proposed'
    feat_extract_ids:
        List of identity ids (one per sample in wm_tensors) in the same order
        as wm_tensors.  Required when method == 'proposed'.
    proto_anchors:
        Required when method == 'proposed'.  dict {id -> [D] CPU tensor}.

    Returns
    -------
    dict with keys: train_loss, wm_loss, proto_loss, n_wm_samples,
                    n_clean_batches, n_mixed_steps, mixed_step_indices

    Schedule
    --------
    N_clean = len(trainloader)
    Mixed steps = _N_MIX_STEPS (10) positions uniformly distributed in
    [0, N_clean).  At each mixed step the optimizer processes clean CE +
    watermark CE in a single forward/backward/step.  The remaining
    N_clean - 10 steps process clean CE only.

    Total wm samples = _N_MIX_STEPS * (wm_budget // _N_MIX_STEPS) = wm_budget.
    Clean forwards update BatchNorm running stats; watermark forwards do not.
    """
    print('\nEpoch: %d' % epoch)
    net.train()

    n_clean = len(trainloader)
    n_wm_total = len(wm_tensors)
    mixed_step_set, wm_per_step = make_mixed_step_schedule(
        n_clean, _N_MIX_STEPS, n_wm_total)

    train_loss = 0.0
    wm_loss_total = 0.0
    proto_loss_total = 0.0
    correct = 0
    total = 0
    n_clean_steps = 0
    n_wm_steps_done = 0  # how many mixed steps have fired so far
    _wsr_post_last_mix: float | None = None
    _paired_diag_post_last_mix: dict | None = None
    _paired_diag_post_epoch: dict | None = None
    _last_mix_raw_ce: float = float('nan')
    _last_mix_batch_acc: float = float('nan')
    actual_mixed_step_indices: list[int] = []

    for batch_idx, (inputs, targets) in enumerate(trainloader):
        inputs = inputs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()

        # ---- clean CE (always) ----
        outputs_clean = net(inputs)
        loss_clean = criterion(outputs_clean, targets)
        total_loss = loss_clean

        # ---- watermark CE (mixed steps only) ----
        if (wm_per_step > 0 and batch_idx in mixed_step_set
                and n_wm_steps_done < _N_MIX_STEPS):
            wm_start = n_wm_steps_done * wm_per_step
            wm_end = wm_start + wm_per_step
            batch_samples = wm_tensors[wm_start:wm_end]

            imgs_wm = torch.stack([s[0] for s in batch_samples]).to(device)
            lbls_wm = torch.stack([s[1] for s in batch_samples]).to(device)
            if lbls_wm.dim() == 0:
                lbls_wm = lbls_wm.unsqueeze(0)
            lbls_wm = lbls_wm.long()

            if method == 'proposed' and proto_anchors \
                    and hasattr(net, 'extract_features'):
                with freeze_bn_stats(net) if freeze_bn else nullcontext():
                    feats = net.extract_features(imgs_wm)      # [B, D]
                    outputs_wm = net.linear(feats)
                feats_norm = F.normalize(feats, p=2, dim=1)
            else:
                outputs_wm = watermark_forward(net, imgs_wm, freeze_bn)
                feats_norm = None

            loss_wm = criterion(outputs_wm, lbls_wm)
            total_loss = loss_clean + loss_wm
            wm_loss_total += loss_wm.item()

            # Raw batch CE + accuracy for the last mixed step (no extra forward)
            with torch.no_grad():
                _, _batch_correct = _watermark_metrics_from_logits(
                    outputs_wm, lbls_wm)
                _batch_acc = _batch_correct / lbls_wm.size(0)
            _last_mix_raw_ce = loss_wm.item()
            _last_mix_batch_acc = _batch_acc

            if method == 'proposed' and proto_anchors and feats_norm is not None:
                wm_actual = imgs_wm.shape[0]
                offset = n_wm_steps_done * wm_per_step
                batch_ids = (feat_extract_ids[offset: offset + wm_actual]
                             if feat_extract_ids is not None
                             else [0] * wm_actual)
                id_tensor = torch.tensor(batch_ids, dtype=torch.long,
                                         device=device)
                p_loss = prototype_loss(
                    feats_norm, proto_anchors, id_tensor,
                    lambda_pull, lambda_push, margin,
                )
                total_loss = total_loss + p_loss
                proto_loss_total += p_loss.item()

            n_wm_steps_done += 1
            actual_mixed_step_indices.append(batch_idx)

        total_loss.backward()
        optimizer.step()

        # Paired diag: right after the last mixed optimizer.step()
        if (n_wm_steps_done == len(mixed_step_set)
                and _wsr_post_last_mix is None):
            _wsr_post_last_mix = _compute_wsr_on_tensors(net, wm_tensors, device)
            net.train()
            _paired_diag_post_last_mix = _wm_paired_diag(
                net, wm_tensors, device, logfile,
                tag='post_last_mix_ep%d' % epoch,
                wm_bn_policy=('freeze_bn_stats' if freeze_bn else 'train_stats'))

        train_loss += loss_clean.item()
        _, predicted = torch.max(outputs_clean.data, 1)
        total += targets.size(0)
        correct += predicted.eq(targets.data).cpu().sum()
        n_clean_steps += 1

        progress_bar(
            batch_idx, n_clean,
            'Loss: %.3f | Acc: %.3f%% (%d/%d)'
            % (train_loss / (batch_idx + 1), 100. * correct / total,
               correct, total),
        )

    wm_loss_avg = (wm_loss_total / n_wm_steps_done
                   if n_wm_steps_done > 0 else 0.0)
    proto_loss_avg = (proto_loss_total / n_wm_steps_done
                      if n_wm_steps_done > 0 else 0.0)
    n_wm_samples_used = n_wm_steps_done * wm_per_step

    # Diagnostic: WSR after the full epoch (may differ from post-last-mix WSR
    # if clean-only tail updates partially erased the watermark signal).
    wsr_post_epoch = _compute_wsr_on_tensors(net, wm_tensors, device)
    net.train()
    _paired_diag_post_epoch = _wm_paired_diag(
        net, wm_tensors, device, logfile, tag='post_epoch_ep%d' % epoch,
        wm_bn_policy=('freeze_bn_stats' if freeze_bn else 'train_stats'))

    with open(logfile, 'a') as f:
        f.write('Epoch: %d | wm_bn_policy=%s\n' %
                (epoch, 'freeze_bn_stats' if freeze_bn else 'train_stats'))
        f.write(
            'Train loss: %.3f | WM loss: %.3f | Proto loss: %.4f | '
            'WM samples: %d | mixed_steps: %d/%d\n'
            % (train_loss / max(n_clean_steps, 1), wm_loss_avg,
               proto_loss_avg, n_wm_samples_used,
               n_wm_steps_done, _N_MIX_STEPS)
        )
        _diag_line = (
            '[WSR diag] post_last_mix=%.4f  post_epoch=%.4f  delta=%.4f  '
            'last_mix_raw_ce=%.4f  last_mix_batch_acc=%.4f'
            % (
                _wsr_post_last_mix if _wsr_post_last_mix is not None else -1.0,
                wsr_post_epoch,
                wsr_post_epoch - (_wsr_post_last_mix
                                  if _wsr_post_last_mix is not None
                                  else wsr_post_epoch),
                _last_mix_raw_ce,
                _last_mix_batch_acc,
            )
        )
        f.write(_diag_line + '\n')
        f.write('mixed_step_indices=%s\n' % actual_mixed_step_indices)
    print(_diag_line)
    print('mixed_step_indices=%s' % actual_mixed_step_indices)

    return {
        'train_loss': train_loss / max(n_clean_steps, 1),
        'wm_loss': wm_loss_avg,
        'proto_loss': proto_loss_avg,
        'n_wm_samples': n_wm_samples_used,
        'n_clean_batches': n_clean_steps,
        'n_mixed_steps': n_wm_steps_done,
        'mixed_step_indices': actual_mixed_step_indices,
        'wsr_post_last_mix': _wsr_post_last_mix,
        'wsr_post_epoch': wsr_post_epoch,
        'last_mix_raw_ce': _last_mix_raw_ce,
        'last_mix_batch_acc': _last_mix_batch_acc,
        'wm_paired_diag_post_last_mix': _paired_diag_post_last_mix,
        'wm_paired_diag_post_epoch': _paired_diag_post_epoch,
        'wm_bn_policy': 'freeze_bn_stats' if freeze_bn else 'train_stats',
    }


# ---------------------------------------------------------------------------
# Stage prototype computation
# ---------------------------------------------------------------------------

def compute_stage_prototypes(
    net: nn.Module,
    wm_loaders_by_id: dict,
    device,
) -> dict:
    """Compute L2-normalised mean prototype for each identity.

    Parameters
    ----------
    wm_loaders_by_id:
        Mapping {identity_id -> DataLoader} of training triggers (NOT query).
    device:
        Torch device for forward pass.

    Returns
    -------
    dict {identity_id -> [D] L2-normalised prototype tensor} on CPU.

    Algorithm
    ---------
    For each identity:
      1. Run all trigger images through net.extract_features (or a hook if
         extract_features is not available).
      2. L2-normalise each feature vector.
      3. Compute the mean.
      4. L2-normalise the mean.
    """
    net.eval()
    prototypes: dict = {}

    with torch.no_grad():
        for identity_id, loader in wm_loaders_by_id.items():
            feat_list: list[torch.Tensor] = []
            for inputs, _ in loader:
                inputs = inputs.to(device)
                if hasattr(net, 'extract_features'):
                    feats = net.extract_features(inputs)      # [B, D]
                else:
                    # Fallback: register hook on the last linear's input
                    _captured: list[torch.Tensor] = []

                    def _hook(module, inp, out, _cap=_captured):
                        _cap.append(inp[0].detach())

                    handle = net.linear.register_forward_hook(_hook) \
                        if hasattr(net, 'linear') else None
                    net(inputs)
                    if handle is not None:
                        handle.remove()
                    feats = _captured[0] if _captured else net(inputs)

                feats_norm = F.normalize(feats.float(), p=2, dim=1)  # [B, D]
                feat_list.append(feats_norm.cpu())

            if not feat_list:
                continue

            all_feats = torch.cat(feat_list, dim=0)       # [N, D]
            mean_feat = all_feats.mean(dim=0)              # [D]
            proto = F.normalize(mean_feat, p=2, dim=0)    # [D]
            prototypes[identity_id] = proto

    return prototypes
