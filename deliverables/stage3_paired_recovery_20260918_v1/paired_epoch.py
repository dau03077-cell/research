from train_codeword import (nn, torch, time, margin_metadata, N_MIX_STEPS, make_uniform_replay_schedule, validate_uniform_schedule_samples, _mixed_step_positions, watermark_forward, watermark_margin_loss)

def train_mixed_fixed_budget_epoch_uniform(
    net: nn.Module,
    clean_loader,
    wm_samples_by_identity: dict[str, list[tuple[torch.Tensor, torch.Tensor, int, str]]],
    position_indices_by_identity: dict[str, list[list[int]]],
    active_identity_prefix: list[str],
    codeword_by_identity: dict[str, list[int]],
    optimizer,
    criterion,
    device: str,
    wm_budget: int,
    epoch_seed: int,
    margin_weight: float = 0.0,
    margin: float = 0.0,
    observer=None,
) -> dict:
    """Train one epoch with uniform replay across the complete legal prefix."""
    margin_config = margin_metadata(margin_weight, margin)
    if wm_budget % N_MIX_STEPS:
        raise ValueError("wm_budget must be divisible by %d" % N_MIX_STEPS)
    schedule, quotas = make_uniform_replay_schedule(
        position_indices_by_identity, active_identity_prefix,
        wm_budget, epoch_seed,
    )
    validate_uniform_schedule_samples(
        schedule, wm_samples_by_identity, codeword_by_identity,
    )
    mixed_positions = _mixed_step_positions(len(clean_loader))
    wm_per_step = wm_budget // N_MIX_STEPS
    net.train()
    epoch_started = time.perf_counter()
    total_clean_batches = len(clean_loader)
    print(
        "[codeword] uniform epoch start device=%s clean_batches=%d "
        "watermark_batches=%d wm_budget=%d active_identity_prefix=%s" % (
            device, total_clean_batches, N_MIX_STEPS, wm_budget,
            active_identity_prefix,
        ), flush=True,
    )
    clean_correct = clean_total = 0
    wm_correct = wm_total = 0
    clean_loss_total = wm_loss_total = wm_margin_loss_total = 0.0
    identity_correct = {identity: 0 for identity in active_identity_prefix}
    identity_total = {identity: 0 for identity in active_identity_prefix}
    identity_position_correct = {
        identity: [0] * 16 for identity in active_identity_prefix
    }
    identity_position_total = {
        identity: [0] * 16 for identity in active_identity_prefix
    }
    wm_step = 0
    for clean_index, (inputs, targets) in enumerate(clean_loader):
        observer.clean(clean_index, inputs, targets)
        inputs, targets = inputs.to(device), targets.to(device).long()
        optimizer.zero_grad()
        clean_logits = net(inputs)
        clean_loss = criterion(clean_logits, targets)
        total_loss = clean_loss
        clean_loss_total += clean_loss.item() * targets.size(0)
        clean_correct += clean_logits.argmax(dim=1).eq(targets).sum().item()
        clean_total += targets.size(0)
        wm_loss = None
        if clean_index in mixed_positions:
            start = wm_step * wm_per_step
            end = start + wm_per_step
            batch_refs = schedule[start:end]
            batch = [
                wm_samples_by_identity[identity][sample_index]
                for identity, sample_index, _ in batch_refs
            ]
            wm_inputs = torch.stack([item[0] for item in batch]).to(device)
            wm_targets = torch.stack([item[1] for item in batch]).to(device).long()
            observer.watermark(batch_refs, wm_inputs, wm_targets)
            wm_logits = watermark_forward(net, wm_inputs)
            wm_loss = criterion(wm_logits, wm_targets)
            total_loss = total_loss + wm_loss
            wm_loss_total += wm_loss.item() * wm_targets.size(0)
            if margin_config["margin_enabled"]:
                wm_margin_loss = watermark_margin_loss(
                    wm_logits, wm_targets, margin_config["margin"]
                )
                total_loss = total_loss + margin_config["margin_weight"] * wm_margin_loss
                wm_margin_loss_total += wm_margin_loss.item() * wm_targets.size(0)
            wm_predictions = wm_logits.argmax(dim=1)
            wm_correct += wm_predictions.eq(wm_targets).sum().item()
            wm_total += wm_targets.size(0)
            for prediction, target, (identity, _, position) in zip(
                    wm_predictions.detach().cpu().tolist(),
                    wm_targets.detach().cpu().tolist(), batch_refs):
                identity_total[identity] += 1
                identity_correct[identity] += int(prediction == int(target))
                identity_position_total[identity][position] += 1
                identity_position_correct[identity][position] += int(prediction == int(target))
            wm_step += 1
        observer.before_update()
        if not bool(torch.isfinite(total_loss).item()):
            raise FloatingPointError("non-finite uniform loss before optimizer update")
        total_loss.backward()
        optimizer.step()
        observer.after_update()
        if (clean_index + 1) % 10 == 0 or clean_index + 1 == total_clean_batches:
            elapsed = time.perf_counter() - epoch_started
            print(
                "[codeword] uniform batch %d/%d elapsed=%.1fs clean_loss=%.5f "
                "watermark_loss=%s" % (
                    clean_index + 1, total_clean_batches, elapsed,
                    clean_loss.item(), "%.5f" % wm_loss.item()
                    if wm_loss is not None else "N/A",
                ), flush=True,
            )
    if wm_step != N_MIX_STEPS or wm_total != wm_budget:
        raise AssertionError(
            "uniform replay schedule used %d/%d watermark samples"
            % (wm_total, wm_budget)
        )
    identity_position_quotas = quotas["identity_position_quotas"]
    print(
        "[codeword] uniform epoch end batches=%d watermark_samples=%d elapsed=%.1fs" % (
            total_clean_batches, wm_total, time.perf_counter() - epoch_started
        ), flush=True,
    )
    return {
        "n_clean_batches": len(clean_loader),
        "n_clean_samples": clean_total,
        "n_wm_samples": wm_total,
        "wm_budget": wm_budget,
        "clean_train_accuracy": clean_correct / max(clean_total, 1),
        "clean_loss_mean": clean_loss_total / max(clean_total, 1),
        "wm_loss_total": wm_loss_total,
        "wm_loss_mean": wm_loss_total / max(wm_total, 1),
        "wm_margin_loss_total": wm_margin_loss_total,
        "wm_margin_loss_mean": wm_margin_loss_total / max(wm_total, 1),
        "wm_symbol_accuracy": wm_correct / max(wm_total, 1),
        "identity_budget_quotas": quotas["identity_budget_quotas"],
        "identity_sample_counts": identity_total,
        "identity_symbol_accuracy": {
            identity: identity_correct[identity] / max(identity_total[identity], 1)
            for identity in active_identity_prefix
        },
        "identity_position_quotas": identity_position_quotas,
        "identity_position_sample_counts": identity_position_total,
        "identity_position_symbol_accuracy": {
            identity: [
                identity_position_correct[identity][position] /
                max(identity_position_total[identity][position], 1)
                for position in range(16)
            ] for identity in active_identity_prefix
        },
        "mixed_steps": wm_step,
        "wm_bn_policy": "freeze_bn_stats",
        "replay_mode": "uniform",
        "replay_used": True,
        "active_identity_prefix": list(active_identity_prefix),
        **margin_config,
    }
