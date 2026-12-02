from typing import Mapping, Any

def make_uniform_replay_schedule(
    position_indices_by_identity: Mapping[str, list[list[int]]],
    active_identity_prefix: list[str],
    wm_budget: int,
    epoch_seed: int,
) -> tuple[list[tuple[str, int, int]], dict[str, Any]]:
    """Build a deterministic, no-replacement uniform replay schedule.

    The total budget is first divided across identities, then each identity's
    quota is divided across its 16 positions.  Both remainder allocations
    rotate with ``epoch_seed`` so no identity or position is permanently
    favored.
    """
    if not active_identity_prefix:
        raise ValueError("uniform replay requires at least one active identity")
    if wm_budget <= 0:
        raise ValueError("wm_budget must be positive")
    active = list(active_identity_prefix)
    if len(set(active)) != len(active):
        raise ValueError("active identity prefix must not contain duplicates")
    if any(identity not in position_indices_by_identity
           for identity in active):
        raise ValueError("uniform replay is missing an active identity contract")
    identity_count = len(active)
    base, remainder = divmod(int(wm_budget), identity_count)
    identity_quotas = {
        identity: base + (1 if (index - int(epoch_seed)) % identity_count < remainder else 0)
        for index, identity in enumerate(active)
    }
    per_identity_schedule: dict[str, list[tuple[str, int, int]]] = {}
    identity_position_quotas: dict[str, list[int]] = {}
    for identity_index, identity in enumerate(active):
        positions = position_indices_by_identity[identity]
        if len(positions) != 16 or any(not values for values in positions):
            raise ValueError("uniform replay requires all 16 non-empty positions")
        quota = identity_quotas[identity]
        position_base, position_remainder = divmod(quota, len(positions))
        position_quotas = [
            position_base + (1 if (position - int(epoch_seed) - identity_index) % len(positions) < position_remainder else 0)
            for position in range(len(positions))
        ]
        identity_position_quotas[identity] = position_quotas
        per_position_schedule: dict[int, list[tuple[str, int, int]]] = {}
        identity_schedule: list[tuple[str, int, int]] = []
        for position, position_quota in enumerate(position_quotas):
            # Local deterministic permutation; each epoch samples without
            # replacement whenever the bucket is large enough.  For the
            # legacy 50-sample contract, a 1000 budget necessarily requires a
            # deterministic wrap after the first pass.
            import random
            rng = random.Random(
                int(epoch_seed) * 1000003 + identity_index * 9176 + position
            )
            candidates = list(positions[position])
            rng.shuffle(candidates)
            selected = [candidates[index % len(candidates)]
                        for index in range(position_quota)]
            per_position_schedule[position] = [
                (identity, sample_index, position) for sample_index in selected
            ]

        # Keep position order interleaved within each identity.  A contiguous
        # position block changes the stage-1 training distribution and can make
        # a single identity behave differently from the no-replay schedule.
        position_cursors = [0] * len(positions)
        while len(identity_schedule) < identity_quotas[identity]:
            progressed = False
            for position in range(len(positions)):
                cursor = position_cursors[position]
                values = per_position_schedule[position]
                if cursor >= len(values):
                    continue
                identity_schedule.append(values[cursor])
                position_cursors[position] = cursor + 1
                progressed = True
            if not progressed:
                break
        if len(identity_schedule) != identity_quotas[identity]:
            raise AssertionError(
                "uniform identity schedule did not meet its quota for %s" % identity
            )
        per_identity_schedule[identity] = identity_schedule

    # Interleave identities so every mixed watermark step receives the same
    # replay policy instead of training one identity in a contiguous block.
    schedule: list[tuple[str, int, int]] = []
    cursors = {identity: 0 for identity in active}
    while len(schedule) < int(wm_budget):
        progressed = False
        for identity in active:
            cursor = cursors[identity]
            values = per_identity_schedule[identity]
            if cursor >= len(values):
                continue
            schedule.append(values[cursor])
            cursors[identity] = cursor + 1
            progressed = True
        if not progressed:
            break
    if len(schedule) != int(wm_budget):
        raise AssertionError("uniform replay schedule did not meet requested budget")
    return schedule, {
        "identity_budget_quotas": identity_quotas,
        "identity_position_quotas": identity_position_quotas,
    }

def watermark_margin_loss(logits: Any, targets: Any, margin: float):
    """Penalize watermark outputs below the target-vs-nontarget margin.

    For each sample this is ``max(0, margin - (z_y - max_{c != y} z_c))``.
    The caller controls its contribution with ``margin_weight``.
    """
    required_margin = float(margin)
    if required_margin < 0.0:
        raise ValueError("margin must be non-negative")
    if getattr(logits, "ndim", None) != 2:
        raise ValueError("logits must have shape [batch, classes]")
    if getattr(targets, "ndim", None) != 1 or targets.shape[0] != logits.shape[0]:
        raise ValueError("targets must have shape [batch]")
    if logits.shape[1] < 2:
        raise ValueError("margin loss requires at least two classes")
    if bool(((targets < 0) | (targets >= logits.shape[1])).any().item()):
        raise ValueError("target index is out of range")
    target_scores = logits.gather(1, targets.reshape(-1, 1)).squeeze(1)
    non_target_logits = logits.clone()
    non_target_logits.scatter_(1, targets.reshape(-1, 1), float("-inf"))
    highest_non_target = non_target_logits.max(dim=1).values
    return (required_margin - (target_scores - highest_non_target)).clamp_min(0).mean()
