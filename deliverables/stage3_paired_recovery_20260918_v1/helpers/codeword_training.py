"""Data contracts and lineage checks for cumulative codeword training."""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Mapping

from helpers.codeword_protocol import L, Q, validate_manifest


_POSITION_FILE = re.compile(r"^pos_(\d+)_sample_(\d+)\.png$", re.IGNORECASE)


def read_codeword_training_contract(
    manifest_path: str,
    train_root: str,
    identity: str = "id_0",
    samples_per_position: int = 50,
    expected_kind: str = "legal",
) -> dict[str, Any]:
    """Validate ordered labels.txt against the manifest's legal codeword.

    The generated filenames are part of the contract: lexical order is exactly
    codeword position then sample index.  No DataLoader is constructed here,
    so this function is safe for unit tests and never touches query/decoy.
    """
    if samples_per_position <= 0:
        raise ValueError("samples_per_position must be positive")
    manifest_file = Path(manifest_path).resolve()
    root = Path(train_root).resolve()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    validate_manifest(manifest)
    if manifest["q"] != Q or manifest["length"] != L:
        raise ValueError("codeword training requires q=10 and L=16")
    if expected_kind not in ("legal", "decoy"):
        raise ValueError("expected_kind must be 'legal' or 'decoy'")
    entries = [dict(entry) for entry in manifest["entries"]]
    entry = next(
        (item for item in entries
         if item.get("kind", item.get("run_type")) == expected_kind
         and item["identity"] == identity),
        None,
    )
    if entry is None:
        raise ValueError("missing %s identity %s in manifest" % (expected_kind, identity))
    codeword = [int(symbol) for symbol in entry["codeword"]]
    if len(codeword) != L or any(symbol < 0 or symbol >= Q for symbol in codeword):
        raise ValueError("manifest codeword must contain 16 symbols in [0, 9]")

    identity_root = root / entry["directory"]
    pictures = identity_root / "pics"
    labels_path = identity_root / "labels.txt"
    if not pictures.is_dir() or not labels_path.is_file():
        raise FileNotFoundError("missing codeword train data under %s" % identity_root)
    paths = sorted(path for path in pictures.iterdir() if path.is_file())
    parsed = []
    for path in paths:
        match = _POSITION_FILE.match(path.name)
        if match is None:
            raise ValueError("unexpected codeword filename: %s" % path.name)
        parsed.append((int(match.group(1)), int(match.group(2)), path))
    parsed.sort(key=lambda item: (item[0], item[1]))
    labels = [int(token) for token in labels_path.read_text(encoding="utf-8").split()]
    expected_total = L * samples_per_position
    if len(parsed) != expected_total or len(labels) != expected_total:
        raise ValueError(
            "expected %d images and labels, got images=%d labels=%d"
            % (expected_total, len(parsed), len(labels))
        )

    position_indices: list[list[int]] = [[] for _ in range(L)]
    ordered_paths: list[str] = []
    for index, (position, sample, path) in enumerate(parsed):
        expected_position = index // samples_per_position
        expected_sample = index % samples_per_position
        if position != expected_position or sample != expected_sample:
            raise ValueError("images must cover each position 0..15 in ordered 50-sample segments")
        expected_symbol = codeword[position]
        if labels[index] != expected_symbol:
            raise ValueError(
                "labels.txt index %d has %d, expected codeword[%d]=%d"
                % (index, labels[index], position, expected_symbol)
            )
        position_indices[position].append(index)
        ordered_paths.append(str(path))
    if any(len(indices) != samples_per_position for indices in position_indices):
        raise ValueError("every codeword position must have exactly %d images" % samples_per_position)
    return {
        "manifest": manifest,
        "entry": entry,
        "kind": entry.get("kind", entry.get("run_type")),
        "run_type": entry.get("run_type", entry.get("kind")),
        "identity_root": str(identity_root),
        "codeword": codeword,
        "labels": labels,
        "ordered_paths": ordered_paths,
        "position_indices": position_indices,
        "samples_per_position": samples_per_position,
    }


def infer_samples_per_position(
    manifest_path: str,
    root: str,
    expected_kind: str = "legal",
) -> int:
    """Infer samples/position from an existing split without assuming 50.

    All manifest entries of ``expected_kind`` must have the same number of
    position-indexed images, and labels.txt must cover the same total.  This is
    intentionally filesystem-based so v2 (50) and v3 (200) evaluation both
    work without changing the training contract defaults.
    """
    if expected_kind not in ("legal", "decoy"):
        raise ValueError("expected_kind must be 'legal' or 'decoy'")
    manifest_file = Path(manifest_path).resolve()
    split_root = Path(root).resolve()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    validate_manifest(manifest)
    entries = [entry for entry in manifest["entries"]
               if entry.get("kind", entry.get("run_type")) == expected_kind]
    if not entries:
        raise ValueError("manifest has no %s entries" % expected_kind)
    per_entry_counts = []
    for entry in entries:
        pictures = split_root / entry["directory"] / "pics"
        labels_path = split_root / entry["directory"] / "labels.txt"
        if not pictures.is_dir() or not labels_path.is_file():
            raise FileNotFoundError("missing %s split for %s" % (expected_kind, entry["identity"]))
        positions: dict[int, int] = {}
        image_count = 0
        for path in pictures.iterdir():
            if not path.is_file():
                continue
            match = _POSITION_FILE.match(path.name)
            if match is None:
                raise ValueError("unexpected codeword filename: %s" % path.name)
            position = int(match.group(1))
            if position < 0 or position >= L:
                raise ValueError("position index out of range in %s" % path.name)
            positions[position] = positions.get(position, 0) + 1
            image_count += 1
        if set(positions) != set(range(L)) or len(set(positions.values())) != 1:
            raise ValueError("%s identity %s does not have equal coverage for all %d positions"
                             % (expected_kind, entry["identity"], L))
        samples = next(iter(positions.values()))
        labels = labels_path.read_text(encoding="utf-8").split()
        if len(labels) != image_count:
            raise ValueError("%s identity %s has %d labels for %d images"
                             % (expected_kind, entry["identity"], len(labels), image_count))
        per_entry_counts.append(samples)
    if len(set(per_entry_counts)) != 1:
        raise ValueError("inconsistent samples_per_position across %s identities: %s"
                         % (expected_kind, per_entry_counts))
    return int(per_entry_counts[0])


def validate_stage_lineage(
    manifest: Mapping[str, Any],
    identity: str,
    stage: int,
    base_checkpoint_sha256: str,
    base_checkpoint_metadata: Mapping[str, Any] | None = None,
    manifest_path: str | None = None,
    manifest_sha256: str | None = None,
    replay_mode: str = "none",
    active_identity_prefix: list[str] | None = None,
) -> dict[str, Any]:
    """Validate the parent checkpoint required to train one cumulative stage.

    Stage 1 must begin exactly from the manifest's declared M0 hash.  Each
    later stage must begin from a codeword checkpoint that attests to the
    immediately previous legal identity, its codeword, and its commitment.
    This is a training-time lineage guard, not black-box evaluation evidence.
    """
    validate_manifest(manifest)
    if stage <= 0:
        raise ValueError("stage must be positive")
    if replay_mode not in ("none", "uniform"):
        raise ValueError("replay_mode must be 'none' or 'uniform'")
    legal = sorted(
        (dict(entry) for entry in manifest["entries"] if entry["kind"] == "legal"),
        key=lambda entry: int(entry["stage"]),
    )
    entry = next(
        (item for item in legal if int(item["stage"]) == int(stage)), None
    )
    if entry is None:
        raise ValueError("manifest has no legal entry for stage %d" % stage)
    if entry["identity"] != identity:
        raise ValueError(
            "stage %d requires identity %s, got %s"
            % (stage, entry["identity"], identity)
        )
    if identity != "id_%d" % (stage - 1):
        raise ValueError("cumulative codeword identities must use id_<stage-1>")

    base_hash = str(base_checkpoint_sha256)
    if stage == 1:
        expected_parent_hash = str(manifest["parent_hash"])
        if base_hash != expected_parent_hash:
            raise ValueError(
                "stage 1 base checkpoint SHA-256 does not match manifest parent_hash"
            )
        if active_identity_prefix is not None:
            expected_current_prefix = [
                item["identity"] for item in legal
                if int(item["stage"]) <= int(stage)
            ]
            if list(active_identity_prefix) != expected_current_prefix:
                raise ValueError("active identity prefix does not match manifest")
        return {
            "entry": entry,
            "previous_entry": None,
            "base_checkpoint_sha256": base_hash,
            "manifest_sha256": manifest_sha256,
        }

    previous_entry = next(
        (item for item in legal if int(item["stage"]) == int(stage) - 1), None
    )
    if previous_entry is None:
        raise ValueError("manifest has no legal parent entry for stage %d" % stage)
    if not isinstance(base_checkpoint_metadata, Mapping):
        raise ValueError("stage %d requires a metadata-bearing codeword parent checkpoint" % stage)
    metadata = base_checkpoint_metadata
    if metadata.get("run_type") != "black_box_codeword":
        raise ValueError("parent checkpoint is not a black_box_codeword checkpoint")
    if int(metadata.get("stage", -1)) != int(stage) - 1:
        raise ValueError("parent checkpoint stage does not immediately precede requested stage")
    if metadata.get("identity") != previous_entry["identity"]:
        raise ValueError("parent checkpoint identity does not match manifest predecessor")
    if [int(value) for value in metadata.get("codeword", [])] != [
        int(value) for value in previous_entry["codeword"]
    ]:
        raise ValueError("parent checkpoint codeword does not match manifest predecessor")
    if metadata.get("commitment") != previous_entry["commitment"]:
        raise ValueError("parent checkpoint commitment does not match manifest predecessor")
    if str(metadata.get("parent_hash", "")) != str(previous_entry["parent_hash"]):
        raise ValueError("parent checkpoint parent_hash does not match manifest predecessor")

    if replay_mode == "uniform":
        if metadata.get("replay_mode") != "uniform" or metadata.get("replay_used") is not True:
            raise ValueError("uniform replay requires a uniform replay predecessor")
        expected_prefix = [
            item["identity"] for item in legal
            if int(item["stage"]) <= int(stage) - 1
        ]
        recorded_prefix = metadata.get("active_identity_prefix")
        if list(recorded_prefix or []) != expected_prefix:
            raise ValueError("parent checkpoint active identity prefix does not match predecessor")

        recorded_budget = metadata.get("wm_budget", metadata.get("wm_budget_per_epoch"))
        if recorded_budget is not None and int(recorded_budget) != 1000:
            raise ValueError("uniform replay predecessor wm_budget must be 1000")
    if active_identity_prefix is not None:
        expected_current_prefix = [
            item["identity"] for item in legal
            if int(item["stage"]) <= int(stage)
        ]
        if list(active_identity_prefix) != expected_current_prefix:
            raise ValueError("active identity prefix does not match manifest")

    recorded_manifest_sha256 = metadata.get("manifest_sha256")
    if recorded_manifest_sha256 is not None:
        if manifest_sha256 is None or str(recorded_manifest_sha256) != str(manifest_sha256):
            raise ValueError("parent checkpoint manifest SHA-256 does not match requested manifest")
    if manifest_path is not None:
        recorded_manifest = metadata.get("manifest")
        if recorded_manifest is None or Path(recorded_manifest).resolve() != Path(manifest_path).resolve():
            raise ValueError("parent checkpoint manifest path does not match requested manifest")
    elif recorded_manifest_sha256 is None:
        # Older stage-1 checkpoints predate manifest_sha256.  They are
        # accepted only when their recorded absolute manifest path is the
        # exact path supplied for this run.
        raise ValueError("legacy parent checkpoint requires manifest path compatibility check")

    return {
        "entry": entry,
        "previous_entry": previous_entry,
        "base_checkpoint_sha256": base_hash,
        "manifest_sha256": manifest_sha256,
    }


def make_fixed_budget_schedule(
    position_indices: list[list[int]],
    wm_budget: int,
    epoch_seed: int,
) -> tuple[list[int], list[int]]:
    """Return exact-budget sample indices and per-position quotas.

    Each position appears at least equally often (difference at most one).  The
    source order within a position is cyclic and deterministic; position IDs
    are not inferred after scheduling and cannot be changed by loader shuffle.
    """
    if len(position_indices) != L or any(not indices for indices in position_indices):
        raise ValueError("all 16 codeword positions require at least one sample")
    if wm_budget <= 0:
        raise ValueError("wm_budget must be positive")
    base, remainder = divmod(wm_budget, L)
    offset = int(epoch_seed) % L
    quotas = [base + (1 if (position - offset) % L < remainder else 0) for position in range(L)]
    counters = [0] * L
    schedule: list[int] = []
    while len(schedule) < wm_budget:
        progressed = False
        for position in range(L):
            if counters[position] >= quotas[position]:
                continue
            indices = position_indices[position]
            source_offset = (int(epoch_seed) + counters[position]) % len(indices)
            schedule.append(indices[source_offset])
            counters[position] += 1
            progressed = True
        if not progressed:
            break
    if len(schedule) != wm_budget:
        raise AssertionError("watermark schedule did not meet requested budget")
    return schedule, quotas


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


def validate_uniform_schedule_samples(
    schedule: list[tuple[str, int, int]],
    samples_by_identity: Mapping[str, list[tuple[Any, Any, int, str]]],
    codeword_by_identity: Mapping[str, list[int]],
) -> None:
    """Verify schedule references against preloaded loader samples.

    The schedule stores a global sample index for each identity.  This guard
    makes the index/position/label contract explicit before any optimizer
    update can occur.
    """
    for item_index, (identity, sample_index, position) in enumerate(schedule):
        if identity not in samples_by_identity:
            raise ValueError("uniform schedule references unknown identity %s" % identity)
        if identity not in codeword_by_identity:
            raise ValueError("uniform schedule is missing codeword for %s" % identity)
        samples = samples_by_identity[identity]
        if not 0 <= int(sample_index) < len(samples):
            raise ValueError("uniform schedule sample index is out of range at %d" % item_index)
        if not 0 <= int(position) < L:
            raise ValueError("uniform schedule position is out of range at %d" % item_index)
        sample = samples[int(sample_index)]
        if int(sample[2]) != int(position):
            raise ValueError(
                "uniform schedule position mismatch at %d: sample=%d schedule=%d"
                % (item_index, int(sample[2]), int(position))
            )
        if len(sample) >= 4 and str(sample[3]) != str(identity):
            raise ValueError("uniform schedule identity mismatch at %d" % item_index)
        expected_label = int(codeword_by_identity[identity][int(position)])
        if int(sample[1]) != expected_label:
            raise ValueError(
                "uniform schedule label mismatch at %d: sample=%d expected=%d"
                % (item_index, int(sample[1]), expected_label)
            )


def margin_metadata(margin_weight: float = 0.0, margin: float = 0.0) -> dict[str, Any]:
    """Normalize reproducible watermark output-margin configuration."""
    weight = float(margin_weight)
    required_margin = float(margin)
    if not math.isfinite(weight) or not math.isfinite(required_margin):
        raise ValueError("margin_weight and margin must be finite")
    if weight < 0.0:
        raise ValueError("margin_weight must be non-negative")
    if required_margin < 0.0:
        raise ValueError("margin must be non-negative")
    if weight > 0.0 and required_margin <= 0.0:
        raise ValueError("margin must be positive when margin_weight is positive")
    return {
        "margin_weight": weight,
        "margin": required_margin,
        "margin_enabled": bool(weight > 0.0),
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


def assert_training_roots_only(train_root: str, query_root: str | None, decoy_root: str | None) -> dict[str, str | None]:
    """Reject path aliasing; callers may log query/decoy but must not load them."""
    train = os.path.normcase(os.path.abspath(train_root))
    query = os.path.normcase(os.path.abspath(query_root)) if query_root else None
    decoy = os.path.normcase(os.path.abspath(decoy_root)) if decoy_root else None
    if query == train or decoy == train or (query is not None and query == decoy):
        raise ValueError("train_root, query_root, and decoy_root must be distinct")
    return {"train_root": train, "query_root": query, "decoy_root": decoy}
