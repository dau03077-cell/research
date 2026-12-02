"""Codeword trainer for the black-box cumulative codeword protocol.

This entry point neither imports nor modifies the legacy lineage training
path.  It uses only ``train_root`` for optimizer updates; query and decoy
roots are accepted solely for path-isolation auditing and are never loaded.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from helpers.codeword_loader import get_codeword_loader
from helpers.codeword_protocol import validate_manifest
from helpers.codeword_training import (
    assert_training_roots_only,
    infer_samples_per_position,
    margin_metadata,
    make_fixed_budget_schedule,
    make_uniform_replay_schedule,
    read_codeword_training_contract,
    validate_uniform_schedule_samples,
    validate_stage_lineage,
    watermark_margin_loss,
)
from helpers.loaders import getdataloader
from helpers.codeword_run_audit import (
    source_record, reserve_new_directories, require_finite_losses,
)


N_MIX_STEPS = 10


def resolve_train_samples_per_position(
    manifest_path: str,
    train_root: str,
    explicit_samples_per_position: int | None,
) -> int:
    """Resolve the train split size from its ordered filesystem contract."""
    inferred = infer_samples_per_position(
        manifest_path, train_root, expected_kind="legal"
    )
    if explicit_samples_per_position is not None:
        if explicit_samples_per_position <= 0:
            raise ValueError("--samples-per-position must be positive")
        if int(explicit_samples_per_position) != inferred:
            raise ValueError(
                "--samples-per-position=%d does not match train-root contract=%d"
                % (explicit_samples_per_position, inferred)
            )
    return inferred


def fix_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@contextlib.contextmanager
def freeze_bn_stats(net: nn.Module):
    """Freeze BatchNorm buffers for a watermark forward only."""
    modules = [module for module in net.modules()
               if isinstance(module, nn.modules.batchnorm._BatchNorm)]
    prior_training = [module.training for module in modules]
    try:
        for module in modules:
            module.eval()
        yield
    finally:
        for module, was_training in zip(modules, prior_training):
            module.train(was_training)


def watermark_forward(net: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    with freeze_bn_stats(net):
        return net(inputs)


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _model_from_checkpoint(raw, device: str) -> nn.Module:
    """Build a model from the serialized-module/dict checkpoint shapes."""
    from models import ResNet18

    if isinstance(raw, nn.Module):
        model = raw
    elif isinstance(raw, dict):
        candidate = raw.get("net", raw.get("state_dict", raw))
        if isinstance(candidate, nn.Module):
            model = candidate
        else:
            key = next((name for name in candidate if name.endswith("linear.weight")), None)
            if key is None:
                raise KeyError("checkpoint state dict has no linear.weight")
            model = ResNet18(num_classes=candidate[key].shape[0])
            model.load_state_dict({name.replace("module.", "", 1): value
                                   for name, value in candidate.items()})
    else:
        raise TypeError("unsupported checkpoint type: %r" % type(raw))
    if isinstance(model, nn.DataParallel):
        model = model.module
    return model.to(device)


def load_checkpoint_with_metadata(path: str, device: str) -> tuple[nn.Module, dict]:
    """Load a model once and preserve mapping metadata for lineage validation."""
    raw = torch.load(path, map_location=device, weights_only=False)
    metadata = dict(raw) if isinstance(raw, dict) else {}
    return _model_from_checkpoint(raw, device), metadata


def load_checkpoint_metadata(path: str) -> dict:
    """Read checkpoint metadata without constructing a model."""
    raw = torch.load(path, map_location="cpu", weights_only=False)
    return dict(raw) if isinstance(raw, dict) else {}


def load_checkpoint(path: str, device: str) -> nn.Module:
    """Backward-compatible model-only checkpoint loader."""
    model, _ = load_checkpoint_with_metadata(path, device)
    return model


def preload_codeword_samples(loader, contract: dict) -> list[tuple[torch.Tensor, torch.Tensor, int]]:
    """Preload ordered train samples and retain their immutable codeword position."""
    samples: list[tuple[torch.Tensor, torch.Tensor, int]] = []
    expected_labels = contract["labels"]
    samples_per_position = contract["samples_per_position"]
    index = 0
    for inputs, labels in loader:  # loader is explicitly shuffle=False
        for row in range(inputs.shape[0]):
            if index >= len(expected_labels) or int(labels[row]) != expected_labels[index]:
                raise ValueError("loader order diverged from labels.txt at index %d" % index)
            position = index // samples_per_position
            samples.append((inputs[row].cpu(), labels[row].cpu(), position))
            index += 1
    if index != len(expected_labels):
        raise ValueError("loader count diverged from validated codeword contract")
    return samples


def preload_identity_codeword_samples(
    loader, contract: dict, identity: str,
) -> list[tuple[torch.Tensor, torch.Tensor, int]]:
    """Preload one validated identity while retaining its position labels."""
    return [(*sample, identity)
            for sample in preload_codeword_samples(loader, contract)]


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
        if not bool(torch.isfinite(total_loss).item()):
            raise FloatingPointError("non-finite uniform loss before optimizer update")
        total_loss.backward()
        optimizer.step()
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


def _mixed_step_positions(n_clean_batches: int) -> set[int]:
    if n_clean_batches < N_MIX_STEPS:
        raise ValueError("mixed_fixed_budget requires at least %d clean batches" % N_MIX_STEPS)
    return {(step + 1) * n_clean_batches // N_MIX_STEPS - 1
            for step in range(N_MIX_STEPS)}


def train_mixed_fixed_budget_epoch(
    net: nn.Module,
    clean_loader,
    all_wm_samples: list[tuple[torch.Tensor, torch.Tensor, int]],
    position_indices: list[list[int]],
    optimizer,
    criterion,
    device: str,
    wm_budget: int,
    epoch_seed: int,
) -> dict:
    """One mixed-fixed-budget epoch with frozen BN watermark forwards."""
    if wm_budget % N_MIX_STEPS:
        raise ValueError("wm_budget must be divisible by %d" % N_MIX_STEPS)
    schedule, position_quotas = make_fixed_budget_schedule(
        position_indices, wm_budget, epoch_seed
    )
    mixed_positions = _mixed_step_positions(len(clean_loader))
    wm_per_step = wm_budget // N_MIX_STEPS
    net.train()
    epoch_started = time.perf_counter()
    total_clean_batches = len(clean_loader)
    print(
        "[codeword] epoch start device=%s clean_batches=%d watermark_batches=%d "
        "wm_budget=%d" % (
            device, total_clean_batches, N_MIX_STEPS, wm_budget
        ),
        flush=True,
    )
    clean_correct = clean_total = 0
    wm_correct = wm_total = 0
    clean_loss_total = wm_loss_total = 0.0
    position_correct = [0] * len(position_indices)
    position_total = [0] * len(position_indices)
    wm_step = 0

    for clean_index, (inputs, targets) in enumerate(clean_loader):
        inputs, targets = inputs.to(device), targets.to(device).long()
        optimizer.zero_grad()
        clean_logits = net(inputs)
        clean_loss = criterion(clean_logits, targets)
        total_loss = clean_loss
        clean_loss_total += clean_loss.item() * targets.size(0)
        clean_correct += clean_logits.argmax(dim=1).eq(targets).sum().item()
        clean_total += targets.size(0)

        if clean_index in mixed_positions:
            start = wm_step * wm_per_step
            end = start + wm_per_step
            batch = [all_wm_samples[index] for index in schedule[start:end]]
            wm_inputs = torch.stack([item[0] for item in batch]).to(device)
            wm_targets = torch.stack([item[1] for item in batch]).to(device).long()
            wm_positions = [item[2] for item in batch]
            wm_logits = watermark_forward(net, wm_inputs)
            wm_loss = criterion(wm_logits, wm_targets)
            total_loss = total_loss + wm_loss
            wm_loss_total += wm_loss.item() * wm_targets.size(0)
            wm_predictions = wm_logits.argmax(dim=1)
            wm_correct += wm_predictions.eq(wm_targets).sum().item()
            wm_total += wm_targets.size(0)
            for prediction, target, position in zip(
                    wm_predictions.detach().cpu().tolist(), wm_targets.detach().cpu().tolist(), wm_positions):
                position_total[position] += 1
                position_correct[position] += int(prediction == target)
            wm_step += 1
        total_loss.backward()
        optimizer.step()

        if (clean_index + 1) % 10 == 0 or clean_index + 1 == total_clean_batches:
            elapsed = time.perf_counter() - epoch_started
            print(
                "[codeword] batch %d/%d elapsed=%.1fs clean_loss=%.5f "
                "watermark_loss=%s" % (
                    clean_index + 1,
                    total_clean_batches,
                    elapsed,
                    clean_loss.item(),
                    "%.5f" % wm_loss.item() if clean_index in mixed_positions else "N/A",
                ),
                flush=True,
            )

    if wm_step != N_MIX_STEPS or wm_total != wm_budget:
        raise AssertionError("mixed schedule used %d rather than %d watermark samples" % (wm_total, wm_budget))
    print(
        "[codeword] epoch end batches=%d watermark_samples=%d elapsed=%.1fs" % (
            total_clean_batches, wm_total, time.perf_counter() - epoch_started
        ),
        flush=True,
    )
    return {
        "n_clean_batches": len(clean_loader),
        "n_wm_samples": wm_total,
        "clean_train_accuracy": clean_correct / max(clean_total, 1),
        "clean_loss_mean": clean_loss_total / max(clean_total, 1),
        "wm_loss_total": wm_loss_total,
        "wm_loss_mean": wm_loss_total / max(wm_total, 1),
        "wm_symbol_accuracy": wm_correct / max(wm_total, 1),
        "position_symbol_accuracy": [
            position_correct[position] / max(position_total[position], 1)
            for position in range(len(position_indices))
        ],
        "position_sample_counts": position_total,
        "position_budget_quotas": position_quotas,
        "mixed_steps": wm_step,
        "wm_bn_policy": "freeze_bn_stats",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train one black-box codeword watermark stage")
    parser.add_argument("--base-checkpoint", default="./checkpoint/model_nowm_smoke.t7")
    parser.add_argument("--train-root", default="./data/codeword_k1_train_v2")
    parser.add_argument("--query-root", default="./data/codeword_k1_query_v2")
    parser.add_argument("--decoy-root", default="./data/codeword_k1_decoy_v2")
    parser.add_argument("--manifest", default="./data/codeword_k1_train_v2/codeword_manifest.json")
    parser.add_argument("--identity", default="id_0")
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument(
        "--samples-per-position", type=int, default=None,
        help="optional explicit train samples per codeword position; otherwise infer",
    )
    parser.add_argument("--wm-budget", type=int, default=1000)
    parser.add_argument(
        "--replay-mode", choices=["none", "uniform"], default="none",
        help="watermark replay policy; default none preserves sequential no-replay",
    )
    parser.add_argument(
        "--margin-weight", type=float, default=0.0,
        help="watermark-only output-margin loss weight; 0 disables it",
    )
    parser.add_argument(
        "--margin", type=float, default=0.0,
        help="required target-vs-nontarget logit margin when margin loss is enabled",
    )
    parser.add_argument("--stage-epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--dataset", default="cifar10")
    parser.add_argument("--train-db-path", default="./data")
    parser.add_argument("--test-db-path", default="./data")
    parser.add_argument("--save-dir", default="./checkpoint/codeword")
    parser.add_argument("--log-dir", default="./log")
    parser.add_argument("--results-dir", default="./results")
    parser.add_argument("--runname", default="codeword_stage_v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--require-new-output-dirs", action="store_true",
                        help="refuse even empty existing save/log/results directories")
    parser.add_argument(
        "--verify-lineage-only", action="store_true",
        help="validate the stage/identity/parent-checkpoint chain without training",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.stage_epochs <= 0:
        raise ValueError("--stage-epochs must be positive")
    if args.wm_budget != 1000:
        raise ValueError("codeword v1 fixes the watermark budget at 1000 per epoch")
    margin_config = margin_metadata(args.margin_weight, args.margin)
    if margin_config["margin_enabled"] and args.replay_mode != "uniform":
        raise ValueError("output-margin training requires --replay-mode uniform")
    fix_all_seeds(args.seed)
    roots = assert_training_roots_only(args.train_root, args.query_root, args.decoy_root)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    validate_manifest(manifest)
    legal_entries = sorted(
        (entry for entry in manifest["entries"] if entry["kind"] == "legal"),
        key=lambda entry: int(entry["stage"]),
    )
    active_entries = [entry for entry in legal_entries if int(entry["stage"]) <= args.stage]
    active_identity_prefix = [entry["identity"] for entry in active_entries]

    base_checkpoint_sha256 = _sha256(args.base_checkpoint)
    manifest_sha256 = _sha256(args.manifest)

    if args.verify_lineage_only:
        # Preflight reads only serialized metadata.  It intentionally does not
        # construct a model or any clean/watermark loader.
        base_checkpoint_metadata = load_checkpoint_metadata(args.base_checkpoint)
        lineage = validate_stage_lineage(
            manifest, args.identity, args.stage, base_checkpoint_sha256,
            base_checkpoint_metadata=base_checkpoint_metadata,
            manifest_path=args.manifest, manifest_sha256=manifest_sha256,
            replay_mode=args.replay_mode,
            active_identity_prefix=(active_identity_prefix
                                    if args.replay_mode == "uniform" else None),
        )
        print(
            "Lineage verified: stage=%d identity=%s parent=%s checkpoint_sha256=%s"
            % (
                args.stage,
                args.identity,
                lineage["previous_entry"]["identity"] if lineage["previous_entry"] else "M0",
                base_checkpoint_sha256,
            )
        )
        return

    samples_per_position = resolve_train_samples_per_position(
        args.manifest, args.train_root, args.samples_per_position
    )
    contract = read_codeword_training_contract(
        args.manifest, args.train_root, args.identity, samples_per_position
    )
    if int(contract["entry"]["stage"]) != args.stage:
        raise ValueError("manifest identity stage does not match --stage")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    model, base_checkpoint_metadata = load_checkpoint_with_metadata(args.base_checkpoint, device)
    lineage = validate_stage_lineage(
        manifest, args.identity, args.stage, base_checkpoint_sha256,
        base_checkpoint_metadata=base_checkpoint_metadata,
        manifest_path=args.manifest, manifest_sha256=manifest_sha256,
        replay_mode=args.replay_mode,
        active_identity_prefix=(active_identity_prefix
                                if args.replay_mode == "uniform" else None),
    )
    provenance = source_record()
    if args.require_new_output_dirs:
        reserve_new_directories((args.save_dir, args.log_dir, args.results_dir))
    else:
        for directory in (args.save_dir, args.log_dir, args.results_dir):
            os.makedirs(directory, exist_ok=True)
    checkpoint_path = os.path.join(args.save_dir, "M_%d_%s.t7" % (args.stage, args.runname))
    log_path = os.path.join(args.log_dir, "log_%s.txt" % args.runname)
    ledger_path = os.path.join(args.results_dir, "ledger_%s.jsonl" % args.runname)
    for output_path in (checkpoint_path, log_path, ledger_path):
        if os.path.exists(output_path):
            raise FileExistsError("refusing to overwrite historical output: %s" % output_path)

    train_loader, _, _ = getdataloader(
        args.dataset, args.train_db_path, args.test_db_path, args.batch_size
    )
    if args.replay_mode == "uniform":
        contracts_by_identity = {args.identity: contract}
        for entry in active_entries:
            if entry["identity"] in contracts_by_identity:
                continue
            contracts_by_identity[entry["identity"]] = read_codeword_training_contract(
                args.manifest, args.train_root, entry["identity"], samples_per_position
            )
        wm_samples_by_identity = {}
        position_indices_by_identity = {}
        for entry in active_entries:
            identity = entry["identity"]
            identity_loader = get_codeword_loader(
                contracts_by_identity[identity]["identity_root"], args.batch_size
            )
            wm_samples_by_identity[identity] = preload_identity_codeword_samples(
                identity_loader, contracts_by_identity[identity], identity
            )
            position_indices_by_identity[identity] = contracts_by_identity[identity][
                "position_indices"
            ]
    else:
        watermark_loader = get_codeword_loader(contract["identity_root"], args.batch_size)
        wm_samples = preload_codeword_samples(watermark_loader, contract)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)

    with open(log_path, "w", encoding="utf-8") as log:
        log.write(json.dumps({"source_provenance": provenance, "arguments": vars(args)},
                             sort_keys=True, allow_nan=False) + "\n")
        log.write("run_type=black_box_codeword_training\n")
        if args.replay_mode == "none":
            log.write("training_schedule=mixed_fixed_budget replay_mode=none replay_used=false wm_bn_policy=freeze_bn_stats\n")
        else:
            log.write("training_schedule=mixed_fixed_budget replay_mode=uniform replay_used=true wm_bn_policy=freeze_bn_stats\n")
        log.write("q=10 L=16 wm_budget=1000\n")
        log.write(
            "margin_weight=%s margin=%s margin_enabled=%s\n" % (
                margin_config["margin_weight"], margin_config["margin"],
                str(margin_config["margin_enabled"]).lower(),
            )
        )
        log.write("samples_per_position=%d\n" % samples_per_position)
        log.write("active_identity_prefix=%s\n" % (
            active_identity_prefix if args.replay_mode == "uniform" else [args.identity]
        ))
        log.write("train_root=%s\nquery_root=NOT_LOADED:%s\ndecoy_root=NOT_LOADED:%s\n" % (
            roots["train_root"], roots["query_root"], roots["decoy_root"]
        ))
        log.write("manifest=%s identity=%s codeword=%s\n" % (
            os.path.abspath(args.manifest), args.identity, contract["codeword"]
        ))
        log.write("stage=%d base_checkpoint_sha256=%s manifest_sha256=%s\n" % (
            args.stage, base_checkpoint_sha256, manifest_sha256
        ))
        log.write("previous_identity=%s previous_commitment=%s\n" % (
            lineage["previous_entry"]["identity"] if lineage["previous_entry"] else "M0",
            lineage["previous_entry"]["commitment"] if lineage["previous_entry"] else contract["manifest"]["genesis_commitment"],
        ))

    epoch_records = []
    for epoch in range(args.stage_epochs):
        actual_lr = optimizer.param_groups[0]["lr"]
        if args.replay_mode == "uniform":
            stats = train_mixed_fixed_budget_epoch_uniform(
                model, train_loader, wm_samples_by_identity,
                position_indices_by_identity, active_identity_prefix,
                {identity: contracts_by_identity[identity]["codeword"]
                 for identity in active_identity_prefix}, optimizer,
                criterion, device, args.wm_budget,
                args.seed + args.stage * 100000 + epoch,
                margin_weight=margin_config["margin_weight"],
                margin=margin_config["margin"],
            )
        else:
            stats = train_mixed_fixed_budget_epoch(
                model, train_loader, wm_samples, contract["position_indices"], optimizer,
                criterion, device, args.wm_budget, args.seed + epoch,
            )
        if args.replay_mode == "none":
            stats.update({
                "identity_budget_quotas": {args.identity: sum(stats["position_budget_quotas"])},
                "identity_sample_counts": {args.identity: stats["n_wm_samples"]},
                "identity_position_quotas": {args.identity: stats["position_budget_quotas"]},
                "identity_position_sample_counts": {args.identity: stats["position_sample_counts"]},
            })
        stats.update({
            "epoch": epoch,
            "actual_lr": actual_lr,
            "replay_mode": args.replay_mode,
            "replay_used": args.replay_mode == "uniform",
            "active_identity_prefix": list(
                active_identity_prefix if args.replay_mode == "uniform" else [args.identity]
            ),
            "wm_budget": args.wm_budget,
            **margin_config,
        })
        stats["finite_losses"] = require_finite_losses(stats)
        epoch_records.append(stats)
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(json.dumps(stats, sort_keys=True, allow_nan=False) + "\n")

    checkpoint = {
        "source_provenance": provenance,
        "arguments": vars(args),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "epoch_records": epoch_records,
        "actual_wm_samples_total": sum(r["n_wm_samples"] for r in epoch_records),
        "finite_losses": all(r["finite_losses"] for r in epoch_records),
        "net": model,
        "run_type": "black_box_codeword",
        "stage": args.stage,
        "identity": args.identity,
        "codeword": contract["codeword"],
        "commitment": contract["entry"]["commitment"],
        "parent_hash": contract["entry"]["parent_hash"],
        "base_checkpoint": os.path.abspath(args.base_checkpoint),
        "previous_commitment": contract["entry"]["previous_commitment"],
        "previous_identity": (
            lineage["previous_entry"]["identity"] if lineage["previous_entry"] else None
        ),
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "manifest_sha256": manifest_sha256,
        "method": "codeword_mixed_fixed_budget",
        "wm_bn_policy": "freeze_bn_stats",
        "wm_budget_per_epoch": args.wm_budget,
        "samples_per_position": samples_per_position,
        "stage_epochs": args.stage_epochs,
        "actual_lr": optimizer.param_groups[0]["lr"],
        "manifest": os.path.abspath(args.manifest),
        "query_root_loaded_for_training": False,
        "decoy_root_loaded_for_training": False,
        "replay_mode": args.replay_mode,
        "active_identity_prefix": list(
            active_identity_prefix if args.replay_mode == "uniform" else [args.identity]
        ),
        "wm_budget": args.wm_budget,
        "identity_budget_quotas": epoch_records[-1]["identity_budget_quotas"],
        "identity_sample_counts": epoch_records[-1]["identity_sample_counts"],
        "replay_used": False,
        **margin_config,
    }
    if args.replay_mode == "uniform":
        checkpoint.update({
            "method": "codeword_uniform_replay",
            "replay_used": True,
            "identity_budget_quotas": epoch_records[-1]["identity_budget_quotas"],
            "identity_sample_counts": epoch_records[-1]["identity_sample_counts"],
            "identity_position_quotas": epoch_records[-1]["identity_position_quotas"],
            "identity_position_sample_counts": epoch_records[-1][
                "identity_position_sample_counts"
            ],
        })
    torch.save(checkpoint, checkpoint_path)
    ledger = {
        "source_provenance": provenance,
        "arguments": vars(args),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "stage_epochs": args.stage_epochs,
        "actual_wm_samples_total": sum(r["n_wm_samples"] for r in epoch_records),
        "finite_losses": all(r["finite_losses"] for r in epoch_records),
        "run_type": "black_box_codeword",
        "runname": args.runname,
        "checkpoint": os.path.abspath(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "base_checkpoint": os.path.abspath(args.base_checkpoint),
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "manifest_sha256": manifest_sha256,
        "manifest": os.path.abspath(args.manifest),
        "identity": args.identity,
        "stage": args.stage,
        "q": 10,
        "length": 16,
        "codeword": contract["codeword"],
        "commitment": contract["entry"]["commitment"],
        "previous_commitment": contract["entry"]["previous_commitment"],
        "previous_identity": (
            lineage["previous_entry"]["identity"] if lineage["previous_entry"] else None
        ),
        "training_schedule": "mixed_fixed_budget",
        "wm_bn_policy": "freeze_bn_stats",
        "wm_budget_per_epoch": args.wm_budget,
        "samples_per_position": samples_per_position,
        "query_root_loaded_for_training": False,
        "decoy_root_loaded_for_training": False,
        "replay_mode": args.replay_mode,
        "active_identity_prefix": list(
            active_identity_prefix if args.replay_mode == "uniform" else [args.identity]
        ),
        "wm_budget": args.wm_budget,
        "replay_used": args.replay_mode == "uniform",
        **margin_config,
        "identity_budget_quotas_by_epoch": [
            record["identity_budget_quotas"] for record in epoch_records
        ],
        "identity_sample_counts_by_epoch": [
            record["identity_sample_counts"] for record in epoch_records
        ],
        "epoch_records": epoch_records,
    }
    if args.replay_mode == "uniform":
        ledger.update({
            "method": "codeword_uniform_replay",
            "identity_position_quotas_by_epoch": [
                record["identity_position_quotas"] for record in epoch_records
            ],
            "identity_position_sample_counts_by_epoch": [
                record["identity_position_sample_counts"]
                for record in epoch_records
            ],
        })
    with open(ledger_path, "a", encoding="utf-8") as ledger_file:
        ledger_file.write(json.dumps(ledger, sort_keys=True, allow_nan=False) + "\n")
    print("Checkpoint saved: %s" % checkpoint_path)
    print("Log saved: %s" % log_path)
    print("Ledger saved: %s" % ledger_path)
    print("No codeword evaluation was run automatically.")


if __name__ == "__main__":
    main()
