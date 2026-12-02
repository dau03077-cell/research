"""Auditable controls for one conditional stage-3 A/B experiment (stdlib at import)."""
from __future__ import annotations
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from diagnose_fixed_codeword_models import require, file_sha, read_json, write_json

VERSION = "stage3_paired_ablation_20260917_v2"
PARENT_SHA = "96550c7d3ee823d926ea907a9b82eb3c26f025b6d4c1ceca62f8dd5d5d13c905"
STAGE2_BASE_SHA = "73ffe22c729d1a60b381756633ec698063363b20710d3c03281cb32e49bbfd17"
MANIFEST_SHA = "61f044d619ab9d7d3e5d420a17d19170abd4beda06bb6e1ae5acfc6dc72ff200"
CALIBRATION_FILE_SHA = "53bfe35cfabb955c2f981019344592762c7f63e869dea15d6af02ebf63951b29"
ACTIVE = ["id_0", "id_1", "id_2"]
COMMON = dict(stage=3, identity="id_2", stage_epochs=120, seed=314159, lr=.0001,
              batch_size=100, clean_per_epoch=50000, wm_budget=1000, samples_per_position=200,
              replay_mode="uniform", wm_bn_policy="freeze_bn_stats", margin=1.0,
              optimizer="SGD", momentum=.9, weight_decay=.0005,
              optimizer_steps=60000, clean_presentations=6000000, wm_presentations=120000)
SCOPE = {
    "experiment": "conditional stage3 margin ablation given a stage2 model with margin-training history",
    "not_full_pipeline_margin_ablation": True,
    "query": "previously used development diagnostic set; no parameter or threshold selection",
    "train_pool": "deterministic evaluation preprocessing, not training-augmentation accuracy; use presentation_count to identify actually presented images",
    "interpretation": "one paired run, descriptive conditional A/B comparison; no statistical significance or causal mechanism claim",
    "historical_stage3": "reference only; never substitutes for the new paired B branch",
    "region_isolation": "not implemented", "cryptographic_binding": "unverified",
    "logit_gap": "raw scores, not probabilities or calibrated confidence",
    "cuda": "strict deterministic algorithms requested; unsupported operations stop; no cross-device/version bitwise guarantee",
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def object_sha(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def branch_config(branch):
    require(branch in ("A", "B"), "only branches A and B are allowed")
    return {**COMMON, "branch": branch, "margin_weight": 0.0 if branch == "A" else .5,
            "margin_enabled": branch == "B", "ablation_id": VERSION, "parent_sha256": PARENT_SHA}


def validate_transition(branch, parent_sha, parent, lineage_validator, manifest, manifest_path):
    """No metadata rewriting and no bypass of the existing lineage validator."""
    config = branch_config(branch)
    require(parent_sha == PARENT_SHA, "only the pinned stage2 parent is allowed")
    expected = dict(stage=2, identity="id_1", stage_epochs=120, margin_weight=.5, margin=1.0,
                    margin_enabled=True, replay_mode="uniform", replay_used=True,
                    manifest_sha256=MANIFEST_SHA, active_identity_prefix=["id_0", "id_1"])
    for key, value in expected.items():
        require(key in parent, "checkpoint missing required field: " + key)
        require(parent[key] == value, "ablation parent metadata mismatch: " + key)
    lineage_validator(manifest, "id_2", 3, parent_sha,
                      base_checkpoint_metadata=parent, manifest_path=str(manifest_path),
                      manifest_sha256=MANIFEST_SHA, replay_mode="uniform", active_identity_prefix=ACTIVE)
    return {"ablation_id": VERSION, "parent_margin_weight": .5, "child_margin_weight": config["margin_weight"],
            "margin": 1.0, "original_lineage_validator_executed": True,
            "scope": "only pinned stage2 -> stage3/id_2; only child margin_weight differs between A/B",
            "historical_validator_unchanged": True}


PARENT_SHARED_FIELDS = (
    "stage", "identity", "stage_epochs", "margin_weight", "margin", "margin_enabled",
    "manifest_sha256", "manifest", "codeword", "commitment", "base_checkpoint_sha256",
    "active_identity_prefix", "run_type", "replay_mode", "replay_used", "wm_budget",
    "seed", "batch_size", "actual_wm_samples_total", "finite_losses", "epoch_records",
    "source_provenance",
)


def required_fields(record, fields, label):
    require(isinstance(record, dict), label + " must be a mapping")
    for key in fields:
        require(key in record and record[key] is not None, label + " missing required field: " + key)


def validate_parent_records(metadata, ledger, manifest):
    """Protocol parent_hash and actual checkpoint ancestry are distinct evidence."""
    required_fields(metadata, PARENT_SHARED_FIELDS + ("parent_hash", "actual_lr"), "checkpoint")
    required_fields(ledger, PARENT_SHARED_FIELDS + ("checkpoint_sha256",), "ledger")
    require(ledger["checkpoint_sha256"] == PARENT_SHA, "parent ledger checkpoint mismatch")
    for key in PARENT_SHARED_FIELDS:
        require(metadata[key] == ledger[key], "parent ledger/metadata mismatch: " + key)
    entries = [e for e in manifest["entries"] if e["kind"] == "legal" and e["identity"] == "id_1" and e["stage"] == 2]
    require(len(entries) == 1, "unique stage2/id_1 protocol entry required")
    entry = entries[0]
    required_fields(entry, ("parent_hash", "codeword", "commitment"), "manifest stage2 entry")
    for key in ("parent_hash", "codeword", "commitment"):
        require(metadata[key] == entry[key], "checkpoint protocol mismatch: " + key)
    if "parent_hash" in ledger:
        require(ledger["parent_hash"] == metadata["parent_hash"] == entry["parent_hash"], "optional ledger protocol parent_hash mismatch")
    require(metadata["base_checkpoint_sha256"] == ledger["base_checkpoint_sha256"] == STAGE2_BASE_SHA,
            "actual stage2 inheritance base_checkpoint_sha256 mismatch")
    for key, expected in {"seed":314159,"batch_size":100,"actual_wm_samples_total":120000,"finite_losses":True}.items():
        require(metadata[key] == expected, "parent training metadata mismatch: " + key)
    require(metadata["actual_lr"] == .0001 and len(metadata["epoch_records"]) == 120, "parent training duration/lr mismatch")
    return {"protocol_parent_hash":metadata["parent_hash"],
            "actual_stage2_base_checkpoint_sha256":STAGE2_BASE_SHA,
            "stage2_checkpoint_sha256":PARENT_SHA,"ledger_protocol_parent_hash_present":"parent_hash" in ledger,
            "actual_ancestry_evidence":"pinned stage1 final SHA256 from verified development inheritance record; no stage1 inference"}


def tensor_sha(tensor):
    value = tensor.detach().cpu().contiguous()
    h = hashlib.sha256((str(value.dtype) + str(tuple(value.shape))).encode())
    h.update(value.numpy().tobytes())
    return h.hexdigest()


def make_step(epoch, batch, indices, clean_hash, targets, refs=None, wm_hash=None, wm_targets=None):
    return dict(epoch=epoch, clean_batch=batch, optimizer_step=epoch * 500 + batch + 1,
                clean_indices=list(indices), clean_tensor_sha256=clean_hash, clean_targets=list(targets),
                watermark_refs=[list(r) for r in (refs or [])], watermark_tensor_sha256=wm_hash,
                watermark_targets=list(wm_targets or []))


def compare_step(actual, expected):
    require(actual == expected, "paired input mismatch BEFORE optimizer update at epoch=%s batch=%s" %
            (actual.get("epoch"), actual.get("clean_batch")))


def instrument_epoch(source):
    """Only four observational hook sites; numerical body must strip back exactly."""
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "train_mixed_fixed_budget_epoch_uniform")
    original = "\n".join(source.splitlines()[node.lineno - 1:node.end_lineno])
    replacements = [
        ("    margin: float = 0.0,\n", "    margin: float = 0.0,\n    observer=None,\n"),
        ("        inputs, targets = inputs.to(device), targets.to(device).long()", "        observer.clean(clean_index, inputs, targets)\n        inputs, targets = inputs.to(device), targets.to(device).long()"),
        ("            wm_logits = watermark_forward(net, wm_inputs)", "            observer.watermark(batch_refs, wm_inputs, wm_targets)\n            wm_logits = watermark_forward(net, wm_inputs)"),
        ("        if not bool(torch.isfinite(total_loss).item()):", "        observer.before_update()\n        if not bool(torch.isfinite(total_loss).item()):"),
        ("        optimizer.step()", "        optimizer.step()\n        observer.after_update()"),
    ]
    instrumented = original
    for old, new in replacements:
        require(instrumented.count(old) == 1, "unexpected historical epoch source at instrumentation site")
        instrumented = instrumented.replace(old, new)
    restored = instrumented
    for old, new in reversed(replacements):
        restored = restored.replace(new, old)
    require(ast.dump(ast.parse(restored)) == ast.dump(ast.parse(original)), "numerical epoch body changed")
    imports = "from train_codeword import (nn, torch, time, margin_metadata, N_MIX_STEPS, make_uniform_replay_schedule, validate_uniform_schedule_samples, _mixed_step_positions, watermark_forward, watermark_margin_loss)\n\n"
    # Check nested comprehensions as well as the function's own bytecode globals.
    import builtins
    import symtable
    symbols = symtable.symtable(instrumented, "paired_epoch.py", "exec")
    imported = {a.name for n in ast.parse(imports).body for a in n.names}
    def check(table):
        for symbol in table.get_symbols():
            if symbol.is_referenced() and symbol.is_global():
                require(symbol.get_name() in imported or hasattr(builtins, symbol.get_name()),
                        "unresolved extracted epoch global: " + symbol.get_name())
        for child in table.get_children():
            check(child)
    for child in symbols.get_children():
        check(child)
    return imports + instrumented + "\n"


def validate_epoch(stats, epoch, config, quotas):
    expected = dict(n_clean_batches=500, n_clean_samples=50000, n_wm_samples=1000,
                    mixed_steps=10, wm_budget=1000, wm_bn_policy="freeze_bn_stats",
                    replay_mode="uniform", replay_used=True, active_identity_prefix=ACTIVE,
                    margin_weight=config["margin_weight"], margin=1.0, margin_enabled=config["margin_enabled"])
    for key, value in expected.items():
        require(stats.get(key) == value, "epoch %d mismatch: %s" % (epoch, key))
    for key in ("clean_loss_mean", "wm_loss_mean", "wm_margin_loss_mean", "wm_loss_total", "wm_margin_loss_total"):
        require(math.isfinite(stats[key]) and stats[key] >= 0, "nonfinite/negative loss: " + key)
    for count_key, quota_key in (("identity_sample_counts", "identity_budget_quotas"),
                                 ("identity_position_sample_counts", "identity_position_quotas")):
        require(stats[count_key] == stats[quota_key] == quotas[quota_key], "actual replay quota mismatch")
    require(sum(stats["identity_sample_counts"].values()) == 1000, "identity count total mismatch")
    require(all(sum(stats["identity_position_sample_counts"][i]) == stats["identity_sample_counts"][i] for i in ACTIVE), "position count totals mismatch")
    for prefix in ("wm_loss", "wm_margin_loss"):
        require(math.isclose(stats[prefix + "_total"], 1000 * stats[prefix + "_mean"], rel_tol=1e-9, abs_tol=1e-9), "loss mean/total mismatch")


class StepObserver:
    """Records inputs to successful updates, checks reference before update, retains no image tensors."""
    def __init__(self, handle, reference=None):
        self.handle, self.reference = handle, reference
        self.coverage = {i: [0] * 3200 for i in ACTIVE}
        self.steps = self.clean_total = self.wm_total = 0
        self.pending = None

    def start_epoch(self, epoch, loader, schedule):
        self.epoch, self.loader, self.schedule = epoch, loader, schedule
        self.epoch_indices, self.epoch_wm = [], []
        self.epoch_steps = 0

    def clean(self, index, inputs, targets):
        require(self.pending is None, "uncommitted previous step")
        self.pending = make_step(self.epoch, index, self.loader.current_indices, tensor_sha(inputs), targets.tolist())

    def watermark(self, refs, inputs, targets):
        self.pending.update(watermark_refs=[list(r) for r in refs], watermark_tensor_sha256=tensor_sha(inputs), watermark_targets=targets.tolist())

    def before_update(self):
        row = self.pending
        require(row is not None and len(row["clean_indices"]) == len(row["clean_targets"]) == 100, "clean batch budget")
        require(row["clean_batch"] == self.epoch_steps and row["optimizer_step"] == self.steps + 1, "step order")
        mixed = (row["clean_batch"] + 1) % 50 == 0
        wm_start = len(self.epoch_wm)
        expected = [list(r) for r in self.schedule[wm_start:wm_start + 100]] if mixed else []
        require(row["watermark_refs"] == expected and len(row["watermark_targets"]) == len(expected), "actual watermark schedule differs")
        if self.reference is not None:
            line = self.reference.readline()
            require(bool(line), "paired reference trace ended early")
            compare_step(row, json.loads(line))

    def after_update(self):
        row = self.pending
        self.handle.write(canonical(row) + "\n")
        self.steps += 1
        self.epoch_steps += 1
        self.clean_total += len(row["clean_indices"])
        self.wm_total += len(row["watermark_refs"])
        self.epoch_indices.extend(row["clean_indices"])
        self.epoch_wm.extend(row["watermark_refs"])
        for identity, index, position in row["watermark_refs"]:
            require(index // 200 == position, "watermark position/index mismatch")
            self.coverage[identity][index] += 1
        self.pending = None

    def finish_epoch(self):
        require(self.epoch_steps == 500 and sorted(self.epoch_indices) == list(range(50000)), "clean epoch is not a full permutation")
        require(self.epoch_wm == [list(r) for r in self.schedule] and len(self.epoch_wm) == 1000, "watermark epoch incomplete")
        self.handle.flush()
        return {"epoch": self.epoch, "optimizer_steps": self.epoch_steps,
                "clean_order_sha256": object_sha(self.epoch_indices), "watermark_order_sha256": object_sha(self.epoch_wm)}

    def finish(self):
        require((self.steps, self.clean_total, self.wm_total) == (60000, 6000000, 120000), "actual branch budget mismatch")
        if self.reference is not None:
            require(not self.reference.readline(), "paired reference has extra steps")
        return dict(optimizer_steps=self.steps, clean_presentations=self.clean_total, wm_presentations=self.wm_total)


def complete_directory(root, marker, details=None):
    files = {p.relative_to(root).as_posix(): file_sha(p) for p in sorted(root.rglob("*")) if p.is_file()}
    write_json(root / marker, {"passed": True, "files": files, **(details or {})})


def verify_completion(root, marker):
    report = read_json(root / marker)
    require(report.get("passed") is True, "incomplete artifact: " + str(root))
    for name, expected in report["files"].items():
        require(file_sha(root / name) == expected, "completed output changed: " + name)
    return report


def coverage_metrics(rows):
    result = {}
    for name, selected in (("all_pool", rows), ("presented_at_least_once", [r for r in rows if r["presentation_count"] > 0]),
                           ("never_presented", [r for r in rows if r["presentation_count"] == 0])):
        result[name] = {"count": len(selected), "accuracy": sum(r["correct"] for r in selected) / len(selected) if selected else None}
    return result
