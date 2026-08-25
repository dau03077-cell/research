"""Create a read-only provenance archive for a codeword experiment.

The script hashes and parses supplied metadata/results only.  It never loads a
checkpoint as a model, reads trigger images, or starts training.  Existing
artifact roots are rejected to make historical archives immutable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        if not rows:
            raise ValueError("JSON/JSONL input is empty: %s" % path)
        return rows[-1]


def _find_values(value: Any, keys: set[str]) -> list[str]:
    found: list[str] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key in keys and isinstance(item, (str, int)):
                found.append(str(item))
            found.extend(_find_values(item, keys))
    elif isinstance(value, list):
        for item in value:
            found.extend(_find_values(item, keys))
    return found


def _stage_result(stage: int, evaluation_path: Path) -> dict[str, Any]:
    data = _read_json(evaluation_path)
    candidates = []
    for row in data.get("candidate_results", []):
        candidates.append({
            "identity": row.get("identity"),
            "stage": row.get("stage", stage),
            "symbol_accuracy": row.get("symbol_accuracy"),
            "hamming_distance": row.get("hamming_distance"),
            "exact_codeword_match": row.get("exact_codeword_match"),
            "valid_attribution": row.get("valid_attribution"),
            "commitment_match": row.get("commitment_match"),
        })
    return {
        "stage": int(data.get("stage", stage)),
        "protocol": data.get("protocol"),
        "q": data.get("q"),
        "length": data.get("length"),
        "num_stages": data.get("num_stages"),
        "current_identity": data.get("current_identity"),
        "candidates": candidates,
        "chain_status": data.get("chain_status"),
        "complete_prefix_recovery_rate": data.get("complete_prefix_recovery_rate"),
        "clean_accuracy_m0": data.get("clean_accuracy_m0"),
        "clean_accuracy_mt": data.get("clean_accuracy_mt"),
        "clean_accuracy_delta": data.get("clean_accuracy_delta"),
        "decoy_count": len(data.get("mt_decoy_results", [])),
        "decoy_fpr": data.get("decoy_fpr"),
        "decoy_valid_attribution_rate": data.get("decoy_valid_attribution_rate"),
        "replay_mode": data.get("replay_mode", "none"),
        "replay_used": data.get("replay_used", False),
        "active_identity_prefix": data.get("active_identity_prefix"),
        "wm_budget": data.get("wm_budget", data.get("wm_budget_per_epoch")),
    }


def _parse_stage_specs(values: Iterable[list[str]]) -> list[dict[str, Any]]:
    specs = []
    for value in values:
        if len(value) != 5:
            raise ValueError("each --stage requires: STAGE CHECKPOINT LOG LEDGER EVALUATION")
        stage = int(value[0])
        paths = [Path(item).resolve() for item in value[1:]]
        specs.append({
            "stage": stage,
            "checkpoint": paths[0],
            "log": paths[1],
            "ledger": paths[2],
            "evaluation": paths[3],
        })
    if not specs:
        raise ValueError("at least one --stage input is required")
    if len({item["stage"] for item in specs}) != len(specs):
        raise ValueError("duplicate stage input")
    return sorted(specs, key=lambda item: item["stage"])


def _validate_inputs(manifest: Path, m0_checkpoint: Path, stages: list[dict[str, Any]]) -> None:
    paths = [manifest, m0_checkpoint]
    for item in stages:
        paths.extend(item[key] for key in ("checkpoint", "log", "ledger", "evaluation"))
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing archive input(s): %s" % ", ".join(missing))


def build_archive(
    experiment_id: str,
    manifest_path: str,
    m0_checkpoint: str,
    stage_specs: Iterable[list[str]],
    output_root: str = "artifacts",
    samples_per_position: int | None = None,
    dataset: str = "CIFAR-10",
    architecture: str = "ResNet18",
    wm_budget: int | None = None,
) -> dict[str, Any]:
    """Build an immutable archive and return its provenance object."""
    if not experiment_id or Path(experiment_id).name != experiment_id:
        raise ValueError("experiment-id must be a simple directory-safe name")
    root = Path(output_root).resolve() / (experiment_id + "_artifacts")
    if root.exists():
        raise FileExistsError("refusing to overwrite existing artifact root: %s" % root)
    manifest = Path(manifest_path).resolve()
    m0 = Path(m0_checkpoint).resolve()
    stages = _parse_stage_specs(stage_specs)
    _validate_inputs(manifest, m0, stages)

    manifest_data = _read_json(manifest)
    stage_results = [_stage_result(item["stage"], item["evaluation"]) for item in stages]
    all_metadata = [manifest_data]
    for item in stages:
        for key in ("ledger", "evaluation"):
            all_metadata.append(_read_json(item[key]))
    source_git_values = []
    for metadata in all_metadata:
        source_git_values.extend(_find_values(
            metadata, {"source_git_sha", "source_git_commit", "git_sha", "git_commit"}
        ))
    source_git_provenance = (
        "historical_recorded:" + source_git_values[0]
        if source_git_values else "retrospective_unavailable"
    )
    files = [{
        "role": "manifest",
        "path": str(manifest),
        "sha256": sha256_file(manifest),
    }, {
        "role": "m0_checkpoint",
        "path": str(m0),
        "sha256": sha256_file(m0),
    }]
    for item in stages:
        for role in ("checkpoint", "log", "ledger", "evaluation"):
            path = item[role]
            files.append({"role": "stage_%d_%s" % (item["stage"], role),
                          "path": str(path), "sha256": sha256_file(path)})

    first = stage_results[0]
    q = first.get("q") or manifest_data.get("q")
    length = first.get("length") or manifest_data.get("length")
    inferred_budget = next((row.get("wm_budget") for row in stage_results
                            if row.get("wm_budget") is not None), None)
    provenance = {
        "experiment_id": experiment_id,
        "archive_kind": "codeword_experiment_retrospective_archive",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_git_provenance": source_git_provenance,
        "manifest": str(manifest),
        "manifest_sha256": sha256_file(manifest),
        "m0_checkpoint": str(m0),
        "inputs": files,
        "configuration": {
            "dataset": dataset,
            "architecture": architecture,
            "q": q,
            "length": length,
            "samples_per_position": samples_per_position,
            "wm_budget": wm_budget if wm_budget is not None else inferred_budget,
            "stage_count": len(stage_results),
        },
        "stage_results": stage_results,
        "decoy_limit": {
            "maximum_decoys_observed": max((row["decoy_count"] for row in stage_results), default=0),
            "pilot_diagnostic_only": max((row["decoy_count"] for row in stage_results), default=0) <= 20,
        },
    }
    summary = _render_summary(provenance)
    results_dir = root / "results"
    results_dir.mkdir(parents=True)
    summary_path = results_dir / (experiment_id + "_summary.md")
    provenance_path = results_dir / (experiment_id + "_provenance.json")
    summary_path.write_text(summary, encoding="utf-8")
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n",
                               encoding="utf-8")
    return {"root": str(root), "summary": str(summary_path),
            "provenance": str(provenance_path), "provenance_data": provenance}


def _render_summary(provenance: Mapping[str, Any]) -> str:
    config = provenance["configuration"]
    rows = provenance["stage_results"]
    lines = [
        "# Codeword 实验归档：%s" % provenance["experiment_id"], "",
        "## 实验目的", "评估累积 codeword 水印的有序身份恢复、遗忘行为和 clean accuracy 变化。",
        "", "## 方法与配置",
        "- 方法：Sequential codeword（由输入 evaluation 的 replay_mode 决定）",
        "- 数据集/架构：%s / %s" % (config["dataset"], config["architecture"]),
        "- T=%s，q=%s，L=%s，B=%s，samples-per-position=%s" % (
            config["stage_count"], config["q"], config["length"],
            config["wm_budget"], config["samples_per_position"]), "",
        "## 分阶段结果",
        "| stage | identity observations | symbol accuracy / Hamming | exact | valid | chain | clean M0 -> Mt (delta pp) |",
        "|---:|---|---|---|---|---|---|",
    ]
    for row in rows:
        observations = "; ".join(
            "%s %.3f / %s" % (item["identity"], item["symbol_accuracy"], item["hamming_distance"])
            for item in row["candidates"]
        ) or "none"
        exact = ", ".join("%s=%s" % (item["identity"], item["exact_codeword_match"])
                           for item in row["candidates"]) or "none"
        valid = ", ".join("%s=%s" % (item["identity"], item["valid_attribution"])
                          for item in row["candidates"]) or "none"
        delta = row["clean_accuracy_delta"]
        lines.append("| %s | %s | %s | %s | %s | %s | %s -> %s (%s) |" % (
            row["stage"], observations, observations, exact, valid,
            row["chain_status"], row["clean_accuracy_m0"], row["clean_accuracy_mt"], delta))
    lines.extend([
        "", "## Clean 曲线", "| stage | M0 | Mt | delta (pp) |", "|---:|---:|---:|---:|",
    ])
    for row in rows:
        lines.append("| %s | %s | %s | %s |" % (
            row["stage"], row["clean_accuracy_m0"], row["clean_accuracy_mt"],
            row["clean_accuracy_delta"]))
    lines.extend(["", "## 前缀与 decoy", "- 完整前缀判定以 chain_status 和 complete_prefix_recovery_rate 为准。"])
    if "noreplay" in provenance["experiment_id"].lower():
        lines.append("- 本归档为 Sequential no-replay 灾难性遗忘基线：各阶段仅当前身份 exact，前序身份遗忘时 chain 应拒绝。")
        for row in rows:
            exact_ids = [item["identity"] for item in row["candidates"]
                         if item.get("exact_codeword_match")]
            forgotten = [item["identity"] for item in row["candidates"]
                         if not item.get("exact_codeword_match") and item.get("identity") != row.get("current_identity")]
            lines.append(
                "- stage %s：exact=%s；遗忘=%s；chain=%s。" % (
                    row["stage"], ", ".join(exact_ids) or "none",
                    ", ".join(forgotten) or "none", row["chain_status"]
                )
            )
    max_decoys = provenance["decoy_limit"]["maximum_decoys_observed"]
    lines.append("- decoy：观察到 %d 个；%s。不得将 pilot diagnostic 解读为最终 FPR。" % (
        max_decoys, "仅为 pilot diagnostic" if max_decoys <= 20 else "可作为正式样本量记录"))
    lines.extend([
        "", "## 结论与边界",
        "- 可主张：本归档输入文件的哈希、各阶段 evaluation 中记录的黑盒指标和 clean 曲线。",
        "- 不可主张：未记录 source Git SHA 时的精确源码复现；20 个 decoy 下的最终拒识能力。",
        "- source_git_provenance：`%s`" % provenance["source_git_provenance"],
        "", "## 输入路径与 SHA-256", "| role | path | sha256 |", "|---|---|---|",
    ])
    for item in provenance["inputs"]:
        lines.append("| %s | `%s` | `%s` |" % (item["role"], item["path"], item["sha256"]))
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Archive codeword experiment metadata without training")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--m0-checkpoint", required=True)
    parser.add_argument("--stage", action="append", nargs=5, metavar=("STAGE", "CHECKPOINT", "LOG", "LEDGER", "EVALUATION"), required=True)
    parser.add_argument("--output-root", default="artifacts")
    parser.add_argument("--samples-per-position", type=int)
    parser.add_argument("--dataset", default="CIFAR-10")
    parser.add_argument("--architecture", default="ResNet18")
    parser.add_argument("--wm-budget", type=int)
    args = parser.parse_args()
    result = build_archive(
        args.experiment_id, args.manifest, args.m0_checkpoint, args.stage,
        args.output_root, args.samples_per_position, args.dataset,
        args.architecture, args.wm_budget,
    )
    print("Archive -> %s" % result["root"])


if __name__ == "__main__":
    main()
