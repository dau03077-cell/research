"""Create a compact text summary for a codeword experiment.

The script parses supplied metadata/results only.  It never loads a checkpoint
as a model, reads trigger images, or starts training.  Existing summaries are
rejected to keep historical reports immutable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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
            if key in keys and isinstance(item, (str, int, float)):
                found.append(str(item))
            found.extend(_find_values(item, keys))
    elif isinstance(value, list):
        for item in value:
            found.extend(_find_values(item, keys))
    return found


def _read_optional_metadata(path: Path) -> Mapping[str, Any]:
    """Read JSON metadata when available; never deserialize a checkpoint model."""
    try:
        data = _read_json(path)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        return {}
    return data if isinstance(data, Mapping) else {}


def _resolve_contract_value(
    name: str,
    source_values: Mapping[str, list[Any]],
    cli_value: Any,
    normalizer,
) -> tuple[Any, str]:
    """Resolve checkpoint/ledger metadata over an optional CLI assertion."""
    normalized_sources: dict[str, list[Any]] = {}
    for source, values in source_values.items():
        normalized = [normalizer(value) for value in values]
        if len(set(normalized)) > 1:
            raise ValueError("conflicting %s values within %s metadata" % (name, source))
        if normalized:
            normalized_sources[source] = normalized
    recorded = {value for values in normalized_sources.values() for value in values}
    if len(recorded) > 1:
        raise ValueError("metadata conflicts for %s" % name)
    cli = normalizer(cli_value) if cli_value is not None else None
    if recorded and cli is not None and next(iter(recorded)) != cli:
        raise ValueError("CLI %s conflicts with recorded metadata" % name)
    if recorded:
        value = next(iter(recorded))
        source = ",".join(source for source in ("checkpoint", "ledger", "evaluation")
                            if source in normalized_sources)
        return value, source
    if cli is None:
        raise ValueError("%s is missing from evaluation/metadata; pass --%s" % (
            name, name.replace("_", "-")))
    return cli, "cli_assertion"


def _resolve_training_contract(
    stages: list[dict[str, Any]],
    wm_budget: int | None,
    replay_mode: str | None,
) -> dict[str, Any]:
    source_values: dict[str, dict[str, list[Any]]] = {
        "wm_budget": {"checkpoint": [], "ledger": [], "evaluation": []},
        "replay_mode": {"checkpoint": [], "ledger": [], "evaluation": []},
    }
    for item in stages:
        for source, key in (("checkpoint", "checkpoint"), ("ledger", "ledger"),
                            ("evaluation", "evaluation")):
            metadata = _read_optional_metadata(item[key])
            source_values["wm_budget"][source].extend(
                _find_values(metadata, {"wm_budget", "wm_budget_per_epoch"})
            )
            source_values["replay_mode"][source].extend(
                _find_values(metadata, {"replay_mode"})
            )

    def normalize_budget(value: Any) -> int:
        parsed = int(value)
        if parsed <= 0:
            raise ValueError("wm_budget must be a positive integer")
        return parsed

    def normalize_replay(value: Any) -> str:
        parsed = str(value)
        if parsed not in ("none", "uniform"):
            raise ValueError("replay_mode must be 'none' or 'uniform'")
        return parsed

    budget, budget_source = _resolve_contract_value(
        "wm_budget", source_values["wm_budget"], wm_budget, normalize_budget
    )
    mode, mode_source = _resolve_contract_value(
        "replay_mode", source_values["replay_mode"], replay_mode, normalize_replay
    )
    return {
        "wm_budget": budget,
        "wm_budget_source": budget_source,
        "replay_mode": mode,
        "replay_mode_source": mode_source,
    }


def _stage_result(stage: int, evaluation_path: Path) -> dict[str, Any]:
    data = _read_json(evaluation_path)
    candidates = []
    for row in data.get("candidate_results", []):
        wsr = row.get("symbol_accuracy")
        if wsr is None:
            wsr = row.get("query_wsr", row.get("query_codeword_wsr", row.get("wsr")))
        candidates.append({
            "identity": row.get("identity"),
            "stage": row.get("stage", stage),
            "symbol_accuracy": wsr,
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
        "replay_mode": data.get("replay_mode"),
        "replay_used": data.get("replay_used"),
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
    replay_mode: str | None = None,
    epochs_per_stage: int | None = None,
    learning_rate: float | None = None,
    seed: int | None = None,
    train_mode: str | None = None,
) -> dict[str, Any]:
    """Build an immutable archive and return its provenance object."""
    if not experiment_id or Path(experiment_id).name != experiment_id:
        raise ValueError("experiment-id must be a simple directory-safe name")
    required = {
        "epochs_per_stage": epochs_per_stage,
        "learning_rate": learning_rate,
        "seed": seed,
        "train_mode": train_mode,
        "samples_per_position": samples_per_position,
    }
    missing = [name.replace("_", "-") for name, value in required.items()
               if value is None or (isinstance(value, str) and not value.strip())]
    if missing:
        raise ValueError("missing required archive parameter(s): %s" % ", ".join(missing))
    if int(epochs_per_stage) <= 0 or float(learning_rate) <= 0 or int(samples_per_position) <= 0:
        raise ValueError("epochs-per-stage, learning-rate, and samples-per-position must be positive")
    root = Path(output_root).resolve()
    summary_txt_path = root / (experiment_id + "_summary.txt")
    if summary_txt_path.exists():
        raise FileExistsError("refusing to overwrite existing summary: %s" % summary_txt_path)
    manifest = Path(manifest_path).resolve()
    m0 = Path(m0_checkpoint).resolve()
    stages = _parse_stage_specs(stage_specs)
    _validate_inputs(manifest, m0, stages)

    manifest_data = _read_json(manifest)
    stage_results = [_stage_result(item["stage"], item["evaluation"]) for item in stages]
    contract = _resolve_training_contract(stages, wm_budget, replay_mode)
    for row in stage_results:
        if row.get("replay_mode") not in (None, contract["replay_mode"]):
            raise ValueError("evaluation replay_mode conflicts with archive contract")
        if row.get("wm_budget") is not None and int(row["wm_budget"]) != contract["wm_budget"]:
            raise ValueError("evaluation wm_budget conflicts with archive contract")
    all_metadata = [manifest_data]
    for item in stages:
        for key in ("ledger", "evaluation"):
            all_metadata.append(_read_json(item[key]))
    source_git_values = []
    for metadata in all_metadata:
        source_git_values.extend(_find_values(
            metadata, {"source_git_sha", "source_git_commit"}
        ))
    source_git_provenance = (
        "historical_recorded:" + source_git_values[0]
        if source_git_values else "retrospective_unavailable"
    )
    samples_value = int(samples_per_position)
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
    provenance = {
        "experiment_id": experiment_id,
        "archive_kind": "codeword_experiment_retrospective_archive",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_git_provenance": source_git_provenance,
        "manifest": str(manifest),
        "manifest_sha256": sha256_file(manifest),
        "m0_checkpoint": str(m0),
        "wm_budget": contract["wm_budget"],
        "wm_budget_source": contract["wm_budget_source"],
        "replay_mode": contract["replay_mode"],
        "replay_mode_source": contract["replay_mode_source"],
        "inputs": files,
        "configuration": {
            "dataset": dataset,
            "architecture": architecture,
            "q": q,
            "length": length,
            "samples_per_position": samples_value,
            "epochs_per_stage": epochs_per_stage,
            "learning_rate": learning_rate,
            "seed": seed,
            "train_mode": train_mode,
            "wm_budget": contract["wm_budget"],
            "wm_budget_source": contract["wm_budget_source"],
            "replay_mode": contract["replay_mode"],
            "replay_mode_source": contract["replay_mode_source"],
            "stage_count": len(stage_results),
        },
        "stage_results": stage_results,
        "decoy_limit": {
            "maximum_decoys_observed": max((row["decoy_count"] for row in stage_results), default=0),
            "pilot_diagnostic_only": max((row["decoy_count"] for row in stage_results), default=0) <= 20,
        },
    }
    summary = _render_summary_v3(provenance)
    root.mkdir(parents=True, exist_ok=True)
    summary_txt_path.write_text(summary, encoding="utf-8")
    return {"root": str(root), "summary": str(summary_txt_path),
            "summary_txt": str(summary_txt_path), "provenance_data": provenance}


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


def _render_summary_v2(provenance: Mapping[str, Any]) -> str:
    config = provenance["configuration"]
    rows = provenance["stage_results"]
    method = ("Sequential codeword / no-replay"
              if provenance["replay_mode"] == "none" else "Uniform replay")
    lines = [
        "# Codeword experiment archive: %s" % provenance["experiment_id"], "",
        "## \u4e2d\u6587\u5b9e\u9a8c\u5f52\u6863",
        "\u672c\u62a5\u544a\u4ec5\u6839\u636e\u63d0\u4f9b\u7684 checkpoint/ledger/evaluation \u5143\u6570\u636e\u751f\u6210\uff0c\u4e0d\u4ee3\u8868\u672a\u8bb0\u5f55\u7684\u6e90\u7801\u7248\u672c\u3002",
        "\u7edf\u4e00\u8bad\u7ec3\u9884\u7b97\uff1aB=%s\uff08\u6765\u6e90=%s\uff09\uff1breplay_mode=%s\uff08\u6765\u6e90=%s\uff09\u3002" % (
            provenance["wm_budget"], provenance["wm_budget_source"],
            provenance["replay_mode"], provenance["replay_mode_source"]), "",
        "## Experiment purpose",
        "Evaluate cumulative codeword recovery, forgetting, and clean accuracy.",
        "", "## Method and configuration", "- Method: %s" % method,
        "- Dataset/architecture: %s / %s" % (config["dataset"], config["architecture"]),
        "- T=%s, q=%s, L=%s, B=%s (source=%s), replay_mode=%s (source=%s), samples-per-position=%s" % (
            config["stage_count"], config["q"], config["length"],
            provenance["wm_budget"], provenance["wm_budget_source"],
            provenance["replay_mode"], provenance["replay_mode_source"],
            config["samples_per_position"]), "",
        "## Stage results",
        "| stage | identity observations (symbol accuracy / Hamming) | exact | valid | chain | clean M0 -> Mt (delta pp) |",
        "|---:|---|---|---|---|---|",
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
        lines.append("| %s | %s | %s | %s | %s | %s -> %s (%s) |" % (
            row["stage"], observations, exact, valid, row["chain_status"],
            row["clean_accuracy_m0"], row["clean_accuracy_mt"],
            row["clean_accuracy_delta"]))
    lines.extend(["", "## Clean curve", "| stage | M0 | Mt | delta (pp) |", "|---:|---:|---:|---:|"])
    for row in rows:
        lines.append("| %s | %s | %s | %s |" % (
            row["stage"], row["clean_accuracy_m0"], row["clean_accuracy_mt"],
            row["clean_accuracy_delta"]))
    lines.extend(["", "## Prefix and decoy limits",
                  "- Ordered prefix claims use chain_status and complete_prefix_recovery_rate."])
    if "noreplay" in provenance["experiment_id"].lower():
        lines.append("- Sequential no-replay is a catastrophic-forgetting baseline.")
        for row in rows:
            exact_ids = [item["identity"] for item in row["candidates"] if item.get("exact_codeword_match")]
            forgotten = [item["identity"] for item in row["candidates"]
                         if not item.get("exact_codeword_match") and item.get("identity") != row.get("current_identity")]
            lines.append("- stage %s: exact=%s; forgotten=%s; chain=%s." % (
                row["stage"], ", ".join(exact_ids) or "none",
                ", ".join(forgotten) or "none", row["chain_status"]))
    max_decoys = provenance["decoy_limit"]["maximum_decoys_observed"]
    lines.append("- Decoys observed: %d; %s. Do not interpret this as final FPR." % (
        max_decoys, "pilot diagnostic only" if max_decoys <= 20 else "recorded sample"))
    lines.extend(["", "## Conclusions and boundaries",
                  "- Claimable: hashes and metrics recorded by the supplied inputs.",
                  "- Not claimable: exact historical source reproduction without a recorded Git SHA.",
                  "- source_git_provenance: `%s`" % provenance["source_git_provenance"],
                  "", "## Inputs and SHA-256", "| role | path | sha256 |", "|---|---|---|"])
    for item in provenance["inputs"]:
        lines.append("| %s | `%s` | `%s` |" % (item["role"], item["path"], item["sha256"]))
    return "\n".join(lines) + "\n"


def _render_summary_v3(provenance: Mapping[str, Any]) -> str:
    """Render the deliberately small, human-readable archive report."""
    config = provenance["configuration"]
    rows = provenance["stage_results"]
    replay_mode = provenance["replay_mode"]
    method = ("Sequential codeword / no-replay"
              if replay_mode == "none" else "Uniform replay")

    def shown(value: Any) -> str:
        return "-" if value is None else str(value)

    def pct(value: Any) -> str:
        return "-" if value is None else "%.2f%%" % (float(value) * 100.0)

    def clean_pct(value: Any) -> str:
        return "-" if value is None else "%.2f%%" % float(value)

    lines = [
        "Experiment: %s" % provenance["experiment_id"],
        "Method: %s" % method,
        "Dataset: %s" % config["dataset"],
        "Model: %s" % config["architecture"],
        "Stages: %s" % config["stage_count"],
        "Epochs per stage: %s" % shown(config.get("epochs_per_stage")),
        "Learning rate: %s" % shown(config.get("learning_rate")),
        "Watermark budget: %s" % shown(provenance["wm_budget"]),
        "Train mode: %s" % shown(config.get("train_mode")),
        "Seed: %s" % shown(config.get("seed")),
        "",
        "Clean Accuracy:",
        "M0: %s" % clean_pct(rows[0].get("clean_accuracy_m0") if rows else None),
    ]
    for row in rows:
        delta = row.get("clean_accuracy_delta")
        delta_text = "" if delta is None else " (%+.2f pp)" % float(delta)
        lines.append("Stage %s: %s%s" % (
            row["stage"], clean_pct(row.get("clean_accuracy_mt")), delta_text))
    lines.extend([
        "",
        "Query Codeword WSR:",
    ])
    for row in rows:
        values = "; ".join(
            "%s=%s" % (shown(item.get("identity")), pct(item.get("symbol_accuracy")))
            for item in row["candidates"]
        ) or "-"
        lines.append("Stage %s: %s" % (row["stage"], values))

    lines.extend(["", "Prefix Match:"])
    for row in rows:
        # The legal prefix is reconstructed from candidate metadata, never from
        # the evaluation's convenience ``current_identity`` field.
        candidates = list(row["candidates"])
        prefix = sorted(
            (item for item in candidates
             if int(item.get("stage", row["stage"])) <= int(row["stage"])),
            key=lambda item: int(item.get("stage", row["stage"])),
        )
        if not prefix:
            prefix = sorted(candidates, key=lambda item: str(item.get("identity")))
        current_item = prefix[-1]
        current = shown(current_item.get("identity"))
        prior_items = prefix[:-1]
        forgotten = [shown(item.get("identity")) for item in prior_items
                     if item.get("exact_codeword_match") is not True]
        chain_status = str(row.get("chain_status") or "").lower()
        complete_prefix = row.get("complete_prefix_recovery_rate")
        accepted_chain = chain_status in {"accepted", "complete", "ordered_recovery"}
        accepted_prefix = complete_prefix is None or float(complete_prefix) >= 1.0
        current_recovered = (
            current_item.get("exact_codeword_match") is True
            and current_item.get("valid_attribution") is True
        )
        if accepted_chain and accepted_prefix and current_recovered and not forgotten:
            detail = "Accepted, %s recovered" % current
        else:
            if forgotten:
                forgotten_text = " and ".join(forgotten)
                detail = "Rejected, %s forgotten; %s recovered" % (forgotten_text, current)
            else:
                detail = "Rejected, %s rejected" % current
        lines.append("Stage %s: %s" % (row["stage"], detail))

    max_decoys = provenance["decoy_limit"]["maximum_decoys_observed"]
    final_row = rows[-1] if rows else {}
    lines.extend(["", "Decoy Diagnostic: %s distance acceptance; %s valid attribution; %s decoys" % (
        pct(final_row.get("decoy_fpr")),
        pct(final_row.get("decoy_valid_attribution_rate")),
        max_decoys),
                  "Pilot diagnostic only; not final FPR"])
    conclusion = ("No-replay baseline shows sequential codeword forgetting."
                  if replay_mode == "none" else
                  "Evaluation metrics are archived for the supplied stages.")
    status = "diagnostic baseline" if replay_mode == "none" else "archived experiment"
    lines.extend(["", "Conclusion: " + conclusion, "Status: " + status,
                  "Code provenance: " + ("Retrospective unavailable"
                                          if provenance["source_git_provenance"] == "retrospective_unavailable"
                                          else provenance["source_git_provenance"])])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Archive codeword experiment metadata without training")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--m0-checkpoint", required=True)
    parser.add_argument("--stage", action="append", nargs=5, metavar=("STAGE", "CHECKPOINT", "LOG", "LEDGER", "EVALUATION"), required=True)
    parser.add_argument("--output-root", default="artifacts")
    parser.add_argument("--samples-per-position", type=int, required=True)
    parser.add_argument("--epochs-per-stage", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--train-mode", required=True)
    parser.add_argument("--dataset", default="CIFAR-10")
    parser.add_argument("--architecture", default="ResNet18")
    parser.add_argument("--wm-budget", type=int,
                        help="explicit positive budget assertion when metadata is absent")
    parser.add_argument("--replay-mode", choices=["none", "uniform"],
                        help="explicit replay assertion when metadata is absent")
    args = parser.parse_args()
    result = build_archive(
        args.experiment_id, args.manifest, args.m0_checkpoint, args.stage,
        output_root=args.output_root, samples_per_position=args.samples_per_position,
        dataset=args.dataset, architecture=args.architecture,
        wm_budget=args.wm_budget, replay_mode=args.replay_mode,
        epochs_per_stage=args.epochs_per_stage, learning_rate=args.learning_rate,
        seed=args.seed, train_mode=args.train_mode,
    )
    print("Archive -> %s" % result["root"])


if __name__ == "__main__":
    main()
