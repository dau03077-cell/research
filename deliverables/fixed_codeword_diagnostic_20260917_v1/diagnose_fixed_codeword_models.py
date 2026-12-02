"""Fixed stage-2/3 train/query diagnostics. No optimizer, gradients or image generation."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys

EXPERIMENT = "codeword_k3_s314159_uniform_margin_development_e120_20260917_v1"
CHECKPOINT_SHA256 = {
    2: "96550c7d3ee823d926ea907a9b82eb3c26f025b6d4c1ceca62f8dd5d5d13c905",
    3: "ec04cfbaf3667afb3ba361e9c53582795027b9d420652dfde5c164624ad58842",
}
MANIFEST_SHA256 = "61f044d619ab9d7d3e5d420a17d19170abd4beda06bb6e1ae5acfc6dc72ff200"
FOCUS = {("id_0", 5), ("id_0", 11), ("id_1", 13), ("id_1", 8)}
HISTORICAL_DEPENDENCIES = (
    "helpers/__init__.py", "helpers/utils.py", "helpers/ImageFolderCustomClass.py",
    "helpers/codeword_loader.py", "helpers/codeword_protocol.py", "models/__init__.py", "models/resnet.py",
)
LIMITS = {
    "train_preprocessing": "deterministic evaluation preprocessing; not accuracy under training-time conditions/augmentation",
    "query_status": "previously used development diagnostic set; not untouched final test",
    "logit_gaps": "raw score differences, not probabilities or calibrated confidence",
    "causality": "descriptive paired evidence only; no gradient conflict or causal claim",
    "cryptographic_binding": "unverified; byte hashes and label/marker checks do not verify ownership",
    "generation_rule_scope": "position marker and target-symbol RGB rule only; random background/seed rule and original generator execution revision unverified",
    "excluded": ["training", "parameter updates", "gradient diagnostics", "M0 inference", "decoy data", "ordinary classification", "region isolation"],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest_bytes(data, algorithm="sha256"):
    return hashlib.new(algorithm, data).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")


def one_path(paths, label):
    paths = list(paths)
    require(len(paths) == 1, "%s must have exactly one path; found %d: %s" % (label, len(paths), paths))
    return paths[0]


def locate_experiment(project, explicit=None):
    if explicit is not None:
        result = Path(explicit).resolve()
        require(result.is_dir(), "explicit experiment directory missing: " + str(result))
        return result
    return one_path([p for p in (project / "runs" / EXPERIMENT, project / EXPERIMENT) if p.is_dir()],
                    "experiment directory (supply --experiment-root explicitly if ambiguous)").resolve()


def contained(root, relative):
    relative = str(relative).replace("\\", "/")
    require(not relative.startswith("/") and ":" not in relative and ".." not in relative.split("/"),
            "unsafe relative manifest path: " + relative)
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()), "manifest path escapes split")
    return path


def reserve_output(path, protected):
    path = Path(path).resolve()
    for root in protected:
        root = Path(root).resolve()
        require(not path.is_relative_to(root) and not root.is_relative_to(path),
                "output overlaps protected source/data/experiment: " + str(root))
    path.mkdir(parents=True, exist_ok=False)
    return path


def load_protocol():
    # Standard-library protocol only; avoids helpers package's eager torch imports.
    name = "_diagnostic_codeword_protocol"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / "helpers/codeword_protocol.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def verify_bundle():
    root = Path(__file__).resolve().parent
    path = root / "DIAGNOSTIC_BUNDLE.json"
    record = read_json(path)
    for name, expected in record["file_sha256"].items():
        require(file_sha(contained(root, name)) == expected, "diagnostic source changed: " + name)
    return {"version": record["version"], "bundle_sha256": file_sha(path), "file_sha256": record["file_sha256"]}


def marker_evidence(pixel, position, target):
    """Inspect already decoded pixels, without rendering/generating a reference image.

    Geometry matches the archived _image_for implementation at size=32.
    Pixel is a read-only (x,y)->RGB accessor. Background is deliberately not regenerated.
    """
    require(0 <= position < 16 and 0 <= target < 10, "invalid position/target")
    x0 = 2 + position * 28 // 16
    x1 = max(x0, min(29, 2 + (position + 1) * 28 // 16 - 1))
    colour = lambda s: (s * 53 % 256, (s * 97 + 47) % 256, (s * 151 + 89) % 256)
    top = [(x, y) for x in range(x0, x1 + 1) for y in range(2, 7)]
    border = [(x, y) for x in range(x0, x1 + 1) for y in range(26, 31)
              if x in (x0, x1) or y in (26, 30)]
    matches = [s for s in range(10) if all(tuple(pixel(x, y)) == colour(s) for x, y in top)]
    correct_top = sum(tuple(pixel(x, y)) == colour(target) for x, y in top)
    correct_border = sum(tuple(pixel(x, y)) == (255, 255, 255) for x, y in border)
    return {"top_pixels_checked": len(top), "top_pixels_matching_target": correct_top,
            "position_marker_pixels_checked": len(border), "position_marker_pixels_matching": correct_border,
            "decoded_marker_symbol": matches[0] if len(matches) == 1 else None,
            "target_marker_consistent": matches == [target],
            "position_marker_consistent": correct_border == len(border)}


def identity_layout(split_root, entry, detail, loaded_items):
    """Compare actual loader order/labels, exact filename positions and manifest order."""
    identity_root = contained(split_root, entry["directory"])
    require(entry["directory"] == entry["identity"], "identity directory binding mismatch")
    labels_path = identity_root / "labels.txt"
    labels = [int(token) for token in labels_path.read_text(encoding="utf-8").split()]
    require(len(labels) == 3200, "expected exactly 3200 integer labels")
    require(detail["identity"] == entry["identity"] and detail["directory"] == entry["directory"],
            "manifest dataset identity/directory mismatch")
    records = detail["image_records"]
    require(detail["images"] == detail["labels"] == len(records) == len(loaded_items) == 3200,
            "manifest/loader sample count mismatch")
    planned = []
    for index, (record, item) in enumerate(zip(records, loaded_items)):
        position, sample = divmod(index, 200)
        expected = (identity_root / "pics" / ("pos_%02d_sample_%03d.png" % (position, sample))).resolve()
        actual, loaded_label = item
        require(Path(actual).resolve() == contained(split_root, record["path"]) == expected,
                "loader/manifest filename order mismatch at " + str(expected))
        target = int(entry["codeword"][position])
        planned.append({"path": str(expected), "relative_path": expected.relative_to(split_root.resolve()).as_posix(),
                        "identity": entry["identity"], "position": position + 1, "sample_index": sample,
                        "target_label": target, "loaded_label": int(loaded_label), "labels_txt_label": labels[index],
                        "label_binding_consistent": int(loaded_label) == labels[index] == target,
                        "manifest_file_md5": record["file_md5"], "manifest_pixel_md5": record["pixel_md5"]})
    return planned, labels_path


def audit_data(project, manifest, loaders, Image):
    samples, splits, watched = [], {}, {}
    seen_file, seen_pixels = set(), set()
    legal = sorted((e for e in manifest["entries"] if e["kind"] == "legal"), key=lambda e: e["stage"])
    require([e["identity"] for e in legal] == ["id_0", "id_1", "id_2"] and manifest["num_stages"] == 3,
            "expected complete K=3 legal registry")
    for split in ("train", "query"):
        root = (project / "data" / ("codeword_k3_s314159_%s_v2" % split)).resolve()
        require(root.is_dir(), "missing data directory: " + str(root))
        manifest_path = root / "codeword_manifest.json"
        require(file_sha(manifest_path) == MANIFEST_SHA256, "manifest copy differs from recorded SHA256")
        watched[str(manifest_path)] = MANIFEST_SHA256
        details = manifest["datasets"][split]
        by_id = {d["identity"]: d for d in details["identities"]}
        require(len(by_id) == len(details["identities"]) == 3 and set(by_id) == {e["identity"] for e in legal},
                "manifest split identity list mismatch")
        md5s, split_rows = [], []
        for entry in legal:
            loader = loaders[(split, entry["identity"])]
            planned, labels = identity_layout(root, entry, by_id[entry["identity"]], loader.dataset.imgs)
            watched[str(labels.resolve())] = file_sha(labels)
            for row in planned:
                raw = Path(row["path"]).read_bytes()
                file_md5 = digest_bytes(raw, "md5")
                with Image.open(io.BytesIO(raw)) as image:
                    image.load()
                    require(image.mode == "RGB" and image.size == (32, 32), "expected existing RGB 32x32 image: " + row["path"])
                    pixel_md5 = digest_bytes(image.tobytes(), "md5")
                    evidence = marker_evidence(lambda x, y: image.getpixel((x, y)), row["position"] - 1, row["target_label"])
                duplicate = file_md5 in seen_file or pixel_md5 in seen_pixels
                seen_file.add(file_md5)
                seen_pixels.add(pixel_md5)
                row.update(split=split, file_id=split + "/" + row["relative_path"],
                           file_sha256=digest_bytes(raw), file_md5=file_md5, pixel_md5=pixel_md5,
                           file_integrity_passed=file_md5 == row["manifest_file_md5"] and pixel_md5 == row["manifest_pixel_md5"] and not duplicate,
                           generation_rule_evidence=evidence)
                md5s.append(file_md5)
                split_rows.append(row)
        aggregate = digest_bytes("\n".join(md5s).encode())
        integrity = all(r["file_integrity_passed"] for r in split_rows) and aggregate == details["file_md5_sha256"] and len(md5s) == details["file_md5_count"]
        semantic = all(r["label_binding_consistent"] and r["generation_rule_evidence"]["target_marker_consistent"]
                       and r["generation_rule_evidence"]["position_marker_consistent"] for r in split_rows)
        splits[split] = {"actual_root": str(root), "manifest_recorded_root": details["root"],
                         "sample_count": len(split_rows), "file_integrity_passed": integrity,
                         "labels_and_marker_rules_passed": semantic, "file_md5_sha256": aggregate,
                         "failed_file_ids": [r["file_id"] for r in split_rows if not r["file_integrity_passed"]
                                             or not r["label_binding_consistent"] or not r["generation_rule_evidence"]["target_marker_consistent"]
                                             or not r["generation_rule_evidence"]["position_marker_consistent"]]}
        samples.extend(split_rows)
    require(len(samples) == 19200 and len({r["file_id"] for r in samples}) == 19200, "sample inventory mismatch")
    return samples, {"splits": splits, "file_integrity_passed": all(d["file_integrity_passed"] for d in splits.values()),
                     "labels_and_marker_rules_passed": all(d["labels_and_marker_rules_passed"] for d in splits.values()),
                     "random_background_seed_rule": "not_checked; no reference images generated",
                     "original_generator_execution_version": "unverified; bundled source is a rule reference, not execution attestation"}, watched


def logit_metrics(logits, target, id2_symbol):
    require(len(logits) == 10 and all(math.isfinite(v) for v in logits), "expected ten finite logits")
    require(0 <= target < 10 and 0 <= id2_symbol < 10, "invalid label")
    prediction = min(range(10), key=lambda i: (-logits[i], i))
    return {"logits": list(logits), "prediction": prediction, "correct": prediction == target,
            "target_minus_max_nontarget": logits[target] - max(v for i, v in enumerate(logits) if i != target),
            "target_minus_id2_symbol": logits[target] - logits[id2_symbol] if target != id2_symbol else None}


def pair_sample(sample, logits2, logits3, id2_symbol):
    result = {key: sample[key] for key in ("identity", "position", "split", "file_id", "relative_path", "file_sha256",
                                          "sample_index", "target_label", "loaded_label")}
    a, b = (logit_metrics(v, sample["target_label"], id2_symbol) for v in (logits2, logits3))
    result.update(stage2={**a, "active_identity": sample["identity"] != "id_2"},
                  stage3={**b, "active_identity": True}, id2_same_position_symbol=id2_symbol,
                  id2_comparison_eligible=sample["target_label"] != id2_symbol,
                  correct_to_wrong=a["correct"] and not b["correct"], wrong_to_correct=not a["correct"] and b["correct"],
                  target_gap_delta=b["target_minus_max_nontarget"] - a["target_minus_max_nontarget"],
                  id2_gap_delta=b["target_minus_id2_symbol"] - a["target_minus_id2_symbol"] if sample["target_label"] != id2_symbol else None)
    return result


def distribution(values):
    if not values:
        return None
    values = sorted(values)
    def quantile(q):
        x = (len(values) - 1) * q
        lo, hi = math.floor(x), math.ceil(x)
        return values[lo] + (values[hi] - values[lo]) * (x - lo)
    return {"count": len(values), "mean": statistics.fmean(values), "min": values[0], "max": values[-1],
            "p10": quantile(.1), "median": quantile(.5), "p90": quantile(.9),
            "fraction_le_zero": sum(v <= 0 for v in values) / len(values)}


def summarize_position(rows):
    require(bool(rows), "empty paired group")
    require(len({r["file_id"] for r in rows}) == len(rows), "duplicate paired sample")
    first = rows[0]
    require(all((r["identity"], r["position"], r["split"], r["target_label"], r["id2_same_position_symbol"]) ==
                (first["identity"], first["position"], first["split"], first["target_label"], first["id2_same_position_symbol"]) for r in rows), "mixed paired group")
    n = len(rows)
    result = {key: first[key] for key in ("identity", "position", "split", "target_label", "id2_same_position_symbol", "id2_comparison_eligible")}
    result.update(sample_count=n, stage2_identity_active=first["identity"] != "id_2")
    for stage in ("stage2", "stage3"):
        correct = sum(r[stage]["correct"] for r in rows)
        votes = Counter(r[stage]["prediction"] for r in rows)
        result[stage] = {"correct_count": correct, "image_accuracy": correct / n,
                         "prediction_votes": {str(i): votes[i] for i in range(10)},
                         "majority_symbol": min(votes, key=lambda i: (-votes[i], i)),
                         "target_gap": distribution([r[stage]["target_minus_max_nontarget"] for r in rows]),
                         "id2_gap": distribution([r[stage]["target_minus_id2_symbol"] for r in rows if r["id2_comparison_eligible"]])}
    c2w = sum(r["correct_to_wrong"] for r in rows)
    result.update(accuracy_delta_pp=100 * (result["stage3"]["image_accuracy"] - result["stage2"]["image_accuracy"]),
                  correct_to_wrong_count=c2w, correct_to_wrong_fraction_all_samples=c2w / n,
                  correct_to_wrong_fraction_stage2_correct=c2w / result["stage2"]["correct_count"] if result["stage2"]["correct_count"] else None,
                  wrong_to_correct_count=sum(r["wrong_to_correct"] for r in rows),
                  target_gap_delta=distribution([r["target_gap_delta"] for r in rows]),
                  id2_gap_delta=distribution([r["id2_gap_delta"] for r in rows if r["id2_comparison_eligible"]]))
    return result


def compare_splits(train, query):
    identity, position = train["identity"], train["position"]
    require((identity, position) == (query["identity"], query["position"]), "split comparison mismatch")
    dt, dq = train["accuracy_delta_pp"], query["accuracy_delta_pp"]
    if identity == "id_2":
        evidence = "inactive_stage2_identity_learning_diagnostic; not a retention comparison"
    elif dt < 0 and dq < 0:
        evidence = "degradation observed on both fixed train and query images; not query-only"
    elif dt >= 0 and dq < 0:
        evidence = "query accuracy declines without train accuracy decline; consistent with query generalization shortfall, not causal proof"
    elif dt < 0:
        evidence = "train accuracy declines without query accuracy decline"
    else:
        evidence = "no accuracy decline in either split; inspect continuous logit changes separately"
    return {"identity": identity, "position": position, "focus": (identity, position) in FOCUS,
            "stage2_identity_active": identity != "id_2", "target_label": train["target_label"],
            "id2_same_position_symbol": train["id2_same_position_symbol"],
            **{split + "_" + key: row[key] for split, row in (("train", train), ("query", query))
               for key in ("accuracy_delta_pp", "correct_to_wrong_fraction_all_samples")},
            **{split + "_" + stage + "_accuracy": row[stage]["image_accuracy"]
               for split, row in (("train", train), ("query", query)) for stage in ("stage2", "stage3")},
            "query_minus_train_accuracy_change_pp": dq - dt,
            "stage2_train_minus_query_accuracy_pp": 100 * (train["stage2"]["image_accuracy"] - query["stage2"]["image_accuracy"]),
            "stage3_train_minus_query_accuracy_pp": 100 * (train["stage3"]["image_accuracy"] - query["stage3"]["image_accuracy"]),
            "descriptive_evidence": evidence}


def state_sha(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update((name + str(value.dtype) + str(tuple(value.shape))).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def predict_pair(models, inputs, torch):
    outputs = {}
    with torch.inference_mode():
        original = inputs.clone()
        for stage, model in models.items():
            require(all(not module.training for module in model.modules()), "model left eval mode")
            require(all(not p.requires_grad for p in model.parameters()), "model parameters not frozen")
            logits = model(inputs)
            require(tuple(logits.shape) == (len(inputs), 10) and bool(torch.isfinite(logits).all().item()), "invalid model logits")
            require(bool(torch.equal(inputs, original)), "model changed shared input tensor")
            outputs[stage] = logits.detach().cpu().tolist()
    return outputs


def prepare_models(experiment, manifest, torch):
    models, report, watched = {}, {}, {}
    for stage in (2, 3):
        directory = experiment / ("stage%d" % stage)
        checkpoint = one_path([p for p in (directory / "checkpoint").iterdir() if p.suffix in (".t7", ".pt", ".pth")], "stage%d checkpoint" % stage)
        ledger_path = one_path((directory / "ledger").glob("*.jsonl"), "stage%d ledger" % stage)
        checkpoint_hash = file_sha(checkpoint)
        require(checkpoint_hash == CHECKPOINT_SHA256[stage], "actual checkpoint SHA256 mismatch at stage%d" % stage)
        ledger = read_json(ledger_path)
        require(ledger["checkpoint_sha256"] == checkpoint_hash and ledger["manifest_sha256"] == MANIFEST_SHA256, "ledger/checkpoint/manifest mismatch")
        historical_source = ledger["source_provenance"]["runtime_sha256"]
        for name in HISTORICAL_DEPENDENCIES:
            require(file_sha(Path(__file__).parent / name) == historical_source.get(name),
                    "runtime dependency differs from historical experiment: " + name)
        watched[str(checkpoint.resolve())], watched[str(ledger_path.resolve())] = checkpoint_hash, file_sha(ledger_path)
        metadata = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        require(isinstance(metadata, dict) and isinstance(metadata.get("net"), torch.nn.Module), "expected serialized checkpoint net")
        entry = next(e for e in manifest["entries"] if e["kind"] == "legal" and e["stage"] == stage)
        expected = {"stage": stage, "identity": "id_%d" % (stage - 1), "stage_epochs": 120,
                    "manifest_sha256": MANIFEST_SHA256, "codeword": entry["codeword"],
                    "margin_weight": .5, "margin": 1.0, "replay_mode": "uniform",
                    "active_identity_prefix": ["id_%d" % i for i in range(stage)]}
        for key, value in expected.items():
            require(metadata.get(key) == ledger.get(key) == value, "checkpoint metadata mismatch: " + key)
        require(metadata["base_checkpoint_sha256"] == ledger["base_checkpoint_sha256"], "parent metadata mismatch")
        if stage == 3:
            require(metadata["base_checkpoint_sha256"] == CHECKPOINT_SHA256[2], "stage3 does not inherit fixed stage2")
        net = metadata["net"]
        if isinstance(net, torch.nn.DataParallel):
            net = net.module
        net.eval()
        net.requires_grad_(False)
        models[stage] = net
        report[str(stage)] = {"checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": checkpoint_hash,
                              "ledger": str(ledger_path.resolve()), "state_sha256_before": state_sha(net),
                              "historical_runtime_dependencies_sha256": {n: historical_source[n] for n in HISTORICAL_DEPENDENCIES},
                              "base_checkpoint_sha256": metadata["base_checkpoint_sha256"], **expected}
    return models, report, watched


def verify_unchanged(watched):
    for path, expected in watched.items():
        require(file_sha(path) == expected, "input evidence changed during diagnostic: " + path)


def write_csv(path, rows):
    with Path(path).open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render_report(summary):
    lines = ["# Fixed-model train/query diagnostic", "", "Only stage2 and stage3; no training, parameter updates or gradient diagnostics.", "",
             "Train uses deterministic evaluation preprocessing, not training-time augmentation/conditions. Query is the already-used development diagnostic set.",
             "Logit differences are raw scores, not probabilities or calibrated confidence. Stage2 id_2 is inactive diagnostic data.", "",
             "File integrity and label/marker semantics were checked separately. Background RNG/seed and original generator execution revision remain unverified.", "",
             "## Focus positions", "", "Accuracy and correct-to-wrong values below are percentages; deltas are percentage points.", "",
             "| Identity / position (1-based) | Train S2→S3 | Query S2→S3 | Train Δ | Query Δ | C→W train / query (% all images) |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in summary["train_query_comparison"]:
        if row["focus"]:
            lines.append("| %s / %d | %.2f→%.2f | %.2f→%.2f | %+.2f | %+.2f | %.2f / %.2f |" % (
                row["identity"], row["position"], 100 * row["train_stage2_accuracy"], 100 * row["train_stage3_accuracy"],
                100 * row["query_stage2_accuracy"], 100 * row["query_stage3_accuracy"], row["train_accuracy_delta_pp"], row["query_accuracy_delta_pp"],
                100 * row["train_correct_to_wrong_fraction_all_samples"], 100 * row["query_correct_to_wrong_fraction_all_samples"]))
    lines += ["", "## Focus logit changes", "", "Mean raw logit gaps; null means the target equals the id_2 symbol and this comparison is excluded.", "",
              "| Identity / position / split | Target−max other S2→S3 | Target−id_2 symbol S2→S3 |", "|---|---:|---:|"]
    for row in summary["positions"]:
        if (row["identity"], row["position"]) in FOCUS:
            a, b = row["stage2"], row["stage3"]
            id2 = ("%.6f→%.6f" % (a["id2_gap"]["mean"], b["id2_gap"]["mean"])) if a["id2_gap"] else "null"
            lines.append("| %s / %d / %s | %.6f→%.6f | %s |" % (row["identity"], row["position"], row["split"], a["target_gap"]["mean"], b["target_gap"]["mean"], id2))
    lines += ["", "## Descriptive evidence, not causality", ""]
    lines += ["- %s position %d: %s." % (r["identity"], r["position"], r["descriptive_evidence"]) for r in summary["train_query_comparison"] if r["focus"]]
    lines += ["", "Both-split declines support insufficient retention on these fixed train images as well as query degradation. A query-only accuracy decline supports a generalization shortfall description; it does not identify the cause. Inspect the paired score changes alongside accuracy.",
             "No conclusion about gradient conflict or need for region isolation is drawn. No parameter selection is performed.", "",
              "Cryptographic ownership binding remains unverified. This is a development diagnostic, not the complete method.", "",
              "All 48 positions (both splits) are in positions.csv and summary.json; train_query_comparison.csv contains all 48 cross-split rows. Paired full logits are in samples.jsonl.",
              "Model parameters and all buffers (including BN running statistics/counters) have identical state hashes before/after; input file hashes were rechecked.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preflight", "run"), required=True)
    parser.add_argument("--project-root", default="/root/autodl-tmp/WatermarkNN")
    parser.add_argument("--experiment-root", help="explicit directory; otherwise require exactly one known project/runs or project-root candidate")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=100)
    args = parser.parse_args()
    require(args.batch_size > 0, "batch size must be positive")
    project = Path(args.project_root).resolve()
    experiment = locate_experiment(project, args.experiment_root)
    out = reserve_output(args.out, [experiment, project / "data", project / "checkpoint", Path(__file__).parent])
    try:
        provenance = verify_bundle()
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        import torchvision
        import numpy
        import PIL
        from PIL import Image
        from helpers.codeword_loader import get_codeword_loader
        require(args.device != "cuda" or torch.cuda.is_available(), "CUDA requested but unavailable; no silent CPU fallback")
        torch.manual_seed(314159)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torchvision.set_image_backend("PIL")
        manifest_path = project / "data/codeword_k3_s314159_train_v2/codeword_manifest.json"
        require(file_sha(manifest_path) == MANIFEST_SHA256, "manifest SHA256 differs from recorded experiment")
        manifest = read_json(manifest_path)
        load_protocol().validate_manifest(manifest)
        roots = [(project / "data" / ("codeword_k3_s314159_%s_v2" % s)).resolve() for s in ("train", "query")]
        require(not roots[0].is_relative_to(roots[1]) and not roots[1].is_relative_to(roots[0]), "train/query roots overlap")
        loaders = {(split, "id_%d" % i): get_codeword_loader(str(roots[j] / ("id_%d" % i)), args.batch_size)
                   for j, split in enumerate(("train", "query")) for i in range(3)}
        samples, data_report, watched = audit_data(project, manifest, loaders, Image)
        with (out / "sample_audit.jsonl").open("x", encoding="utf-8", newline="\n") as handle:
            for row in samples:
                handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        write_json(out / "data_audit.json", {**data_report, "limitations": LIMITS})
        require(data_report["file_integrity_passed"], "file integrity audit failed; see data_audit.json")
        require(data_report["labels_and_marker_rules_passed"], "label/marker rule audit failed; hash equality alone is insufficient")
        models, model_report, model_watched = prepare_models(experiment, manifest, torch)
        watched.update(model_watched)
        report = {"passed": True, "mode": args.mode, "project_root": str(project), "experiment_root": str(experiment),
                  "source": provenance, "data": data_report, "models": model_report, "limitations": LIMITS,
                  "unique_images": 19200, "images_per_split_per_model": 9600, "planned_model_image_evaluations": 38400,
                  "preprocessing": "PIL RGB; CenterCrop(32); ToTensor; Normalize((.4914,.4822,.4465),(.2023,.1994,.2010)); shuffle=False; workers=0",
                  "runtime": {"python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
                              "numpy": numpy.__version__, "pillow": PIL.__version__, "cuda": torch.version.cuda,
                              "device": args.device, "batch_size": args.batch_size, "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"]}}
        write_json(out / "preflight.json", report)
        if args.mode == "preflight":
            verify_unchanged(watched)
            verify_unchanged({r["path"]: r["file_sha256"] for r in samples})
            require(verify_bundle() == provenance, "source changed during preflight")
            write_json(out / "completion.json", {"passed": True, "inference_executed": False, "model_image_evaluations": 0})
            print("Preflight passed; no model forward executed. Output: " + str(out))
            return
        by_path = {r["path"]: r for r in samples}
        def guarded_loader(path):
            raw = Path(path).read_bytes()
            require(digest_bytes(raw) == by_path[str(Path(path).resolve())]["file_sha256"], "image changed since audit: " + str(path))
            with Image.open(io.BytesIO(raw)) as image:
                return image.convert("RGB")
        for loader in loaders.values():
            loader.dataset.loader = guarded_loader
        for stage, model in models.items():
            model.to(args.device)
            require(state_sha(model) == model_report[str(stage)]["state_sha256_before"], "device transfer changed model state")
        id2_code = next(e["codeword"] for e in manifest["entries"] if e["kind"] == "legal" and e["identity"] == "id_2")
        groups = defaultdict(list)
        seen = set()
        with (out / "samples.jsonl").open("x", encoding="utf-8", newline="\n") as handle:
            for (split, identity), loader in loaders.items():
                index = 0
                planned = [r for r in samples if r["split"] == split and r["identity"] == identity]
                for inputs, labels in loader:
                    batch = planned[index:index + len(labels)]
                    require(labels.tolist() == [r["target_label"] for r in batch], "actual inference loader label mismatch")
                    predictions = predict_pair(models, inputs.to(args.device), torch)
                    for k, sample in enumerate(batch):
                        pair = pair_sample(sample, predictions[2][k], predictions[3][k], id2_code[sample["position"] - 1])
                        require(pair["file_id"] not in seen, "duplicate inference sample")
                        seen.add(pair["file_id"])
                        handle.write(json.dumps(pair, sort_keys=True, allow_nan=False) + "\n")
                        groups[(split, identity, sample["position"])].append(pair)
                    index += len(labels)
                require(index == 3200, "inference image count mismatch")
                print("Completed both fixed models: %s/%s %d images" % (split, identity, index), flush=True)
        require(len(seen) == 19200 and len(groups) == 96 and all(len(v) == 200 for v in groups.values()), "incomplete inference")
        state_after = {str(stage): state_sha(model) for stage, model in models.items()}
        require(all(state_after[str(s)] == model_report[str(s)]["state_sha256_before"] for s in models), "model parameters or buffers changed")
        verify_unchanged(watched)
        # Images were checked as loaded; check their bytes again before declaring success.
        verify_unchanged({r["path"]: r["file_sha256"] for r in samples})
        require(verify_bundle() == provenance, "source changed during inference")
        positions = [summarize_position(rows) for _, rows in sorted(groups.items())]
        by_group = {(r["split"], r["identity"], r["position"]): r for r in positions}
        comparison = [compare_splits(by_group[("train", "id_%d" % i, p)], by_group[("query", "id_%d" % i, p)]) for i in range(3) for p in range(1, 17)]
        summary = {"limitations": LIMITS, "positions": positions, "train_query_comparison": comparison,
                   "model_image_evaluations": len(seen) * 2, "model_state_sha256_after": state_after,
                   "parameters_and_all_buffers_unchanged": True, "input_files_unchanged": True}
        write_json(out / "summary.json", summary)
        write_csv(out / "train_query_comparison.csv", comparison)
        flattened = []
        for row in positions:
            flat = {k: row[k] for k in ("identity", "position", "split", "target_label", "id2_same_position_symbol", "id2_comparison_eligible",
                    "sample_count", "stage2_identity_active", "accuracy_delta_pp", "correct_to_wrong_count", "correct_to_wrong_fraction_all_samples", "correct_to_wrong_fraction_stage2_correct", "wrong_to_correct_count")}
            for stage in ("stage2", "stage3"):
                flat[stage + "_accuracy"] = row[stage]["image_accuracy"]
                for key in ("target_gap", "id2_gap"):
                    flat[stage + "_" + key + "_mean"] = row[stage][key]["mean"] if row[stage][key] else None
            flat.update(target_gap_delta_mean=row["target_gap_delta"]["mean"], id2_gap_delta_mean=row["id2_gap_delta"]["mean"] if row["id2_gap_delta"] else None)
            flattened.append(flat)
        write_csv(out / "positions.csv", flattened)
        with (out / "report.md").open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(render_report(summary))
        write_json(out / "completion.json", {"passed": True, "inference_executed": True, "model_image_evaluations": 38400,
                                             "output_sha256": {p.name: file_sha(p) for p in out.iterdir() if p.is_file()}})
        print("Fixed-model diagnostic complete: " + str(out))
    except Exception as exc:
        write_json(out / "failure.json", {"passed": False, "error_type": type(exc).__name__, "message": str(exc),
                                          "partial_outputs_are_not_complete_results": True})
        raise


if __name__ == "__main__":
    main()
