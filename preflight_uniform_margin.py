"""Read-only audit of WatermarkNN K=3 resources. No forward, optimizer or images written."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform

from helpers.codeword_protocol import validate_manifest
from helpers.codeword_training import (
    assert_training_roots_only, infer_samples_per_position,
    read_codeword_training_contract, validate_stage_lineage,
)
from helpers.codeword_run_audit import sha256_file, source_record

EXPECTED_M0 = "d21b9e5a9d05d70249c68371399be14ebfa1e973d1541419378f5bd9e918fbfc"


def contained_path(root, relative):
    relative = str(relative).replace("\\", "/")
    if ":" in relative or relative.startswith("/") or ".." in relative.split("/"):
        raise ValueError("manifest path must be relative and contained: " + relative)
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("manifest path escapes data split: " + relative)
    return path


def audit_project_data(manifest_path, roots, expected_m0=EXPECTED_M0):
    """Keep historical bytes intact; explicitly record the effective project roots."""
    from PIL import Image
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    validate_manifest(manifest)
    legal = sorted((e for e in manifest["entries"] if e["kind"] == "legal"),
                   key=lambda e: e["stage"])
    decoys = [e for e in manifest["entries"] if e["kind"] == "decoy"]
    if (manifest["num_stages"] != 3 or [e["identity"] for e in legal] !=
            ["id_0", "id_1", "id_2"] or [e["stage"] for e in legal] != [1, 2, 3]):
        raise ValueError("expected complete K=3 registry")
    if len(decoys) != manifest["num_decoys"] or not decoys:
        raise ValueError("incomplete/empty decoy registry")
    if manifest["parent_hash"] != expected_m0:
        raise ValueError("manifest parent_hash differs from required M0")
    assert_training_roots_only(*(str(roots[k].resolve()) for k in ("train", "query", "decoy")))
    manifest_hash = sha256_file(manifest_path)
    all_pixels, all_files = set(), set()
    report = {}
    for split, root in roots.items():
        if sha256_file(root / "codeword_manifest.json") != manifest_hash:
            raise ValueError("project manifest copies differ: " + split)
        kind = "decoy" if split == "decoy" else "legal"
        samples = infer_samples_per_position(str(manifest_path), str(root), kind)
        if samples != 200:
            raise ValueError("expected 200 samples per position in " + split)
        details = manifest["datasets"][split]
        selected = decoys if kind == "decoy" else legal
        records_by_id = {d["identity"]: d for d in details["identities"]}
        if len(records_by_id) != len(details["identities"]) or set(records_by_id) != {e["identity"] for e in selected}:
            raise ValueError("manifest dataset identities differ: " + split)
        split_md5 = []
        for entry in selected:
            contained_path(root, entry["directory"])
            contract = read_codeword_training_contract(
                str(manifest_path), str(root), entry["identity"], samples, kind)
            detail = records_by_id[entry["identity"]]
            records = detail["image_records"]
            paths = [contained_path(root, r["path"]) for r in records]
            if (paths != [Path(p).resolve() for p in contract["ordered_paths"]]
                    or detail["images"] != len(paths) or detail["labels"] != len(paths)
                    or detail["directory"] != entry["directory"]):
                raise ValueError("manifest image order/count differs: " + entry["identity"])
            for path, record in zip(paths, records):
                md5 = hashlib.md5(path.read_bytes()).hexdigest()
                with Image.open(path) as image:
                    image.load()
                    if image.mode != "RGB" or image.size != (32, 32):
                        raise ValueError("unexpected image mode/size: " + str(path))
                    pixels = hashlib.md5(image.tobytes()).hexdigest()
                if md5 != record["file_md5"] or pixels != record["pixel_md5"]:
                    raise ValueError("historical image hash mismatch: " + str(path))
                if pixels in all_pixels or md5 in all_files:
                    raise ValueError("duplicate image across project splits: " + str(path))
                all_pixels.add(pixels)
                all_files.add(md5)
                split_md5.append(md5)
        combined = hashlib.sha256("\n".join(split_md5).encode()).hexdigest()
        if len(split_md5) != details["file_md5_count"] or combined != details["file_md5_sha256"]:
            raise ValueError("split image digest differs: " + split)
        report[split] = {"historical_root": details["root"],
                         "effective_project_root": str(root.resolve()),
                         "manifest_sha256": manifest_hash,
                         "images_verified": len(split_md5), "samples_per_position": samples,
                         "file_md5_sha256": combined}
    global_record = manifest["datasets"]["global"]
    if (global_record["pixel_md5_unique_count"] != len(all_pixels)
            or global_record["pixel_md5_total_count"] != len(all_pixels)
            or global_record["train_query_decoy_md5_intersection"] != []
            or global_record["physical_roots_distinct"] is not True):
        raise ValueError("global dataset isolation metadata mismatch")
    # Verify unchanged bytes after reading every split.
    if any(sha256_file(root / "codeword_manifest.json") != manifest_hash for root in roots.values()):
        raise ValueError("manifest changed during audit")
    return manifest, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", default="/root/autodl-tmp/WatermarkNN")
    parser.add_argument("--clean-root", default="/root/autodl-tmp/WatermarkNN/data/cifar-10-python/cifar-10-python")
    parser.add_argument("--out")
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    if args.out and Path(args.out).exists():
        raise FileExistsError(args.out)
    import torch
    import torchvision
    import numpy
    import PIL
    from train_codeword import load_checkpoint_metadata
    from eval_codeword import validate_clean_cifar10_paths
    from trainer_multi import test_clean  # Import closure only; never called here.
    project_root = Path(args.work_root)
    roots = {split: project_root / "data" / ("codeword_k3_s314159_%s_v2" % split)
             for split in ("train", "query", "decoy")}
    manifest_path = roots["train"] / "codeword_manifest.json"
    checkpoint = project_root / "checkpoint/model_nowm_smoke.t7"
    actual_m0 = sha256_file(checkpoint)
    if actual_m0 != EXPECTED_M0:
        raise ValueError("project M0 SHA256 mismatch")
    manifest, data_report = audit_project_data(manifest_path, roots)
    validate_stage_lineage(
        manifest, "id_0", 1, actual_m0, load_checkpoint_metadata(str(checkpoint)),
        manifest_path=str(manifest_path), manifest_sha256=sha256_file(manifest_path),
        replay_mode="uniform", active_identity_prefix=["id_0"],
    )
    validate_clean_cifar10_paths(args.clean_root, args.clean_root)
    clean_counts = {}
    for train, name in ((True, "train"), (False, "test")):
        dataset = torchvision.datasets.CIFAR10(args.clean_root, train=train, download=False)
        clean_counts[name] = len(dataset)
    if clean_counts != {"train": 50000, "test": 10000}:
        raise ValueError("unexpected CIFAR-10 counts")
    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the prepared run")
    report = {"passed": True, "m0_sha256": actual_m0, "datasets": data_report,
              "source_provenance": source_record(), "clean_counts": clean_counts,
              "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                          "torchvision": torchvision.__version__, "numpy": numpy.__version__,
                          "pillow": PIL.__version__, "cuda": torch.version.cuda},
              "cryptographic_binding_status": "unverified",
              "query_usage": "previously_used_for_diagnostics_not_untouched_final_test",
              "region_isolation_implemented": False,
              "scope": "run_and_metric_check_only_not_method_or_forgetting_validation"}
    serialized = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out:
        with Path(args.out).open("x", encoding="utf-8") as handle:
            handle.write(serialized)
    print(serialized)


if __name__ == "__main__":
    main()
