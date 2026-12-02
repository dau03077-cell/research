"""Small, read-only provenance helpers shared by training and evaluation."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess


RUNTIME_FILES = (
    "train_codeword.py", "eval_codeword.py", "codeword_decision.py",
    "trainer_multi.py", "helpers/__init__.py", "helpers/codeword_loader.py",
    "helpers/codeword_protocol.py", "helpers/codeword_training.py",
    "helpers/codeword_run_audit.py", "helpers/loaders.py", "helpers/consts.py",
    "helpers/ImageFolderCustomClass.py", "helpers/utils.py",
    "models/__init__.py", "models/resnet.py",
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_record(root=None):
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    hashes = {name: sha256_file(root / name) for name in RUNTIME_FILES}
    record = {"runtime_sha256": hashes, "source_tree_sha256": hashlib.sha256(
        json.dumps(hashes, sort_keys=True).encode()).hexdigest()}
    bundle = root / "SOURCE_BUNDLE.json"
    if bundle.exists():
        metadata = json.loads(bundle.read_text(encoding="utf-8"))
        for name, expected in metadata["file_sha256"].items():
            if sha256_file(root / name) != expected:
                raise ValueError("source bundle hash mismatch: " + name)
        record.update(bundle_sha256=sha256_file(bundle),
                      source_version=metadata["source_version"],
                      base_git_commit=metadata["base_git_commit"])
    else:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                                capture_output=True, text=True, check=True)
        record.update(base_git_commit=result.stdout.strip(),
                      source_version="working-tree-content-sha256")
    return record


def reserve_new_directories(paths):
    paths = [Path(path).resolve() for path in paths]
    if len(set(paths)) != len(paths):
        raise ValueError("output directories must be distinct")
    for path in paths:
        if path.exists():
            raise FileExistsError("refusing existing output directory: " + str(path))
    for path in paths:
        path.mkdir(parents=True, exist_ok=False)


def require_finite_losses(stats):
    losses = {key: value for key, value in stats.items() if "loss" in key}
    if not losses or any(not math.isfinite(float(value)) for value in losses.values()):
        raise FloatingPointError("missing or non-finite loss: %r" % losses)
    return True
