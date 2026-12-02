"""Build the allowlisted source-only delivery; never include data or historical outputs."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile


ROOT = Path(__file__).resolve().parent
NAME = "uniform_margin_k3_stage1_e3_20260917_v2"
spec = importlib.util.spec_from_file_location("bundle_audit", ROOT / "helpers/codeword_run_audit.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
FILES = list(audit.RUNTIME_FILES) + [
    "preflight_uniform_margin.py", "check_uniform_margin_run.py", "run_autodl_uniform_margin.sh",
    "requirements-uniform-margin.txt", "reevaluate_codeword_json.py", "verify_uniform_lineage.py",
    "tests/__init__.py", "tests/test_codeword_decision.py", "tests/test_codeword_protocol.py",
    "tests/test_codeword_training.py", "tests/test_uniform_margin_delivery.py",
    "docs/CODEWORD_EVALUATION_V2.md", "docs/UNIFORM_MARGIN_K3_STAGE1_E3.md", "LICENSE",
]


def main(extra_test_modules=(), shell_script="run_autodl_uniform_margin.sh"):
    parent = ROOT / "deliverables"
    target = parent / NAME
    archive = parent / (NAME + ".tar.gz")
    if target.exists() or archive.exists():
        raise FileExistsError("refusing existing bundle/version")
    target.mkdir(parents=True)
    for name in FILES:
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, destination)
    for name in FILES:
        if name.endswith(".py"):
            ast.parse((target / name).read_text(encoding="utf-8"), filename=name)
    command = [sys.executable, "-B", "-m", "unittest", "tests.test_codeword_decision",
               "tests.test_codeword_protocol.TestCodewordProtocol",
               "tests.test_codeword_training.TestCodewordTrainingContract",
               "tests.test_uniform_margin_delivery", *extra_test_modules, "-v"]
    # Re-run from the isolated package: catches missing files in the delivery.
    result = subprocess.run(command, cwd=target, capture_output=True, text=True)
    report = ("Isolated source-package verification (no training, model forward or image generation)\n"
              + "Python: " + sys.version + "\nCommand: " + " ".join(command) + "\n\n"
              + result.stdout + result.stderr
              + "\nAST parse: all bundled Python files passed.\n"
              + "Local runtime lacks NumPy/PyTorch; the named train resolver dependency test is skipped.\n"
              + "Real AutoDL data/checkpoint/CUDA preflight has NOT been run locally.\n"
              + "Bash syntax verified separately with Git Bash: bash -n " + shell_script + ".\n")
    (target / "TEST_RESULTS.txt").write_text(report, encoding="utf-8", newline="\n")
    if result.returncode:
        raise RuntimeError("isolated source package tests failed; inspect TEST_RESULTS.txt")
    description = {
        "train_codeword.py": "existing uniform + margin trainer; strict output/provenance/finite-loss patches",
        "eval_codeword.py": "unified evaluator and per-image predictions including M0 decoys",
        "preflight_uniform_margin.py": "read-only WatermarkNN project-resource audit; no training",
        "check_uniform_margin_run.py": "post-run actual-budget/loss/provenance checks",
        "run_autodl_uniform_margin.sh": "complete real-path AutoDL commands; preflight is default",
        "requirements-uniform-margin.txt": "all external runtime dependency requirements",
        "reevaluate_codeword_json.py": "unified decision regression dependency; no historical outputs included",
        "verify_uniform_lineage.py": "read-only historical lineage tool; regression dependency",
        "docs/CODEWORD_EVALUATION_V2.md": "updated user-confirmed historical lineage provenance",
        "docs/UNIFORM_MARGIN_K3_STAGE1_E3.md": "upload/dependency/preflight/run instructions and claim limits",
        "audit_uniform_margin_development.py": "three-stage parent hash/parameter/budget/metric technical acceptance; no quality threshold",
        "run_autodl_uniform_margin_development.sh": "explicit stage 1/2/3 dispatch with preflight and technical stop gates",
        "docs/UNIFORM_MARGIN_K3_DEVELOPMENT_E120.md": "development experiment upload, full commands, metrics and limitations",
    }
    listing = ["Source-only allowlist; excludes run_controlled.py, FedIPR code, datasets, images, checkpoints and historical results."]
    for name in sorted(FILES):
        purpose = description.get(name, "regression tests" if name.startswith("tests/") else "runtime dependency" if name.endswith(".py") else "license")
        listing.append(name + "  |  " + purpose)
    listing += ["TEST_RESULTS.txt  |  actual isolated-package test output and limitations",
                "FILE_LIST.txt  |  this list", "SOURCE_BUNDLE.json  |  version/base commit and SHA256 hashes",
                "SHA256SUMS  |  checksums of all other bundled files"]
    (target / "FILE_LIST.txt").write_text("\n".join(listing) + "\n", encoding="utf-8", newline="\n")
    version = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
    tracked_names = FILES + ["TEST_RESULTS.txt", "FILE_LIST.txt"]
    metadata = {"source_version": NAME, "base_git_commit": version,
                "working_tree_snapshot": True,
                "note": "Base commit is not a clean-tree claim; exact delivered bytes are identified by SHA256.",
                "file_sha256": {name: audit.sha256_file(target / name) for name in sorted(tracked_names)}}
    (target / "SOURCE_BUNDLE.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    tracked_names.append("SOURCE_BUNDLE.json")
    (target / "SHA256SUMS").write_text("".join(audit.sha256_file(target / n) + "  " + n + "\n"
                                              for n in sorted(tracked_names)), encoding="utf-8", newline="\n")
    audit.source_record(target)
    with tarfile.open(archive, "w:gz") as tar:
        for name in sorted(tracked_names + ["SHA256SUMS"]):
            tar.add(target / name, arcname=name, recursive=False)
    checksum = audit.sha256_file(archive)
    (parent / (archive.name + ".sha256")).write_text(
        checksum + "  " + archive.name + "\n", encoding="ascii", newline="\n")
    # Verify every archived byte against the delivered source tree.
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        if {m.name for m in members} != set(tracked_names + ["SHA256SUMS"]):
            raise AssertionError("archive contents differ from allowlist")
        for member in members:
            content = tar.extractfile(member).read()
            if hashlib.sha256(content).hexdigest() != audit.sha256_file(target / member.name):
                raise AssertionError("archive hash mismatch: " + member.name)
    print(json.dumps({"archive": str(archive), "sha256": checksum,
                      "bytes": archive.stat().st_size, "file_count": len(members),
                      "isolated_tests_exit_code": result.returncode}, indent=2))


if __name__ == "__main__":
    main()
