"""Build a fresh upload archive; never execute model inference or image generation."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

NAME = "fixed_codeword_diagnostic_20260917_v1"
FILES = [
    "diagnose_fixed_codeword_models.py",
    "helpers/__init__.py", "helpers/utils.py", "helpers/ImageFolderCustomClass.py",
    "helpers/codeword_loader.py", "helpers/codeword_protocol.py",
    "models/__init__.py", "models/resnet.py",
    "tests/test_fixed_codeword_diagnostic.py",
    "requirements-fixed-codeword-diagnostic.txt",
    "docs/FIXED_CODEWORD_TRAIN_QUERY_DIAGNOSTIC.md",
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def put(path, text):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def main():
    root = Path(__file__).resolve().parent
    destination = root / "deliverables"
    destination.mkdir(exist_ok=True)
    bundle = destination / NAME
    archive = destination / (NAME + ".tar.gz")
    checksum = destination / (NAME + ".tar.gz.sha256")
    for path in (bundle, archive, checksum):
        if path.exists():
            raise FileExistsError("Refusing existing delivery: " + str(path))
    bundle.mkdir()
    originals = {}
    for name in FILES:
        target = bundle / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, target)
        originals[name] = sha(root / name)
        assert sha(target) == originals[name]
    reference = bundle / "reference"
    reference.mkdir()
    generator = "helpers/make_codeword_trigger_sets.py"
    shutil.copyfile(root / generator, reference / "make_codeword_trigger_sets.py.txt")
    put(bundle / "tests/__init__.py", "\"\"\"Standalone diagnostic tests.\"\"\"\n")
    for path in bundle.rglob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), filename=path.relative_to(bundle).as_posix())
    command = [sys.executable, "-B", "-m", "unittest", "tests.test_fixed_codeword_diagnostic", "-v"]
    tested = subprocess.run(command, cwd=bundle, text=True, encoding="utf-8", capture_output=True)
    put(bundle / "TEST_RESULTS.txt", "Command: python -B -m unittest tests.test_fixed_codeword_diagnostic -v\n"
        "Local real-checkpoint deserialization, dataset audit and GPU inference: NOT EXECUTED.\n"
        "No images generated; no training or parameter updates.\n\n" + tested.stdout + tested.stderr)
    if tested.returncode:
        raise RuntimeError("Tests failed; keep partial delivery for inspection")
    names = sorted(p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file())
    put(bundle / "FILE_LIST.txt", "\n".join(sorted(names + ["FILE_LIST.txt", "DIAGNOSTIC_BUNDLE.json", "SHA256SUMS"])) + "\n")
    tracked = sorted(p for p in bundle.rglob("*") if p.is_file())
    analysis = "analyses/uniform_margin_k3_remaining_errors_20260917_v1/report.md"
    metadata = {
        "version": NAME,
        "file_sha256": {p.relative_to(bundle).as_posix(): sha(p) for p in tracked},
        "copied_original_sha256": originals,
        "reference_generator": {"original_path": generator, "sha256": sha(root / generator),
                                "execution_provenance": "unverified; marker-rule reference only"},
        "analysis_basis": {"original_path": analysis, "sha256": sha(root / analysis)},
        "builder_sha256": sha(Path(__file__)),
        "server_preflight_executed_locally": False,
        "local_gpu_inference_executed": False,
    }
    put(bundle / "DIAGNOSTIC_BUNDLE.json", json.dumps(metadata, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    put(bundle / "SHA256SUMS", "".join(sha(p) + "  " + p.relative_to(bundle).as_posix() + "\n"
                                      for p in sorted(bundle.rglob("*")) if p.is_file()))
    check = subprocess.run([sys.executable, "-B", "-c",
                            "import diagnose_fixed_codeword_models as d; print(d.verify_bundle()['version'])"],
                           cwd=bundle, text=True, capture_output=True)
    if check.returncode:
        raise RuntimeError(check.stderr)
    actual_names = sorted(p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file())
    assert (bundle / "FILE_LIST.txt").read_text(encoding="utf-8").splitlines() == actual_names
    with archive.open("xb") as handle:
        with tarfile.open(fileobj=handle, mode="w:gz") as tar:
            for path in sorted(bundle.rglob("*")):
                if path.is_file():
                    tar.add(path, arcname=NAME + "/" + path.relative_to(bundle).as_posix(), recursive=False)
    with tarfile.open(archive, "r:gz") as tar:
        assert sorted(m.name for m in tar.getmembers()) == [NAME + "/" + n for n in actual_names]
        for member in tar.getmembers():
            assert member.isfile()
            name = member.name.removeprefix(NAME + "/")
            assert hashlib.sha256(tar.extractfile(member).read()).hexdigest() == sha(bundle / name)
    put(checksum, sha(archive) + "  " + archive.name + "\n")
    assert all(sha(root / name) == value for name, value in originals.items())
    print(tested.stdout + tested.stderr)
    print("Verified %d packaged files: %s" % (len(actual_names), archive))
    print("SHA256 " + sha(archive))


if __name__ == "__main__":
    main()
