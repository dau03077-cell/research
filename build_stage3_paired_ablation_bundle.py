"""Create only new delivery artifacts; test without training/images/GPU inference."""
import ast
import difflib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import paired_ablation_core as c
import diagnose_fixed_codeword_models as d

HISTORICAL = [
    "train_codeword.py", "eval_codeword.py", "codeword_decision.py", "trainer_multi.py",
    "helpers/__init__.py", "helpers/codeword_loader.py", "helpers/codeword_protocol.py",
    "helpers/codeword_training.py", "helpers/codeword_run_audit.py", "helpers/loaders.py", "helpers/consts.py",
    "helpers/ImageFolderCustomClass.py", "helpers/utils.py", "models/__init__.py", "models/resnet.py",
]
NEW = ["paired_ablation_core.py", "paired_stage3_ablation.py", "diagnose_fixed_codeword_models.py",
       "tests/test_paired_stage3_ablation.py", "tests/test_fixed_codeword_diagnostic.py",
       "requirements-fixed-codeword-diagnostic.txt", "docs/STAGE3_PAIRED_ABLATION_V2.md"]


def put(path, text):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(text)


def main():
    root=Path(__file__).resolve().parent
    destination=root/"deliverables"
    destination.mkdir(exist_ok=True)
    out=destination/c.VERSION
    archive=destination/(c.VERSION+".tar.gz")
    checksum=destination/(c.VERSION+".tar.gz.sha256")
    for p in (out,archive,checksum):
        if p.exists(): raise FileExistsError("Refusing existing delivery: "+str(p))
    out.mkdir()
    copies={}
    for name in HISTORICAL+NEW:
        target=out/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(root/name,target)
        copies[name]=d.file_sha(root/name)
    put(out/"tests/__init__.py",'"""Isolated diagnostic and conditional ablation tests."""\n')
    original=(root/"train_codeword.py").read_text(encoding="utf-8")
    instrumented=c.instrument_epoch(original)
    put(out/"paired_epoch.py",instrumented)
    node=next(n for n in ast.parse(original).body if isinstance(n,ast.FunctionDef) and n.name=="train_mixed_fixed_budget_epoch_uniform")
    original_function="\n".join(original.splitlines()[node.lineno-1:node.end_lineno])+"\n"
    put(out/"EPOCH_INSTRUMENTATION.diff","".join(difflib.unified_diff(original_function.splitlines(True),instrumented.splitlines(True),fromfile="historical_uniform_epoch",tofile="paired_epoch.py")))
    reference=out/"reference"
    reference.mkdir()
    shutil.copyfile(root/"helpers/make_codeword_trigger_sets.py",reference/"make_codeword_trigger_sets.py.txt")
    # Only read existing local evidence bytes. No torch.load or data generation.
    experiment=root/d.EXPERIMENT
    parent=d.one_path((experiment/"stage2/checkpoint").glob("*.t7"),"local stage2 evidence")
    ledger_path=d.one_path((experiment/"stage2/ledger").glob("*.jsonl"),"local stage2 ledger")
    ledger=d.read_json(ledger_path)
    shutil.copyfile(ledger_path,reference/"stage2_ledger.json")
    calibration=d.one_path((experiment/"stage2/evaluation").glob("*.json"),"local stage2 calibration")
    assert d.file_sha(parent)==c.PARENT_SHA and d.file_sha(calibration)==c.CALIBRATION_FILE_SHA
    stage1=d.one_path((experiment/"stage1/checkpoint").glob("*.t7"),"local stage1 byte-hash evidence")
    assert d.file_sha(stage1)==ledger["base_checkpoint_sha256"]==c.STAGE2_BASE_SHA
    assert "parent_hash" not in ledger
    assert all(copies[n]==ledger["source_provenance"]["runtime_sha256"][n] for n in HISTORICAL)
    put(out/"REFERENCE_EVIDENCE.json",json.dumps({"parent_sha256":c.PARENT_SHA,"calibration_file_sha256":c.CALIBRATION_FILE_SHA,
        "manifest_sha256":c.MANIFEST_SHA,"historical_runtime_hashes_match":True,
        "stage2_actual_base_sha256":c.STAGE2_BASE_SHA,"local_stage1_file_sha256_verified":True,
        "real_ledger_sha256":d.file_sha(ledger_path),"real_ledger_has_parent_hash":False,
        "local_real_checkpoint_deserialization_executed":False,"server_preflight_executed":False,
        "scope":c.SCOPE},indent=2,sort_keys=True)+"\n")
    for path in out.rglob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"),filename=path.relative_to(out).as_posix())
    command=[sys.executable,"-B","-m","unittest","tests.test_paired_stage3_ablation","tests.test_fixed_codeword_diagnostic","-v"]
    result=subprocess.run(command,cwd=out,capture_output=True,text=True,encoding="utf-8")
    put(out/"TEST_RESULTS.txt","Command: python -B -m unittest tests.test_paired_stage3_ablation tests.test_fixed_codeword_diagnostic -v\n"
        "No training, image generation, real checkpoint deserialization, real dataset audit or GPU inference executed locally.\n\n"+result.stdout+result.stderr)
    if result.returncode: raise RuntimeError("Packaged tests failed; retain partial delivery for inspection:\n"+result.stderr)
    names=sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    put(out/"FILE_LIST.txt","\n".join(sorted(names+["FILE_LIST.txt","ABLATION_BUNDLE.json","SHA256SUMS"]))+"\n")
    record=dict(version=c.VERSION,file_sha256={p.relative_to(out).as_posix():d.file_sha(p) for p in sorted(out.rglob("*")) if p.is_file()},
                copied_originals=copies,historical_source_sha256={n:copies[n] for n in HISTORICAL},
                instrumentation="four observational sites, no numerical/optimizer/schedule edits; see diff and AST test",
                builder_sha256=d.file_sha(Path(__file__)),parent_sha256=c.PARENT_SHA,scope=c.SCOPE)
    put(out/"ABLATION_BUNDLE.json",json.dumps(record,indent=2,sort_keys=True)+"\n")
    put(out/"SHA256SUMS","".join(d.file_sha(p)+"  "+p.relative_to(out).as_posix()+"\n" for p in sorted(out.rglob("*")) if p.is_file()))
    check=subprocess.run([sys.executable,"-B","-c","import paired_stage3_ablation as p; print(p.source_record()['version'])"],cwd=out,capture_output=True,text=True)
    if check.returncode: raise RuntimeError(check.stderr)
    names=sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert names==(out/"FILE_LIST.txt").read_text().splitlines()
    with archive.open("xb") as f:
        with tarfile.open(fileobj=f,mode="w:gz") as tar:
            for name in names: tar.add(out/name,arcname=c.VERSION+"/"+name,recursive=False)
    with tarfile.open(archive,"r:gz") as tar:
        assert sorted(m.name for m in tar.getmembers())==[c.VERSION+"/"+n for n in names]
        for m in tar.getmembers():
            assert m.isfile() and d.digest_bytes(tar.extractfile(m).read())==d.file_sha(out/m.name.removeprefix(c.VERSION+"/"))
    put(checksum,d.file_sha(archive)+"  "+archive.name+"\n")
    assert all(d.file_sha(root/n)==v for n,v in copies.items())
    print(result.stdout+result.stderr)
    print("Verified %d packaged files: %s"%(len(names),archive))
    print("SHA256 "+d.file_sha(archive))


if __name__=="__main__": main()
