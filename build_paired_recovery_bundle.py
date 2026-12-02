"""Pinned v2 -> missing-import recovery package. Does not alter v2 or run training."""
import ast
import difflib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import paired_ablation_core as core
import diagnose_fixed_codeword_models as d

NAME="stage3_paired_recovery_20260918_v1"
V2_ARCHIVE_SHA="53bb03f6c2fd1ddfa863e217c739fd2867b5dcde80e0b5a4152670dbcc9dd909"


def put(path,value):
    with path.open("x",encoding="utf-8",newline="\n") as f:f.write(value)


def replace_once(text,old,new,count=1):
    assert text.count(old)==count,(old,text.count(old))
    return text.replace(old,new)


def repair_runner(text):
    text=replace_once(text,'from paired_ablation_core import *','from paired_ablation_core import *\nfrom paired_recovery import recovery_preflight, initial_compatible, RECOVERY_VERSION')
    text=replace_once(text,'return {"version": VERSION,','return {"version": RECOVERY_VERSION,')
    text=replace_once(text,'    require(record["source"] == source_record(), "preflight/runtime source mismatch")',
                      '    recovery_preflight(pair, record, source_record())')
    text=replace_once(text,'    p = load_preflight(pair)','    p = load_preflight(pair)\n    run_source = source_record()',3)
    text=text.replace('p["source"]','run_source')
    text=replace_once(text,'            require(read_json(peer / "initial_state.json") == initial, "pair initial state/config/environment differs")',
                      '            initial_compatible(read_json(peer / "initial_state.json"), initial)')
    text=replace_once(text,'        require(read_json(a / "initial_state.json") == read_json(b / "initial_state.json"), "initial model/optimizer/config/source/runtime/RNG mismatch")',
                      '        initial_compatible(read_json(a / "initial_state.json"), read_json(b / "initial_state.json"))')
    text=replace_once(text,'def train(args):\n','def train(args):\n    require(args.branch == "B", "Recovery may train only a NEW B; never retrain A")\n')
    text=replace_once(text,'def evaluate(args):\n','def evaluate(args):\n    require(args.branch == "B", "Recovery evaluates only new B; preserve A evaluation")\n')
    text=replace_once(text,'report = {"pairing_passed":True,',
        'report = {"pairing_passed":True,"cross_repair_version_pair":True,"sources_byte_identical":False,\n'
        '                  "A_original_source":read_json(a/"initial_state.json")["source"],"B_repair_source":run_source,\n'
        '                  "recovery_provenance":read_json(pair/"recovery.json"),')
    text=replace_once(text,'lines = ["# Conditional stage-3 paired ablation", "",',
        'lines = ["# Conditional stage-3 paired ablation across a narrowly audited repair", "",\n'
        '                 "A retains the original v2 source/metadata. B uses the missing-import repair, restarts from fixed stage2 with a fresh optimizer. Sources are NOT byte-identical. See recovery.json and SOURCE_CHANGES.diff. All non-source initial state and actual training/evaluation input comparisons remain strict.",')
    text=replace_once(text,'    args = parser.parse_args()','    args = parser.parse_args()\n    require(args.mode in ("train", "evaluate", "compare"), "Recovery supports only explicit B/compare; use paired_recovery.py for verification/preparation")')
    return text


def main():
    root=Path(__file__).resolve().parent
    old=root/"deliverables/stage3_paired_ablation_20260917_v2"
    assert d.file_sha(old.with_suffix('.tar.gz'))==V2_ARCHIVE_SHA
    old_bundle=d.read_json(old/"ABLATION_BUNDLE.json")
    for name,h in old_bundle["file_sha256"].items():assert d.file_sha(old/name)==h
    out=root/"deliverables"/NAME
    archive=out.with_suffix('.tar.gz'); checksum=Path(str(archive)+'.sha256')
    for p in (out,archive,checksum):assert not p.exists(),p
    out.mkdir()
    # Copy the complete v2 source/dependencies; do not copy stale bundle checksums/tests result/docs.
    excluded={"ABLATION_BUNDLE.json","SHA256SUMS","FILE_LIST.txt","TEST_RESULTS.txt","docs/STAGE3_PAIRED_ABLATION_V2.md"}
    for name in (old/"FILE_LIST.txt").read_text().splitlines():
        if name in excluded:continue
        dst=out/name; dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(old/name,dst)
    # Only these existing files may change. Exact diffs recorded below.
    (out/"paired_ablation_core.py").write_bytes((root/"paired_ablation_core.py").read_bytes())
    fixed=core.instrument_epoch((old/"train_codeword.py").read_text(encoding="utf-8"))
    old_epoch=(old/"paired_epoch.py").read_text(encoding="utf-8")
    assert fixed==old_epoch.replace('watermark_forward)\n','watermark_forward, watermark_margin_loss)\n')
    (out/"paired_epoch.py").write_text(fixed,encoding="utf-8",newline="\n")
    (out/"paired_stage3_ablation.py").write_text(repair_runner((old/"paired_stage3_ablation.py").read_text(encoding="utf-8")),encoding="utf-8",newline="\n")
    # No core changes beyond the extraction builder: all runtime controls remain identical.
    def nodes(path):return {n.name:ast.dump(n) for n in ast.parse(path.read_text(encoding="utf-8")).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    a,b=nodes(old/"paired_ablation_core.py"),nodes(out/"paired_ablation_core.py")
    assert [k for k in a if a[k]!=b[k]]==["instrument_epoch"]
    for name in ("paired_recovery.py","tests/test_paired_epoch_runtime.py","tests/test_paired_recovery.py","docs/PAIRED_RECOVERY.md"):
        dst=out/name; dst.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(root/name,dst)
    changed=[n for n in old_bundle["file_sha256"] if n not in excluded and (out/n).exists() and d.file_sha(old/n)!=d.file_sha(out/n)]
    assert set(changed)=={"paired_epoch.py","paired_ablation_core.py","paired_stage3_ablation.py"}
    diffs=[]
    for name in changed:
        diffs.extend(difflib.unified_diff((old/name).read_text(encoding="utf-8").splitlines(True),(out/name).read_text(encoding="utf-8").splitlines(True),fromfile="v2/"+name,tofile="repair/"+name))
    for name in ("paired_recovery.py","tests/test_paired_epoch_runtime.py","tests/test_paired_recovery.py","docs/PAIRED_RECOVERY.md"):
        diffs.extend(difflib.unified_diff([], (out/name).read_text(encoding="utf-8").splitlines(True),fromfile="/dev/null",tofile="repair/"+name))
    put(out/"SOURCE_CHANGES.diff","".join(diffs))
    old_record=dict(version=old_bundle["version"],manifest_sha256=d.file_sha(old/"ABLATION_BUNDLE.json"),files=old_bundle["file_sha256"])
    contract=dict(old_bundle=old_record,old_archive_sha256=V2_ARCHIVE_SHA,
                  allowed_changed_files={n:dict(old_sha256=d.file_sha(old/n),new_sha256=d.file_sha(out/n)) for n in changed},
                  full_diff_sha256=d.file_sha(out/"SOURCE_CHANGES.diff"),
                  A_path_proof="paired_epoch function body byte-identical; only import of existing pure function binding added. With weight 0 margin_enabled false. CPU runtime equality test is a mandatory server gate.",
                  new_runtime_files={n:d.file_sha(out/n) for n in ("paired_recovery.py",)},
                  builder_sha256=d.file_sha(Path(__file__)))
    put(out/"RECOVERY_CONTRACT.json",json.dumps(contract,indent=2,sort_keys=True)+"\n")
    for p in out.rglob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
    test=subprocess.run([sys.executable,'-B','-m','unittest','tests.test_paired_stage3_ablation','tests.test_fixed_codeword_diagnostic','tests.test_paired_epoch_runtime','tests.test_paired_recovery','-v'],cwd=out,capture_output=True,text=True,encoding='utf-8')
    put(out/"TEST_RESULTS.txt",test.stdout+test.stderr)
    if test.returncode:raise RuntimeError(test.stderr)
    names=[p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()]
    put(out/"FILE_LIST.txt","\n".join(sorted(names+["FILE_LIST.txt","ABLATION_BUNDLE.json","SHA256SUMS"]))+"\n")
    record=dict(version=NAME,file_sha256={p.relative_to(out).as_posix():d.file_sha(p) for p in sorted(out.rglob('*')) if p.is_file()})
    put(out/"ABLATION_BUNDLE.json",json.dumps(record,indent=2,sort_keys=True)+"\n")
    put(out/"SHA256SUMS","".join(d.file_sha(p)+"  "+p.relative_to(out).as_posix()+"\n" for p in sorted(out.rglob('*')) if p.is_file()))
    with archive.open('xb') as f:
        with tarfile.open(fileobj=f,mode='w:gz') as tar:
            for p in sorted(out.rglob('*')):
                if p.is_file():tar.add(p,arcname=NAME+'/'+p.relative_to(out).as_posix(),recursive=False)
    put(checksum,d.file_sha(archive)+"  "+archive.name+"\n")
    assert d.file_sha(old.with_suffix('.tar.gz'))==V2_ARCHIVE_SHA
    print(test.stdout+test.stderr)
    print(str(archive));print(d.file_sha(archive))


if __name__=='__main__':main()
