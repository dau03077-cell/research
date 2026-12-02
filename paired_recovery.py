"""Narrow v2 missing-import recovery; never writes old sources or old results."""
import argparse
import ast
import copy
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

import diagnose_fixed_codeword_models as d
import paired_ablation_core as c

RECOVERY_VERSION="stage3_paired_recovery_20260918_v1"


def contract():
    return d.read_json(Path(__file__).parent/"RECOVERY_CONTRACT.json")


def new_source():
    import paired_stage3_ablation as runner
    record=runner.source_record()
    allowed=contract()
    for name,change in allowed["allowed_changed_files"].items():
        d.require(record["files"][name]==change["new_sha256"],"repair outside exact allowlist: "+name)
    excluded={"TEST_RESULTS.txt","FILE_LIST.txt","docs/STAGE3_PAIRED_ABLATION_V2.md"}
    for name,h in allowed["old_bundle"]["files"].items():
        if name not in allowed["allowed_changed_files"] and name not in excluded:
            d.require(record["files"].get(name)==h,"unapproved historical dependency change: "+name)
    return record


def old_source(root):
    expected=contract()["old_bundle"]
    d.require(d.file_sha(root/"ABLATION_BUNDLE.json")==expected["manifest_sha256"],"v2 source bundle is not the pinned release")
    for name,h in expected["files"].items():
        d.require(d.file_sha(d.contained(root,name))==h,"unapproved old-source change: "+name)
    return expected


def source_compatible(a,b):
    d.require(a==contract()["old_bundle"],"A source is not exact pinned v2")
    d.require(b==new_source(),"B source is not exact allowlisted repair bundle")


def initial_compatible(a,b):
    source_compatible(a["source"],b["source"])
    left,right=dict(a),dict(b)
    left.pop("source"); right.pop("source")
    d.require(left==right,"initial model/optimizer/RNG/environment/config mismatch across repair")


def marker(root,name,required):
    record=c.verify_completion(root,name)
    d.require(set(required)<=set(record["files"]),"completion marker missing required hashes: "+name)
    return record


def schedule_function():
    # Existing pure schedule, no torch dependency and no training.
    tree=ast.parse((Path(__file__).parent/"helpers/codeword_training.py").read_text(encoding="utf-8"))
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="make_uniform_replay_schedule")
    ns={"Mapping":dict,"Any":object}
    exec(compile(ast.Module(body=[node],type_ignores=[]),"historical_schedule","exec"),ns)
    return ns[node.name]


def audit_a(pair,source):
    old=old_source(source)
    pre=marker(pair,"preflight_complete.json",["preflight.json","input_hashes.json","sample_inventory.jsonl","data_audit.json"])
    p=d.read_json(pair/"preflight.json")
    d.require(p["source"]==old and p["common_config"]==c.COMMON,"old preflight source/config mismatch")
    d.require(p["parent_sha256"]==c.PARENT_SHA,"wrong fixed parent")
    d.verify_unchanged(d.read_json(pair/"input_hashes.json"))
    a=pair/"A"
    train=marker(a,"training_complete.json",["final.t7","ledger.json","initial_state.json","training_trace.jsonl","presentation_counts.json","epochs.jsonl","config.json"])
    evaluation=marker(a/"evaluation","evaluation_complete.json",["samples.jsonl","result.json","input_trace.json","clean_predictions.jsonl","positions.csv"])
    covered=set(train["files"]) | {"training_complete.json","evaluation/evaluation_complete.json"} | {"evaluation/"+n for n in evaluation["files"]}
    d.require({p.relative_to(a).as_posix() for p in a.rglob("*") if p.is_file()}==covered,
              "A contains files outside completed hash inventories; stop for manual review")
    ledger=d.read_json(a/"ledger.json"); initial=d.read_json(a/"initial_state.json")
    config=d.read_json(a/"config.json")
    d.require(ledger["config"]==config["config"]==c.branch_config("A"),"A config not disabled-margin v2")
    d.require(ledger["config_sha256"]==config["sha256"]==c.object_sha(c.branch_config("A")),"A config fingerprint")
    d.require(ledger["source"]==initial["source"]==old,"A original source mismatch")
    d.require(initial["model_state_sha256"]==p["parent_state_sha256"] and initial["parent_sha256"]==c.PARENT_SHA,"A initial model mismatch")
    d.require(initial["common_config_sha256"]==c.object_sha(c.COMMON) and initial["runtime"]==p["runtime"],"A initial config/runtime")
    opt=initial["optimizer_state"]
    d.require(opt["state"]=={} and c.object_sha(opt)==initial["optimizer_state_sha256"],"A initial optimizer not empty/unaltered")
    d.require(len(opt["param_groups"])==1,"A optimizer groups")
    for key,value in {"lr":.0001,"momentum":.9,"weight_decay":.0005,"dampening":0,"nesterov":False}.items():
        d.require(opt["param_groups"][0][key]==value,"A optimizer configuration: "+key)
    def hash_ok(value): return isinstance(value,str) and len(value)==64 and all(x in "0123456789abcdef" for x in value)
    d.require(hash_ok(initial["cpu_rng_sha256"]) and initial["cuda_rng_sha256"] and all(map(hash_ok,initial["cuda_rng_sha256"])),"A missing RNG evidence")
    d.require(ledger["parent_sha256"]==c.PARENT_SHA and ledger["checkpoint_sha256"]==d.file_sha(a/"final.t7"),"A parent/model hash")
    expected_budget=dict(optimizer_steps=60000,clean_presentations=6000000,wm_presentations=120000)
    d.require(ledger["actual_budget"]==train["actual_budget"]==expected_budget,"A actual budget")
    epochs=[json.loads(x) for x in (a/"epochs.jsonl").read_text().splitlines()]
    d.require(epochs==ledger["epoch_records"] and len(epochs)==120,"A epoch records")
    schedule=schedule_function()
    positions={i:[list(range(p*200,(p+1)*200)) for p in range(16)] for i in c.ACTIVE}
    inventory=[json.loads(x) for x in (pair/"sample_inventory.jsonl").read_text().splitlines()]
    d.require(len(inventory)==19200 and len({r["file_id"] for r in inventory})==19200,"sample inventory")
    train_labels={i:[r["target_label"] for r in inventory if r["identity"]==i and r["split"]=="train"] for i in c.ACTIVE}
    counts={i:[0]*3200 for i in c.ACTIVE}
    with (a/"training_trace.jsonl").open() as f:
        for epoch in range(120):
            refs,quotas=schedule(positions,c.ACTIVE,1000,614159+epoch)
            c.validate_epoch(epochs[epoch],epoch,c.branch_config("A"),quotas)
            d.require(epochs[epoch]["epoch"]==epoch and epochs[epoch]["actual_lr"]==.0001 and epochs[epoch]["finite_losses"] is True,"epoch state")
            indices=[]; wmrefs=[]
            for batch in range(500):
                line=f.readline(); d.require(bool(line),"A trace truncated")
                r=json.loads(line)
                d.require((r["epoch"],r["clean_batch"],r["optimizer_step"])==(epoch,batch,epoch*500+batch+1),"A step sequence")
                d.require(len(r["clean_indices"])==len(r["clean_targets"])==100 and hash_ok(r["clean_tensor_sha256"]),"clean trace evidence")
                d.require(all(type(v) is int and 0<=v<10 for v in r["clean_targets"]),"invalid clean labels")
                indices.extend(r["clean_indices"])
                expected=[list(x) for x in refs[len(wmrefs):len(wmrefs)+100]] if (batch+1)%50==0 else []
                d.require(r["watermark_refs"]==expected,"A actual watermark schedule")
                d.require(r["watermark_targets"]==[train_labels[i][idx] for i,idx,pos in expected],"A actual watermark labels")
                d.require(hash_ok(r["watermark_tensor_sha256"]) if expected else r["watermark_tensor_sha256"] is None,"watermark tensor evidence")
                for i,idx,pos in expected: counts[i][idx]+=1
                wmrefs.extend(expected)
            d.require(sorted(indices)==list(range(50000)),"A full clean permutation")
            d.require(epochs[epoch]["pairing"]==dict(epoch=epoch,optimizer_steps=500,clean_order_sha256=c.object_sha(indices),watermark_order_sha256=c.object_sha(wmrefs)),"A per-epoch trace digests")
        d.require(not f.readline(),"A extra steps")
    d.require(counts==d.read_json(a/"presentation_counts.json"),"A actual presentations")
    d.require(d.file_sha(a/"training_trace.jsonl")==ledger["training_trace_sha256"],"A trace hash")
    result=d.read_json(a/"evaluation/result.json")
    d.require(result["source"]==old and result["branch"]=="A" and result["checkpoint_sha256"]==ledger["checkpoint_sha256"],"A evaluation provenance")
    d.require(result["model_state_unchanged"] is True and result["evaluation_image_forwards"]==evaluation["evaluation_image_forwards"]==29200,"A evaluation status/budget")
    d.require(result["config_sha256"]==ledger["config_sha256"] and result["calibration"]==p["calibration"],"A evaluation config/threshold")
    inputs=d.read_json(a/"evaluation/input_trace.json")
    planned=[]
    for split in ("train","query"):
        for identity in c.ACTIVE:
            rows=[r for r in inventory if r["split"]==split and r["identity"]==identity]
            d.require(len(rows)==3200,"A evaluation pool size")
            for start in range(0,3200,100):
                planned.append(dict(split=split,identity=identity,start=start,file_ids=[r["file_id"] for r in rows[start:start+100]],labels=[r["target_label"] for r in rows[start:start+100]]))
    d.require(len(inputs)==292,"A evaluation input trace count")
    for actual,expect in zip(inputs[:192],planned):
        d.require({k:v for k,v in actual.items() if k!="tensor_sha256"}==expect and hash_ok(actual["tensor_sha256"]),"A evaluation sample/order/labels trace")
    for batch,r in enumerate(inputs[192:]):
        d.require(r["split"]=="clean_test" and r["start"]==batch*100 and len(r["labels"])==100 and hash_ok(r["tensor_sha256"]),"A clean evaluation trace")
    files={str(path.resolve()):d.file_sha(path) for path in a.rglob("*") if path.is_file()}
    files.update({str((pair/name).resolve()):d.file_sha(pair/name) for name in list(pre["files"])+["preflight_complete.json"]})
    return dict(passed=True,old_pair=str(pair),old_source_root=str(source),old_source=old,
                audited_files=files,actual_A_budget=expected_budget,evaluation_image_forwards=29200,
                source_compatibility="pending exact repaired bundle and initial/input comparisons; old files never rewritten",
                limits="No model forward/deserialization; validate recorded tensor hashes, not regenerate historical augmentation; B must match these before every update")


def require_runtime_receipt(path):
    r=d.read_json(path)
    d.require(r.get("passed") is True and r.get("skipped")==0 and r.get("tests_run")==2,"CPU epoch runtime tests must execute and pass both weights (no skips)")
    d.require(r["source"]==new_source(),"runtime test receipt is for different source")
    return r


def recovery_preflight(pair,record,current):
    r=d.read_json(pair/"recovery.json")
    d.require(r["repair_source"]==current,"recovery source mismatch")
    source_compatible(record["source"],current)
    d.verify_unchanged(r["A_audit"]["audited_files"])
    old_source(Path(r["A_audit"]["old_source_root"]))
    d.require(r["runtime_tests"]["passed"] and r["runtime_tests"]["skipped"]==0 and r["runtime_tests"]["source"]==current,"runtime tests gate")
    # Copies have original bytes/metadata; no remapping of their source fields.
    for relative,h in r["copied_sha256"].items(): d.require(d.file_sha(d.contained(pair,relative))==h,"recovery copy changed: "+relative)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("runtime-tests","verify-a","prepare","train-b","evaluate-b","compare"))
    parser.add_argument("--old-pair",type=Path)
    parser.add_argument("--old-source",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--runtime-receipt",type=Path)
    args=parser.parse_args()
    if args.mode=="runtime-tests":
        d.require(not args.out.exists(),"test receipt exists; refuse overwrite")
        suite=unittest.defaultTestLoader.loadTestsFromName("tests.test_paired_epoch_runtime")
        stream=io.StringIO(); result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
        report=dict(passed=result.wasSuccessful() and not result.skipped,tests_run=result.testsRun,skipped=len(result.skipped),source=new_source(),log=stream.getvalue())
        d.write_json(args.out,report); print(stream.getvalue())
        d.require(report["passed"],"Runtime epoch tests failed or skipped; recovery blocked")
        return
    if args.mode in ("verify-a","prepare"):
        d.require(args.old_pair and args.old_source,"explicit --old-pair and --old-source required")
        pair,source=args.old_pair.resolve(),args.old_source.resolve()
        audit=audit_a(pair,source)
        if args.mode=="verify-a":
            d.require(not args.out.resolve().is_relative_to(pair) and not args.out.resolve().is_relative_to(source),"audit report must be outside historical sources/results")
            d.write_json(args.out,audit); print("A read-only audit passed. No training."); return
        d.require(args.runtime_receipt is not None,"--runtime-receipt required")
        tests=require_runtime_receipt(args.runtime_receipt)
        out=d.reserve_output(args.out,[pair,source,Path(__file__).parent])
        copied={}
        pre=d.read_json(pair/"preflight_complete.json")
        sources=[pair/name for name in list(pre["files"])+["preflight_complete.json"]]
        sources += [p for p in (pair/"A").rglob("*") if p.is_file()]
        for src in sources:
            rel=src.relative_to(pair); dst=out/rel
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,dst)
            d.require(d.file_sha(src)==d.file_sha(dst),"copy integrity failure")
            copied[rel.as_posix()]=d.file_sha(dst)
        d.write_json(out/"recovery.json",dict(recovery_version=RECOVERY_VERSION,A_audit=audit,runtime_tests=tests,
                                             repair_source=new_source(),copied_sha256=copied,
                                             cross_repair_pair=True,B_start="fixed stage2; fresh optimizer; never failed B"))
        print("Prepared new recovery directory. A copied byte-for-byte; old B retained. B NOT started.")
        return
    import paired_stage3_ablation as runner
    mode={"train-b":"train","evaluate-b":"evaluate","compare":"compare"}[args.mode]
    ns=argparse.Namespace(pair_root=str(args.out.resolve()),branch="B",mode=mode)
    getattr(runner,mode)(ns)


if __name__=="__main__": main()
