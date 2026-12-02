"""No model updates, images, datasets or GPU work in these control-flow tests."""
import argparse
import ast
import copy
import io
import importlib.util
import json
import sys
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import paired_ablation_core as c
import paired_stage3_ablation as run
import diagnose_fixed_codeword_models as d
from codeword_decision import decide_identity

ROOT = Path(c.__file__).resolve().parent


def historical_function(name):
    tree = ast.parse((ROOT/"helpers/codeword_training.py").read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    # Execute only the unchanged stdlib function; bypass helpers' eager torch import.
    namespace = dict(Mapping=dict, Any=object, Path=Path, validate_manifest=d.load_protocol().validate_manifest)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(ROOT/"helpers/codeword_training.py"), "exec"), namespace)
    return namespace[name]


class Controls(unittest.TestCase):
    def parent_fixture(self):
        path = ROOT / "reference/stage2_ledger.json"
        if not path.exists():
            path = d.one_path((ROOT/d.EXPERIMENT/"stage2/ledger").glob("*.jsonl"), "real historical ledger fixture")
        ledger = d.read_json(path)
        self.assertNotIn("parent_hash", ledger)
        manifest = d.load_protocol().build_manifest(num_stages=3, num_decoys=20,
            parent_hash="d21b9e5a9d05d70249c68371399be14ebfa1e973d1541419378f5bd9e918fbfc", seed=314159)
        entry = next(e for e in manifest["entries"] if e["identity"] == "id_1")
        self.assertEqual(entry["codeword"], ledger["codeword"])
        self.assertEqual(entry["commitment"], ledger["commitment"])
        # Metadata-only fixture based on historical save fields, not torch.load of the real model.
        metadata = {k:copy.deepcopy(ledger[k]) for k in c.PARENT_SHARED_FIELDS}
        metadata.update(parent_hash=entry["parent_hash"], actual_lr=.0001)
        return metadata, ledger, manifest

    def test_real_historical_ledger_without_protocol_parent_hash_passes(self):
        metadata, ledger, manifest = self.parent_fixture()
        before = copy.deepcopy(ledger)
        for branch in ("A", "B"):
            evidence = c.validate_parent_records(metadata, ledger, manifest)
            self.assertFalse(evidence["ledger_protocol_parent_hash_present"])
            self.assertNotEqual(evidence["protocol_parent_hash"], evidence["actual_stage2_base_checkpoint_sha256"])
            c.validate_transition(branch,c.PARENT_SHA,metadata,historical_function("validate_stage_lineage"),manifest,metadata["manifest"])
        self.assertEqual(ledger,before)

    def test_load_parent_integration_accepts_real_ledger_shape(self):
        metadata,ledger,manifest=self.parent_fixture()
        class Net: pass
        class Parallel(Net): pass
        metadata["net"]=Net()
        runtime=types.SimpleNamespace(load=Mock(return_value=metadata),nn=types.SimpleNamespace(Module=Net,DataParallel=Parallel))
        training=types.ModuleType("helpers.codeword_training")
        training.validate_stage_lineage=historical_function("validate_stage_lineage")
        audit=types.ModuleType("helpers.codeword_run_audit")
        audit.RUNTIME_FILES=tuple(ledger["source_provenance"]["runtime_sha256"])
        def sha(path):
            if Path(path).name=="parent.t7": return c.PARENT_SHA
            return ledger["source_provenance"]["runtime_sha256"][Path(path).relative_to(ROOT).as_posix()]
        with patch.dict(sys.modules,{"helpers.codeword_training":training,"helpers.codeword_run_audit":audit}), \
             patch.object(run,"file_sha",side_effect=sha),patch.object(run,"read_json",return_value=ledger):
            model,_,transition=run.load_parent(Path("parent.t7"),Path("ledger.jsonl"),manifest,Path(metadata["manifest"]),runtime,"A")
        self.assertIs(model,metadata["net"])
        self.assertFalse(transition["parent_record_evidence"]["ledger_protocol_parent_hash_present"])
        runtime.load.assert_called_once_with("parent.t7",map_location="cpu",weights_only=False)

    def test_protocol_parent_hash_and_optional_ledger_field_are_checked(self):
        metadata, ledger, manifest = self.parent_fixture()
        with self.assertRaisesRegex(ValueError,"protocol mismatch: parent_hash"):
            c.validate_parent_records({**metadata,"parent_hash":c.STAGE2_BASE_SHA},ledger,manifest)
        for value in (None,"wrong",c.STAGE2_BASE_SHA):
            with self.assertRaisesRegex(ValueError,"optional ledger protocol"):
                c.validate_parent_records(metadata,{**ledger,"parent_hash":value},manifest)
        self.assertTrue(c.validate_parent_records(metadata,{**ledger,"parent_hash":metadata["parent_hash"]},manifest)["ledger_protocol_parent_hash_present"])

    def test_actual_inheritance_rejects_wrong_hash_even_when_both_records_agree(self):
        metadata, ledger, manifest = self.parent_fixture()
        with self.assertRaisesRegex(ValueError,"inheritance"):
            c.validate_parent_records({**metadata,"base_checkpoint_sha256":"a"*64},
                                     {**ledger,"base_checkpoint_sha256":"a"*64},manifest)
        with self.assertRaisesRegex(ValueError,"base_checkpoint_sha256"):
            c.validate_parent_records(metadata,{**ledger,"base_checkpoint_sha256":"a"*64},manifest)

    def test_required_fields_cannot_pass_by_both_missing_or_null(self):
        metadata, ledger, manifest = self.parent_fixture()
        for key in c.PARENT_SHARED_FIELDS:
            for missing in (True,False):
                a,b=metadata.copy(),ledger.copy()
                if missing:
                    a.pop(key); b.pop(key)
                else:
                    a[key]=b[key]=None
                with self.subTest(key=key,missing=missing), self.assertRaisesRegex(ValueError,"missing required field: "+key):
                    c.validate_parent_records(a,b,manifest)
        for record,key in (("checkpoint","parent_hash"),("checkpoint","actual_lr"),("ledger","checkpoint_sha256")):
            a,b=metadata.copy(),ledger.copy()
            (a if record=="checkpoint" else b).pop(key)
            with self.assertRaisesRegex(ValueError,"missing required field: "+key): c.validate_parent_records(a,b,manifest)

    def test_all_refuses_failed_preflight_without_starting_or_changing_files(self):
        with tempfile.TemporaryDirectory() as temp:
            pair=Path(temp)
            failure=pair/"preflight_failure.json"
            failure.write_text('{"passed":false,"error":"v1 parent_hash"}')
            before=failure.read_bytes()
            args=argparse.Namespace(pair_root=str(pair),project_root="unused",experiment_root=None)
            with patch.object(run.subprocess,"run") as process:
                with self.assertRaisesRegex(ValueError,"no successful preflight_complete.json.*no training will start"):
                    run.run_all(args)
                process.assert_not_called()
            self.assertEqual(failure.read_bytes(),before)
            self.assertEqual(list(pair.iterdir()),[failure])

    def test_configs_differ_only_in_declared_ablation_fields(self):
        a,b = c.branch_config("A"),c.branch_config("B")
        self.assertEqual({k for k in a if a[k] != b[k]}, {"branch","margin_weight","margin_enabled"})
        self.assertEqual((a["margin"],b["margin"]),(1.,1.))
        self.assertEqual(a["clean_presentations"]+b["clean_presentations"],12000000)
        self.assertEqual(a["wm_presentations"]+b["wm_presentations"],240000)
        with self.assertRaises(ValueError): c.branch_config("C")

    def test_observation_hooks_restore_original_epoch_ast_exactly(self):
        source=(ROOT/"train_codeword.py").read_text(encoding="utf-8")
        generated=ast.parse(c.instrument_epoch(source))
        node=generated.body[-1]
        self.assertEqual(node.args.args[-1].arg,"observer")
        node.args.args.pop()
        node.args.defaults.pop()
        class Strip(ast.NodeTransformer):
            def visit_Expr(self,node):
                if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and isinstance(node.value.func.value,ast.Name) and node.value.func.value.id=="observer":
                    return None
                return node
        restored=Strip().visit(node)
        original=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==node.name)
        self.assertEqual(ast.dump(restored),ast.dump(original))
        generated_text=c.instrument_epoch(source)
        self.assertLess(generated_text.index("observer.before_update()"),generated_text.index("total_loss.backward()"))
        self.assertGreater(generated_text.index("observer.after_update()"),generated_text.index("optimizer.step()"))
        self.assertEqual(generated_text,(ROOT/"paired_epoch.py").read_text(encoding="utf-8") if (ROOT/"paired_epoch.py").exists() else generated_text)

    def test_instrumentation_refuses_unexpected_original_source(self):
        source=(ROOT/"train_codeword.py").read_text(encoding="utf-8").replace("        optimizer.step()","        optimizer.step(closure=None)")
        with self.assertRaisesRegex(ValueError,"unexpected historical"): c.instrument_epoch(source)

    def test_existing_lineage_checks_remain_active_for_both_branches(self):
        proto=d.load_protocol()
        manifest=proto.build_manifest(num_stages=3,num_decoys=2,parent_hash="a"*64,seed=314159)
        entry=next(e for e in manifest["entries"] if e["identity"]=="id_1")
        parent={**entry,"stage_epochs":120,"run_type":"black_box_codeword","margin_weight":.5,"margin":1.,
                "margin_enabled":True,"replay_mode":"uniform","replay_used":True,
                "manifest_sha256":c.MANIFEST_SHA,"active_identity_prefix":["id_0","id_1"],
                "wm_budget":1000,"manifest":str(Path("manifest.json").resolve())}
        fn=historical_function("validate_stage_lineage")
        for branch in ("A","B"):
            result=c.validate_transition(branch,c.PARENT_SHA,parent,fn,manifest,parent["manifest"])
            self.assertTrue(result["original_lineage_validator_executed"])
            for key,value in (("commitment","bad"),("parent_hash","bad"),("codeword",[0]*16),("manifest","different.json"),("stage",3),("margin_weight",0),("wm_budget",900)):
                changed={**parent,key:value}
                with self.assertRaises(ValueError,msg=key): c.validate_transition(branch,c.PARENT_SHA,changed,fn,manifest,parent["manifest"])
            with self.assertRaisesRegex(ValueError,"pinned"): c.validate_transition(branch,"bad",parent,fn,manifest,parent["manifest"])

    def test_historical_schedule_full_budget_and_coverage_without_training(self):
        fn=historical_function("make_uniform_replay_schedule")
        positions={i:[list(range(p*200,(p+1)*200)) for p in range(16)] for i in c.ACTIVE}
        counts={i:0 for i in c.ACTIVE}
        for epoch in range(120):
            a,qa=fn(positions,c.ACTIVE,1000,614159+epoch)
            b,qb=fn(positions,c.ACTIVE,1000,614159+epoch)
            self.assertEqual((a,qa),(b,qb))
            self.assertEqual(len(a),1000)
            self.assertEqual(len(set(a)),1000)
            for identity,index,pos in a:
                self.assertEqual(index//200,pos)
                counts[identity]+=1
        self.assertEqual(counts,{i:40000 for i in c.ACTIVE})

    def test_augmented_input_or_index_mismatch_is_rejected_before_update(self):
        base=c.make_step(0,0,list(range(100)),"hash",[0]*100)
        for key,value in (("clean_tensor_sha256","different"),("clean_indices",list(reversed(range(100)))),("clean_targets",[1]*100),("watermark_refs",[["id_0",0,0]]),("optimizer_step",2)):
            with self.assertRaisesRegex(ValueError,"BEFORE optimizer"): c.compare_step({**base,key:value},base)
        c.compare_step(base,copy.deepcopy(base))

    def test_observer_only_commits_after_actual_update_hook(self):
        handle=io.StringIO()
        expected=c.make_step(0,0,list(range(100)),"hash",[0]*100)
        observer=c.StepObserver(handle,io.StringIO(c.canonical(expected)+"\n"))
        observer.start_epoch(0,types.SimpleNamespace(current_indices=list(range(100))),[])
        observer.pending=expected
        observer.before_update()
        self.assertEqual(handle.getvalue(),"")
        self.assertEqual(observer.steps,0)
        observer.after_update() # only the bookkeeping hook, no optimizer exists in this test
        self.assertEqual(observer.steps,1)
        self.assertEqual(json.loads(handle.getvalue()),expected)

    def test_observer_checks_watermark_batch_and_reference_length(self):
        obs=c.StepObserver(io.StringIO(),io.StringIO(""))
        obs.start_epoch(0,None,[])
        obs.pending=c.make_step(0,0,list(range(100)),"hash",[0]*100)
        with self.assertRaisesRegex(ValueError,"ended early"): obs.before_update()
        obs.reference=None
        obs.epoch_steps=49
        obs.steps=49
        obs.pending=c.make_step(0,49,list(range(100)),"hash",[0]*100,[("id_0",0,0)],"wm",[0])
        with self.assertRaisesRegex(ValueError,"watermark schedule"): obs.before_update()

    def test_no_false_claim_all_pool_images_were_presented(self):
        result=c.coverage_metrics([dict(presentation_count=0,correct=False),dict(presentation_count=2,correct=True)])
        self.assertEqual(result["all_pool"]["accuracy"],.5)
        self.assertEqual(result["presented_at_least_once"]["accuracy"],1)
        self.assertEqual(result["never_presented"]["count"],1)
        self.assertIsNone(c.coverage_metrics([])["never_presented"]["accuracy"])

    def test_completed_branch_tamper_or_overwrite_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/"ledger.json").write_text("{}")
            c.complete_directory(root,"training_complete.json")
            c.verify_completion(root,"training_complete.json")
            with self.assertRaises(FileExistsError): c.complete_directory(root,"training_complete.json")
            (root/"ledger.json").write_text("changed")
            with self.assertRaisesRegex(ValueError,"changed"): c.verify_completion(root,"training_complete.json")

    def test_existing_A_is_not_retrained_when_B_is_incomplete(self):
        with tempfile.TemporaryDirectory() as temp:
            pair=Path(temp)
            (pair/"A/evaluation").mkdir(parents=True)
            (pair/"B").mkdir()
            calls=[]
            def checked(root,marker):
                calls.append((root.name,marker))
                if root.name=="B": raise ValueError("incomplete B")
                return {}
            args=argparse.Namespace(pair_root=str(pair),project_root="unused",experiment_root=None)
            with patch.object(run,"load_preflight",return_value={}),patch.object(run,"verify_completion",side_effect=checked),patch.object(run.subprocess,"run") as process:
                with self.assertRaisesRegex(ValueError,"incomplete B"):run.run_all(args)
                process.assert_not_called()
            self.assertIn(("A","training_complete.json"),calls)

    def test_parent_paths_reject_ambiguity_without_time_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/"stage2/checkpoint").mkdir(parents=True)
            (root/"stage2/checkpoint/a.t7").write_text("fixture")
            (root/"stage2/checkpoint/b.t7").write_text("fixture")
            with self.assertRaisesRegex(ValueError,"exactly one"):run.parent_paths(root)

    def test_unified_decision_is_not_distance_only(self):
        registry=[dict(identity="id_0",codeword=[0]*16),dict(identity="id_1",codeword=[1]*16)]
        threshold=dict(threshold=14,threshold_comparator="strict_lt")
        result=decide_identity([2]+[0]*15,registry,["id_0","id_1"],threshold)
        self.assertTrue(result["distance_based_acceptance"])
        self.assertFalse(result["single_identity_accepted"])
        self.assertEqual(result["cryptographic_binding_status"],"unverified")

    def test_nonfinite_losses_rejected_but_low_accuracy_is_not_a_gate(self):
        positions={i:[list(range(p*200,(p+1)*200)) for p in range(16)] for i in c.ACTIVE}
        _,quota=historical_function("make_uniform_replay_schedule")(positions,c.ACTIVE,1000,614159)
        stats=dict(n_clean_batches=500,n_clean_samples=50000,n_wm_samples=1000,mixed_steps=10,
                   wm_budget=1000,wm_bn_policy="freeze_bn_stats",replay_mode="uniform",replay_used=True,
                   active_identity_prefix=c.ACTIVE,margin_weight=0.,margin=1.,margin_enabled=False,
                   clean_loss_mean=1.,wm_loss_mean=2.,wm_loss_total=2000.,wm_margin_loss_mean=0.,wm_margin_loss_total=0.,
                   identity_sample_counts=quota["identity_budget_quotas"],identity_budget_quotas=quota["identity_budget_quotas"],
                   identity_position_sample_counts=quota["identity_position_quotas"],identity_position_quotas=quota["identity_position_quotas"],
                   clean_train_accuracy=0.,wm_symbol_accuracy=0.)
        c.validate_epoch(stats,0,c.branch_config("A"),quota)
        with self.assertRaisesRegex(ValueError,"nonfinite"):
            c.validate_epoch({**stats,"clean_loss_mean":float("nan")},0,c.branch_config("A"),quota)


class NumericRNGDataset:
    """Scalar numeric fixtures only, no images or image tensors."""
    def __len__(self): return 500
    def __getitem__(self,index):
        import random
        import numpy as np
        import torch
        return torch.tensor([index,random.random(),np.random.random(),torch.rand(()).item()],dtype=torch.float64),index%10


@unittest.skipUnless(all(importlib.util.find_spec(n) for n in ("torch","numpy")),"torch/numpy unavailable; worker RNG runtime test not executed locally")
class WorkerRNG(unittest.TestCase):
    def test_actual_loader_inputs_independent_of_main_model_rng_consumption(self):
        import torch
        def collect(consume):
            loader=run.make_clean_loader(NumericRNGDataset(),7,torch)
            result=[]
            for inputs,targets in loader:
                result.append((loader.current_indices,c.tensor_sha(inputs),targets.tolist()))
                if consume:
                    torch.rand(1007) # emulate arbitrary extra model-side RNG usage, no model update
            return result
        self.assertEqual(collect(False),collect(True))


if __name__=="__main__":
    unittest.main()
