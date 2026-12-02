import ast
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import paired_ablation_core as c
import paired_recovery as r
import diagnose_fixed_codeword_models as d

ROOT=Path(__file__).resolve().parents[1]


class RecoveryControls(unittest.TestCase):
    def test_extract_global_dependencies_include_margin_and_reject_unknown(self):
        source=(ROOT/'train_codeword.py').read_text(encoding='utf-8')
        fixed=c.instrument_epoch(source)
        self.assertIn('watermark_forward, watermark_margin_loss)',fixed)
        bad=source.replace('        optimizer.step()','        unseen_runtime_dependency()\n        optimizer.step()')
        with self.assertRaisesRegex(ValueError,'unresolved.*unseen_runtime_dependency'):c.instrument_epoch(bad)

    def test_initial_compatibility_permits_only_source_field(self):
        old={'version':'old'}; new={'version':'repair'}
        a={'source':old,'model':'hash','optimizer':{},'rng':'seed','runtime':{'gpu':'x'}}
        b={**copy.deepcopy(a),'source':new}
        with patch.object(r,'contract',return_value={'old_bundle':old}),patch.object(r,'new_source',return_value=new):
            r.initial_compatible(a,b)
            for key in ('model','optimizer','rng','runtime'):
                with self.subTest(key=key),self.assertRaisesRegex(ValueError,'initial model'):
                    r.initial_compatible(a,{**b,key:'changed'})
            with self.assertRaisesRegex(ValueError,'A source'):r.initial_compatible({**a,'source':new},b)
            with self.assertRaisesRegex(ValueError,'B source'):r.initial_compatible(a,{**b,'source':{'version':'other'}})

    def test_incomplete_A_stops_before_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with self.assertRaises(FileNotFoundError):r.marker(root,'training_complete.json',['final.t7'])

    def test_marker_requires_all_mandatory_hashes_and_detects_tamper(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); (root/'final.t7').write_bytes(b'fixture')
            c.complete_directory(root,'training_complete.json')
            with self.assertRaisesRegex(ValueError,'missing required hashes'):r.marker(root,'training_complete.json',['ledger.json'])
            r.marker(root,'training_complete.json',['final.t7'])
            (root/'final.t7').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'changed'):r.marker(root,'training_complete.json',['final.t7'])

    def test_skipped_or_other_source_runtime_tests_do_not_unlock_recovery(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'receipt.json'
            with patch.object(r,'new_source',return_value={'version':'new'}):
                for receipt in ({'passed':False,'skipped':2,'tests_run':2},
                                {'passed':True,'skipped':0,'tests_run':2,'source':{'version':'old'}}):
                    path.write_text(json.dumps(receipt))
                    with self.assertRaises(ValueError):r.require_runtime_receipt(path)
                path.write_text(json.dumps({'passed':True,'skipped':0,'tests_run':2,'source':{'version':'new'}}))
                r.require_runtime_receipt(path)

    def test_repaired_epoch_body_and_A_disabled_path_unchanged(self):
        contract_path=ROOT/'RECOVERY_CONTRACT.json'
        if not contract_path.exists():self.skipTest('packaged repair contract only')
        record=d.read_json(contract_path)
        self.assertEqual(set(record['allowed_changed_files']),{'paired_epoch.py','paired_ablation_core.py','paired_stage3_ablation.py'})
        node=ast.parse((ROOT/'paired_epoch.py').read_text()).body[-1]
        calls=[n for n in ast.walk(node) if isinstance(n,ast.If) and isinstance(n.test,ast.Subscript) and ast.unparse(n.test)=="margin_config['margin_enabled']"]
        self.assertEqual(len(calls),1)
        self.assertIn('watermark_margin_loss',ast.unparse(calls[0]))


if __name__=='__main__':unittest.main()
