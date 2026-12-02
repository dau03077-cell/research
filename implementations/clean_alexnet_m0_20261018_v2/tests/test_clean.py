"""Executed CPU tests; no CIFAR training or persistent model assets."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torchvision import transforms
from models import ContinualAlexNet,ARCHITECTURE
from models.alexnet import AlexNet
from models.adapter import FLAGS,validate_state
from common import ROOT,sha,read,state_sha,seed_all,verify,write
from data import transform,MEAN,STD,cifar_directory
import train_clean as train
from background import supervise

class Synthetic(torch.utils.data.Dataset):
    def __init__(self,count):
        g=torch.Generator().manual_seed(5)
        self.x=torch.randn(count,3,32,32,generator=g);self.y=torch.arange(count)%10
    def __len__(self):return len(self.y)
    def __getitem__(self,i):return self.x[i],int(self.y[i]),i

class CleanTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2);seed_all(314159)

    def test_exact_architecture_initialization_and_preprocessing(self):
        upstream=read(ROOT/'audit/UPSTREAM.json')
        for name in ('models/alexnet.py','models/layers/conv2d.py','models/layers/passportconv2d_private.py'):
            self.assertEqual(sha(ROOT/name),upstream['ext3200'][name])
        seed_all(314159);a=AlexNet(3,10,FLAGS)
        seed_all(314159);b=ContinualAlexNet()
        self.assertEqual(state_sha(a),state_sha(b))
        self.assertEqual(b.classifier.in_features,4096)
        image=Image.fromarray(np.arange(32*32*3,dtype=np.uint8).reshape(32,32,3))
        expected=transforms.Compose([transforms.RandomCrop(32,padding=4),transforms.RandomHorizontalFlip(),
                                     transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
        seed_all(7);x=transform(True)(image)
        seed_all(7);y=expected(image)
        self.assertTrue(torch.equal(x,y))
        self.assertTrue(torch.equal(transform(False)(image),transform(False)(image)))
        self.assertEqual(train.config(),train.FIXED)
        self.assertEqual(train.FIXED['epochs']*train.FIXED['train_count'],10000000)
        self.assertEqual(10000000//train.FIXED['batch_size'],100000)
        self.assertEqual(train.FIXED['scheduler'],'warmup_cosine')
        self.assertAlmostEqual(train.lr_at_step(train.FIXED,0),.03/2500,places=12)
        self.assertAlmostEqual(train.lr_at_step(train.FIXED,2500),.03,places=12)
        self.assertAlmostEqual(train.lr_at_step(train.FIXED,99999),0.,places=6)

    def test_actual_clean_update_matches_manual_ce_and_sgd(self):
        model=ContinualAlexNet();other=copy.deepcopy(model)
        opt=train.make_optimizer(model,train.FIXED);ref=train.make_optimizer(other,train.FIXED)
        x=torch.randn(2,3,32,32);y=torch.tensor([3,9]);before=state_sha(model);events=[]
        result=train.clean_update(model,opt,x,y,lambda e,m:events.append(e))
        other.train();ref.zero_grad(set_to_none=True);loss=F.cross_entropy(other(x),y);loss.backward();ref.step()
        self.assertAlmostEqual(result['loss'],float(loss.detach()),places=6)
        self.assertEqual(state_sha(model),state_sha(other));self.assertNotEqual(before,state_sha(model))
        self.assertGreater(result['gradient_norm'],0);self.assertEqual(result['presentations'],2)
        self.assertEqual(events,['before_step','after_step']);self.assertEqual(result['optimizer_steps'],1)

    def test_nonfinite_loss_stops_before_optimizer_update(self):
        model=ContinualAlexNet();opt=train.make_optimizer(model,train.FIXED)
        with patch.object(opt,'step',wraps=opt.step) as step:
            with self.assertRaisesRegex(ValueError,'Nonfinite clean loss'):
                train.clean_update(model,opt,torch.full((2,3,32,32),float('nan')),torch.tensor([0,1]))
            step.assert_not_called()

    def test_strict_reload_rejects_wrong_state_and_alias(self):
        state=ContinualAlexNet().state_dict()
        reloaded=validate_state(state);self.assertEqual(state_sha(reloaded),state_sha(validate_state(state)))
        for bad in ({'linear.weight':torch.zeros(10,512)},dict(state,**{'classifier.weight':torch.zeros(10,512)}),
                    dict(state,**{'features.4.weight':state['features.4.weight']+1})):
            with self.assertRaises(ValueError):validate_state(bad)

    def test_production_engine_budget_reload_eval_pending_contract_and_refusal(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'run';cfg=dict(train.FIXED,epochs=2,train_count=4,test_count=3,batch_size=2)
            # Hash-verified source snapshot is real; tiny synthetic datasets are the only engine substitutions.
            src=train.source_record();provenance=dict(source=src,synthetic_test=True)
            checks=[]
            result=train.execute_training(out,cfg,Synthetic(4),Synthetic(3),'cpu',provenance,lambda:checks.append(True))
            self.assertEqual(result['actual_budget']['train_presentations'],8)
            self.assertEqual(result['actual_budget']['optimizer_steps'],4)
            self.assertEqual(result['actual_budget']['evaluation_forward_presentations'],3)
            self.assertTrue(result['strict_reload_passed']);self.assertEqual(checks,[True])
            self.assertTrue(read(out/'evaluation/result.json')['parameters_and_bn_unchanged'])
            initial=torch.load(out/'initial_random.pt',weights_only=True)
            final=torch.load(out/'final_m0.pt',weights_only=True)
            self.assertNotEqual(state_sha(validate_state(initial['state_dict'])),state_sha(validate_state(final['state_dict'])))
            self.assertEqual(final['epoch'],2);self.assertEqual(final['watermark_training_presentations'],0)
            self.assertFalse(any(k in final for k in ('stage','active_prefix','registry','passport_kwargs')))
            contract=train.write_pending_contract(out);c=read(contract)
            self.assertEqual(c['status'],'pending_manual_review');self.assertFalse(c['owner_attests_unwatermarked'])
            for p,h in c['evidence_sha256'].items():self.assertEqual(sha(p),h)
            self.assertEqual(set(c['required_evidence_roles']),{'source','config','training_log','completion'})
            self.assertEqual(c['checkpoint_sha256'],sha(out/'final_m0.pt'));verify(out)
            with self.assertRaises(FileExistsError):train.write_pending_contract(out)
            with patch.object(train,'clean_update') as update:
                with self.assertRaises(FileExistsError):train.execute_training(out,cfg,Synthetic(4),Synthetic(3),'cpu',provenance,lambda:None)
                update.assert_not_called()
            with (out/'epochs.jsonl').open('a') as f:f.write('{}\n')
            with self.assertRaises(ValueError):verify(out)
            self.assertFalse(list(Path(d).rglob('*.png')))

    def test_readonly_preflight_and_directory_errors(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);record=root/'tests.json';out=root/'preflight.json'
            seed_all(314159);env=train.environment('cpu')
            write(record,dict(passed=True,skipped=0,source=train.source_record(),environment=env))
            with patch.object(torch.cuda,'is_available',return_value=True), \
                 patch.object(train,'environment',return_value=env), \
                 patch.object(train,'cifar_directory',return_value=(root,{})), \
                 patch.object(train,'ContinualAlexNet',side_effect=AssertionError('preflight must not initialize or forward')):
                train.preflight(root,record,out)
                self.assertTrue(read(out)['no_forward'])
                with self.assertRaisesRegex(ValueError,'refusing overwrite'):train.preflight(root,record,out)
            with self.assertRaisesRegex(ValueError,'missing or ambiguous'):cifar_directory(root)
            (root/'data_batch_1').touch();(root/'cifar-10-batches-py').mkdir();(root/'cifar-10-batches-py/data_batch_1').touch()
            with self.assertRaisesRegex(ValueError,'missing or ambiguous'):cifar_directory(root)

    def test_background_real_subprocess_exit_log_and_no_restart(self):
        with tempfile.TemporaryDirectory() as d:
            for number,code in enumerate((0,7)):
                job=Path(d)/str(number);job.mkdir()
                command=[sys.executable,'-c',f'print("synthetic subprocess"); raise SystemExit({code})']
                result=supervise(job,command,lambda:{'synthetic':True})
                self.assertEqual(result,code);r=read(job/'exit.json')
                self.assertEqual(r['process_exit_code'],code);self.assertEqual(r['passed'],code==0)
                self.assertEqual(r['log_sha256'],sha(job/'training.log'))
                with self.assertRaisesRegex(ValueError,'refusing restart'):supervise(job,command,lambda:{})
            job=Path(d)/'bad_completion';job.mkdir()
            def reject():raise ValueError('synthetic missing completion')
            self.assertEqual(supervise(job,[sys.executable,'-c','pass'],reject),1)
            self.assertFalse(read(job/'exit.json')['passed'])

if __name__=='__main__':unittest.main()
