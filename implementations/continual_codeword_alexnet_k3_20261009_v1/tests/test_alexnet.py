"""AlexNet integration and fail-closed provenance tests; synthetic tensors only."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
from torch.nn import functional as F
from models import ContinualAlexNet, ARCHITECTURE
from models.alexnet import AlexNet
from models.adapter import FLAGS, validate_state
from method.common import SOURCE, sha, read, write, state_sha, seal, verify
from method.core import MEAN, STD, make_optimizer, mixed_update
from method.m0 import validate_m0


class AlexNetTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(9123)

    def test_exact_ext3200_architecture_and_source(self):
        provenance=read(SOURCE/'audit/BASELINE_PROVENANCE.json')
        for name in ('models/alexnet.py','models/layers/conv2d.py','models/layers/passportconv2d_private.py'):
            self.assertEqual(sha(SOURCE/name),provenance['fedipr_sources'][name])
        original=AlexNet(3,10,FLAGS).eval()
        adapted=ContinualAlexNet().eval()
        adapted.load_state_dict(original.state_dict(),strict=True)
        self.assertEqual(list(dict(original.named_parameters())),list(dict(adapted.named_parameters())))
        self.assertEqual(original.state_dict().keys(),adapted.state_dict().keys())
        self.assertFalse(any(k.startswith('linear.') for k in adapted.state_dict()))
        with torch.no_grad():
            x=torch.randn(3,3,32,32)
            self.assertTrue(torch.equal(original(x),adapted(x)))
            self.assertTrue(torch.equal(original(x),adapted.linear(adapted.extract_features(x))))

    def test_strict_loading_rejects_incompatible_and_alias_conflicts(self):
        state=ContinualAlexNet().state_dict()
        self.assertEqual(state_sha(validate_state(state)),state_sha(validate_state({'module.'+k:v for k,v in state.items()})))
        invalid=[{'linear.weight':torch.zeros(10,512)},
                 {k:v for k,v in state.items() if k!='classifier.bias'},
                 dict(state,**{'classifier.bias':torch.zeros(11)}),
                 dict(state,**{'classifier.bias':state['classifier.bias'].double()}),
                 dict(state,**{'classifier.bias':torch.full((10,),float('nan'))}),
                 dict(state,**{'features.4.weight':state['features.4.weight']+1}),
                 dict(state,**{'module.classifier.bias':state['classifier.bias']})]
        for fixture in invalid:
            with self.subTest(keys=len(fixture)), self.assertRaises(ValueError):validate_state(fixture)

    def test_actual_alexnet_mixed_update_manual_equivalence_and_bn(self):
        model=ContinualAlexNet(); manual=copy.deepcopy(model)
        opt=make_optimizer(model); manual_opt=make_optimizer(manual)
        bank=F.normalize(torch.randn(58,4096),dim=1)
        before=state_sha(model)
        x,wx=torch.randn(2,3,32,32),torch.randn(2,3,32,32)
        y,wy,ids=torch.tensor([1,2]),torch.tensor([3,4]),torch.tensor([10,57])
        events=[]
        result=mixed_update(model,opt,(x,y),(wx,wy,ids),bank,lambda event,*_:events.append(event))
        manual.train(); manual_opt.zero_grad()
        clean=F.cross_entropy(manual(x),y)
        bns=[m for m in manual.modules() if isinstance(m,nn.BatchNorm2d)]
        for m in bns:m.eval()
        f=manual.extract_features(wx); z=manual.classifier(f)
        for m in bns:m.train()
        u=F.normalize(f,dim=1); normalized_bank=F.normalize(bank,dim=1)
        psp=F.cross_entropy(u@normalized_bank.T/.1,ids)
        tpa=(u-normalized_bank[ids]).square().sum(1).mean()
        competitor=z.clone();competitor.scatter_(1,wy[:,None],float('-inf'))
        margin=(1-z.gather(1,wy[:,None]).squeeze(1)+competitor.max(1).values).clamp_min(0).mean()
        loss=clean+F.cross_entropy(z,wy)+.1*psp+.1*tpa+.5*margin
        loss.backward(); manual_opt.step()
        self.assertAlmostEqual(result['total'],float(loss.detach()),places=5)
        for k,v in model.state_dict().items():
            self.assertTrue(torch.allclose(v,manual.state_dict()[k],atol=1e-7,rtol=1e-6),k)
        self.assertNotEqual(state_sha(model),before)
        self.assertEqual(events,['before_step','after_step'])
        self.assertEqual(len(bns),3)
        for m in model.modules():
            if isinstance(m,nn.BatchNorm2d):self.assertEqual(m.num_batches_tracked.item(),1)
        self.assertIsNone(bank.grad)
        from method.pipeline import Top1Oracle
        snapshot=state_sha(model)
        Top1Oracle(model)(wx)
        self.assertEqual(snapshot,state_sha(model))

    def test_m0_contract_accepts_reviewed_synthetic_fixture_and_rejects_changes(self):
        # Synthetic fixture validates contract mechanics, NOT any real clean M0.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); m0=root/'fixture.pt'
            torch.save({'state_dict':ContinualAlexNet().state_dict(),'architecture':ARCHITECTURE},m0)
            evidence={}
            roles={}
            for role in ('source','config','training_log','completion'):
                p=root/(role+'.txt');p.write_text('synthetic unit-test fixture only')
                evidence[str(p)]=sha(p);roles[role]=str(p)
            c=dict(status='reviewed_clean_m0',architecture=ARCHITECTURE,owner_attests_unwatermarked=True,
                   watermark_training_presentations=0,normalization=dict(mean=list(MEAN),std=list(STD)),
                   dataset='CIFAR-10',num_classes=10,input_shape=[3,32,32],review_note='synthetic test only',
                   checkpoint=str(m0),checkpoint_sha256=sha(m0),evidence_sha256=evidence,required_evidence_roles=roles)
            contract=root/'contract.json';write(contract,c)
            self.assertEqual(validate_m0(contract)['checkpoint_sha256'],sha(m0))
            bad=[dict(c,status='unreviewed'),dict(c,watermark_training_presentations=1),
                 dict(c,normalization=dict(mean=[0,0,0],std=[1,1,1])),dict(c,required_evidence_roles={}),
                 dict(c,checkpoint_sha256='0'*64),dict(c,owner_attests_unwatermarked=False)]
            for i,fixture in enumerate(bad):
                p=root/f'bad_{i}.json';write(p,fixture)
                with self.assertRaises(ValueError):validate_m0(p)
            torch.save({'state_dict':ContinualAlexNet().state_dict(),'stage':2},m0)
            c['checkpoint_sha256']=sha(m0);p=root/'watermarked.json';write(p,c)
            with self.assertRaisesRegex(ValueError,'Watermark/stage'):validate_m0(p)

    def test_missing_clean_m0_blocks_preflight_without_forward_or_output(self):
        import run_continual as entry
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);test=root/'tests.json';output=root/'preflight.json'
            env={k:'synthetic' for k in ('python','torch','torchvision','numpy','pillow','cuda')}
            write(test,dict(passed=True,skipped=0,source={},environment=env))
            with patch.object(entry,'source_record',return_value={}),patch.object(entry,'environment',return_value=env), \
                 patch.object(ContinualAlexNet,'forward',side_effect=AssertionError('must not forward')):
                with self.assertRaisesRegex(ValueError,'BLOCKED'):
                    entry.preflight(root,'cuda',test,output,SOURCE/'M0_CONTRACT_BLOCKED.json')
            self.assertFalse(output.exists())
            self.assertFalse((root/'runs').exists())

    def test_full_evaluation_48_positions_9600_denominator(self):
        import method.pipeline as p
        # Production aggregation with a deterministic synthetic classifier; actual
        # AlexNet eval immutability is separately exercised above and across stages.
        class LabelOracle(nn.Module):
            def forward(self,x):
                return F.one_hot(x[:,0,0,0].long(),10).float()
        class FakeClean:
            def __init__(self,*_):pass
            def __getitem__(self,i):return torch.full((3,32,32),float(i%10)),i%10,i
        registry=[dict(identity=f'id_{i}',codeword=[i]*16) for i in range(3)]
        rows=[dict(file_id=f'{split}/{i}/{pos}/{n}',identity=f'id_{i}',position=pos+1,
                   sample_index=n,kind='legal',split=split,target_label=i)
              for split in ('dev_query','final_query') for i in range(3) for pos in range(16) for n in range(200)]
        rows += [dict(file_id=f'unknown/{pos}/{n}',identity='unknown_0',position=pos+1,
                      sample_index=n,kind='unregistered',split='unregistered_query',target_label=9)
                 for pos in range(16) for n in range(200)]
        with tempfile.TemporaryDirectory() as d:
            run=Path(d);training=run/'stage_3/training';training.mkdir(parents=True)
            (training/'final.pt').write_bytes(b'synthetic classifier fixture; no model checkpoint')
            model=LabelOracle();seal(training,state_sha256=state_sha(model))
            header=dict(cifar_directory='synthetic',registry=registry,source={},run_id='fixture')
            cfg=dict(profile='full',evaluation_splits=['dev_query','final_query','unregistered_query'])
            with patch.object(p,'load_checked_run',return_value=(run,header,cfg,{})), \
                 patch.object(p,'load_model',return_value=(model,{})),patch.object(p,'CleanDataset',FakeClean), \
                 patch.object(p,'inventories',return_value=rows), \
                 patch.object(p,'load_input',side_effect=lambda r,_:torch.full((3,32,32),float(r['target_label']))):
                p.evaluate(run,3,'cpu')
            result=read(run/'stage_3/evaluation/result.json')
            final=[r for r in result['identities'] if r['split']=='final_query']
            self.assertEqual(sum(sum(x['count'] for x in r['positions']) for r in final),9600)
            self.assertEqual(sum(len(r['positions']) for r in final),48)
            self.assertEqual(sum(r['correct_identity'] for r in final),3)
            self.assertEqual(result['ordinary_count'],10000)
            self.assertEqual(result['ordinary_correct'],10000)
            self.assertEqual(result['unregistered_trials'],1)
            self.assertEqual(result['unregistered_false_acceptances'],0)
            self.assertTrue(result['parameters_and_bn_unchanged'])
            verify(run/'stage_3/evaluation')


if __name__=='__main__':unittest.main()
