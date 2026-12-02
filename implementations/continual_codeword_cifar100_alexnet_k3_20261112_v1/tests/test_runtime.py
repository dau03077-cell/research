"""Executed CPU tensor tests. No experiment data, keys, checkpoints or image files."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
from torch.nn import functional as F
from models import ContinualAlexNet
from method.common import state_sha, tensor_sha, seal, verify, sha, write
from method.core import (feature_logits, proxy_losses, apply_patch, quantize, normalize_pixels,
                         freeze, trigger_step, mixed_update, make_optimizer, load_model)
from method.protocol import initial_patches, background, trigger_batch, png_bytes, decode, decide
from method.data import load_embed
from method.pipeline import parent, asset_bank, config, FIXED
from method.legacy import make_uniform_replay_schedule, watermark_margin_loss


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.bn = nn.BatchNorm2d(8)
        self.linear = nn.Linear(8, 10)

    def extract_features(self, x):
        return self.bn(self.conv(x)).tanh().mean((2,3))

    def forward(self, x):
        return self.linear(self.extract_features(x))


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(1234)

    def test_alexnet_actual_feature_interface_and_reload(self):
        model = ContinualAlexNet(100).eval()
        x = torch.randn(2,3,32,32)
        with torch.no_grad():
            f, z = feature_logits(model,x)
            self.assertTrue(torch.equal(z,model(x)))
        self.assertEqual(f.shape,(2,4096))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'synthetic.pt'
            torch.save({'state_dict':model.state_dict(),'stage':1},path)
            reload, meta = load_model(path)
            reload.eval()
            self.assertEqual(state_sha(reload),state_sha(model))
            with torch.no_grad():
                self.assertTrue(torch.equal(reload(x),z))
                reload.linear.weight.zero_(); reload.linear.bias.zero_()
            exact_path=Path(d)/'synthetic_exact.pt'
            torch.save({'state_dict':reload.state_dict()},exact_path)
            deployed,_=load_model(exact_path)
            from method.pipeline import Top1Oracle
            predictions=Top1Oracle(deployed)(x)
            decision=decide([predictions for _ in range(16)], [dict(identity='fixture',codeword=[0]*16)], ['fixture'])
            self.assertEqual(decision['accepted_identity'],'fixture')

    def test_formulas_and_each_loss_gradient_on_actual_features(self):
        model = Tiny().eval()
        x = torch.randn(4,3,32,32)
        f,z = feature_logits(model,x)
        bank = F.normalize(torch.randn(26,8),dim=1)
        ids = torch.tensor([10,11,12,13])
        y = torch.tensor([1,2,3,4])
        a,b = proxy_losses(f,bank,ids)
        u = F.normalize(f,dim=1)
        self.assertTrue(torch.allclose(a,(-torch.log_softmax(u@bank.T/.1,1)[torch.arange(4),ids]).mean()))
        self.assertTrue(torch.allclose(b,((u-bank[ids])**2).sum(1).mean()))
        for loss in (a,b,F.cross_entropy(z,y),watermark_margin_loss(z,y,1.)):
            grad = torch.autograd.grad(loss,model.conv.weight,retain_graph=True)[0]
            self.assertTrue(torch.isfinite(grad).all() and grad.norm()>0)
        self.assertIsNone(bank.grad)

    def test_full_mixed_update_matches_manual_and_bn_budget(self):
        model = Tiny()
        reference = copy.deepcopy(model)
        optimizer, opt2 = make_optimizer(model),make_optimizer(reference)
        bank = F.normalize(torch.randn(42,8),dim=1)
        bank_before = tensor_sha(bank)
        x,y = torch.randn(4,3,32,32),torch.tensor([1,2,3,4])
        wx,wy,ids = torch.randn(4,3,32,32),torch.tensor([5,6,7,8]),torch.tensor([10,25,26,41])
        events=[]
        result=mixed_update(model,optimizer,(x,y),(wx,wy,ids),bank,lambda e,m,p:events.append(e))
        # Independent composition of all five objective terms, not an AST/import test.
        reference.train(); opt2.zero_grad()
        cz=reference(x)
        reference.bn.eval()
        features=reference.extract_features(wx)
        wz=reference.linear(features)
        reference.bn.train()
        u=F.normalize(features,dim=1)
        a=F.cross_entropy(u@bank.T/.1,ids)
        b=(u-bank[ids]).square().sum(1).mean()
        competitor=wz.clone(); competitor.scatter_(1,wy[:,None],float('-inf'))
        margin=(1.-wz.gather(1,wy[:,None]).squeeze(1)+competitor.max(1).values).clamp_min(0).mean()
        loss=F.cross_entropy(cz,y)+F.cross_entropy(wz,wy)+.1*a+.1*b+.5*margin
        loss.backward(); opt2.step()
        for k,v in model.state_dict().items():
            self.assertTrue(torch.allclose(v,reference.state_dict()[k],atol=1e-7,rtol=1e-6),k)
        self.assertEqual(model.bn.num_batches_tracked.item(),1)
        self.assertEqual(events,['before_step','after_step'])
        self.assertEqual((result['clean_presentations'],result['wm_presentations'],result['optimizer_steps']),(4,4,1))
        self.assertAlmostEqual(result['total'],sum(result[k+'_weighted'] for k in ('clean_ce','wm_ce','psp','tpa','margin')),places=5)
        self.assertEqual(tensor_sha(bank),bank_before)
        self.assertIsNone(bank.grad)
        clean=mixed_update(model,optimizer,(x,y))
        self.assertEqual(clean['wm_presentations'],0)
        self.assertEqual(model.bn.num_batches_tracked.item(),2)

    def test_trigger_gradient_and_frozen_old_assets(self):
        g0=freeze(Tiny())
        old_hash=state_sha(g0)
        fixed=F.normalize(torch.randn(26,8),dim=1)
        fixed_hash=tensor_sha(fixed)
        patches=nn.Parameter(initial_patches('01'*32))
        new=nn.Parameter(F.normalize(torch.randn(16,8),dim=1))
        patch_before=tensor_sha(patches); new_before=tensor_sha(new)
        opt=torch.optim.Adam([patches,new],lr=.01)
        bg,pos,refs=trigger_batch('01'*32,'synthetic','id_1',0,1,4,'cpu')
        result=trigger_step(g0,bg,pos,patches,new,fixed,opt)
        self.assertGreater(result['patch_grad_norm'],0)
        self.assertGreater(result['proxy_grad_norm'],0)
        self.assertNotEqual(tensor_sha(patches),patch_before)
        self.assertNotEqual(tensor_sha(new),new_before)
        self.assertEqual(state_sha(g0),old_hash)
        self.assertEqual(tensor_sha(fixed),fixed_hash)
        self.assertTrue(all(p.grad is None for p in g0.parameters()))
        self.assertTrue(((patches>=0)&(patches<=1)).all())
        self.assertTrue(torch.allclose(new.norm(dim=1),torch.ones(16)))

    def test_domain_patch_quantization_and_no_query_optimizer_access(self):
        patches=initial_patches('01'*32)
        other=initial_patches('02'*32)
        self.assertFalse(torch.equal(patches,other)) # independent even with identical target labels
        hashes=set()
        for split in ('trigger_opt','embed_train','dev_query','final_query'):
            bg=background('01'*32,'fixture','id_0',split,0,0)
            hashes.add(tensor_sha(bg))
            pixels=quantize(apply_patch(bg[None].float()/255,patches,torch.tensor([0])))[0]
            self.assertTrue(torch.equal(pixels[:,10:22,10:22],quantize(patches[0])))
            mask=torch.ones_like(bg,dtype=torch.bool);mask[:,10:22,10:22]=False
            self.assertTrue(torch.equal(bg[mask],pixels[mask]))
            self.assertTrue(torch.equal(decode(png_bytes(pixels)),pixels)) # memory only, no image files
        self.assertEqual(len(hashes),4)
        for split in ('dev_query','final_query','trigger_opt','unregistered_query'):
            with self.assertRaises(ValueError):
                load_embed([dict(split=split,kind='legal')],Path('does-not-exist'))

    def test_uniform_budget_and_proxy_numbering(self):
        for stage in (1,2,3,5):
            positions={'id_%d'%i:[list(range(p*200,(p+1)*200)) for p in range(16)] for i in range(stage)}
            schedule,q=make_uniform_replay_schedule(positions,list(positions),1000,614159)
            self.assertEqual(len(schedule),1000)
            self.assertEqual(sum(q['identity_budget_quotas'].values()),1000)
            for ident,quotas in q['identity_position_quotas'].items():
                self.assertLessEqual(max(quotas)-min(quotas),1)
            self.assertEqual(len({10+16*int(i[3:])+p for i,idx,p in schedule}),16*stage)
        with self.assertRaises(ValueError):
            proxy_losses(torch.randn(2,8),torch.randn(26,8),torch.tensor([9,26]))

    def test_cross_stage_frozen_assets_and_illegal_parent(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            reference=root/'references';reference.mkdir()
            torch.save(F.normalize(torch.randn(10,8),dim=1),reference/'clean_proxies.pt');seal(reference,reference_forward_presentations=10)
            hashes=[]
            for stage in (1,2):
                asset=root/('stage_%d'%stage)/'assets';asset.mkdir(parents=True)
                record=dict(stage=stage,identity='id_%d'%(stage-1),patches=initial_patches(('%02d'%stage)*32),proxies=F.normalize(torch.randn(16,8),dim=1))
                torch.save(record,asset/'registered.pt');seal(asset)
                hashes.append(sha(asset/'registered.pt'))
                bank=asset_bank(root,stage,'cpu')
                self.assertEqual(bank.shape,(10+16*stage,8))
                self.assertFalse(bank.requires_grad)
                model=Tiny(); opt=make_optimizer(model)
                # Old and new IDs actually participate after reloading all registered assets.
                ids=torch.tensor([10,10+16*(stage-1)])
                mixed_update(model,opt,(torch.randn(2,3,32,32),torch.tensor([0,1])),
                             (torch.randn(2,3,32,32),torch.tensor([2,3]),ids),bank)
                self.assertEqual(hashes[0],sha(root/'stage_1/assets/registered.pt'))
            training=root/'stage_1/training';training.mkdir()
            torch.save({'state_dict':Tiny().state_dict()},training/'final.pt')
            seal(training,stage=1,run_id='fixture',checkpoint_sha256=sha(training/'final.pt'))
            ev=root/'stage_1/evaluation';ev.mkdir();seal(ev)
            header={'config':{'K':3},'run_id':'fixture'}
            path,h=parent(root,header,2)
            self.assertEqual(h,sha(path))
            with self.assertRaises(ValueError):
                parent(root,dict(header,run_id='wrong'),2)
            with path.open('ab') as f:f.write(b'corrupt')
            with self.assertRaises(ValueError):parent(root,header,2)

    def test_top1_only_truth_blind_ties_and_scope(self):
        registry=[dict(identity='id_0',codeword=[0]*16),dict(identity='id_1',codeword=[1]*16)]
        self.assertEqual(decide([[0,1]]*16,registry,['id_0'])['accepted_identity'],'id_0')
        self.assertIsNone(decide([[1]]*16,registry,['id_0'])['accepted_identity'])
        self.assertIsNone(decide([[2]]*16,registry,['id_0','id_1'])['accepted_identity'])
        with self.assertRaises(ValueError):decide([[.1]]*16,registry,['id_0'])
        # CIFAR-100: a top-1 class outside the 10 symbol classes is a legal observation that can
        # never match a codeword symbol; classes outside 0..99 are rejected as malformed input.
        self.assertEqual(decide([[0,0,57]]*16,registry,['id_0'])['accepted_identity'],'id_0')
        self.assertIsNone(decide([[57,57,0]]*16,registry,['id_0'])['accepted_identity'])
        with self.assertRaises(ValueError):decide([[100]]*16,registry,['id_0'])
        from method.pipeline import Top1Oracle
        class ClassifierOnly(nn.Module):
            def forward(self,x):return torch.zeros(len(x),10)
        oracle=Top1Oracle(ClassifierOnly())
        groups=[oracle(torch.zeros(2,3,32,32)) for _ in range(16)]
        self.assertEqual(decide(groups,registry,['id_0'])['accepted_identity'],'id_0')

    def test_failure_directory_retained_and_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'failed';root.mkdir()
            with self.assertRaisesRegex(ValueError,'Incomplete directory retained'):
                verify(root)
            self.assertTrue(root.is_dir())
            write(root/'record.json',{'x':1});seal(root);verify(root)
            (root/'record.json').write_text('{}')
            with self.assertRaises(ValueError):verify(root)

    def test_three_stage_real_pipeline_with_synthetic_tensor_io(self):
        """Exercise production prepare/train/evaluate control flow, not mocks of updates.

        Only external data IO/model architecture are synthetic; no PNG files created.
        Production trigger optimization, losses, SGD, lineage, sealing and eval execute.
        """
        import method.pipeline as pipeline
        from method.protocol import codeword
        from method.common import digest, canonical
        with tempfile.TemporaryDirectory() as d:
            run=Path(d)
            params=dict(FIXED)
            params.update(epochs=1,clean_per_epoch=20,wm_per_epoch=20,batch=2,
                          trigger_updates=1,trigger_per_position=1,samples_per_position=2,
                          reference_per_class=1,init_per_position=1,quantized_check_per_position=2)
            cfg=dict(K=3,profile='technical',parameters=params,
                     evaluation_splits=['dev_query','final_query','unregistered_query'])
            keys={'id_%d'%i:('%02d'%(i+1))*32 for i in range(3)}
            registry=[dict(identity=i,codeword=codeword(k),stage=n+1,key_fingerprint=digest(bytes.fromhex(k)),
                           commitment='synthetic',previous_commitment='synthetic',protocol_parent_hash='synthetic') for n,(i,k) in enumerate(keys.items())]
            m0=run/'synthetic_m0.pt';torch.save({'state_dict':Tiny().state_dict()},m0)
            header=dict(config=cfg,config_sha256=digest(canonical(cfg)),run_id='synthetic',registry=registry,
                        source={'synthetic':True},m0=str(m0),cifar_directory='not-read')
            reference=run/'references';reference.mkdir()
            torch.save(F.normalize(torch.randn(10,8),dim=1),reference/'clean_proxies.pt');seal(reference,reference_forward_presentations=10)
            def synthetic_load(path,device='cpu'):
                raw=torch.load(path,weights_only=True);model=Tiny().to(device)
                model.load_state_dict(raw['state_dict']);return model,raw
            all_rows=[]
            tensor_by_id={}
            for n in range(3):
                ident='id_%d'%n
                for split in ('embed_train','dev_query','final_query'):
                    for pos in range(16):
                        for i in range(2):
                            fid='%s/%s/%d/%d'%(ident,split,pos,i)
                            tensor_by_id[fid]=torch.randn(3,32,32)
                            all_rows.append(dict(file_id=fid,identity=ident,position=pos+1,sample_index=i,
                                                 split=split,kind='legal',target_label=registry[n]['codeword'][pos],proxy_id=10+n*16+pos))
            class FakeClean(torch.utils.data.Dataset):
                def __init__(self,*args):self.targets=[i%10 for i in range(100)]
                def __len__(self):return 100
                def __getitem__(self,i):return torch.full((3,32,32),i/100),self.targets[i],i
            original_parent=pipeline.parent
            def fixture_parent(r,h,s):
                return (m0,sha(m0)) if s==1 else original_parent(r,h,s)
            with patch.object(pipeline,'load_checked_run',return_value=(run,header,cfg,{'legal':keys})), \
                 patch.object(pipeline,'references',return_value=None), \
                 patch.object(pipeline,'load_model',side_effect=synthetic_load), \
                 patch.object(pipeline,'parent',side_effect=fixture_parent), \
                 patch.object(pipeline,'CleanDataset',FakeClean), \
                 patch.object(pipeline,'inventories',side_effect=lambda r,s:[x for x in all_rows if int(x['identity'][3:])<s]), \
                 patch.object(pipeline,'load_embed',side_effect=lambda rows,r:torch.stack([tensor_by_id[x['file_id']] for x in rows])), \
                 patch.object(pipeline,'load_input',side_effect=lambda row,r:tensor_by_id[row['file_id']]):
                for stage in (1,2,3):
                    pipeline.prepare_trigger(run,stage,'cpu')
                    pipeline.train_stage(run,stage,'cpu')
                    pipeline.evaluate(run,stage,'cpu')
                    trained=verify(run/('stage_%d'%stage)/'training')
                    self.assertEqual(trained['actual_budget'],dict(clean_presentations=20,wm_presentations=20,optimizer_steps=10))
                    result=__import__('json').loads((run/('stage_%d'%stage)/'evaluation/result.json').read_text())
                    self.assertTrue(result['parameters_and_bn_unchanged'])
                    # Synthetic data seal; actual file generation is intentionally excluded from this tensor test.
                    data_dir=run/('stage_%d'%stage)/'data';data_dir.mkdir();seal(data_dir)
                first=sha(run/'stage_1/assets/registered.pt')
                pipeline.prepare_trigger(run,3,'cpu') # verify-only completed stage
                self.assertEqual(first,sha(run/'stage_1/assets/registered.pt'))
                self.assertFalse(list(run.rglob('*.png')))
                pipeline.finish_chain(run,'cpu')
                self.assertTrue(verify(run)['chain_complete'])
                budget=__import__('json').loads((run/'actual_budget.json').read_text())
                self.assertEqual(budget['embedding_clean_presentations'],60)
                (run/'stage_3/training/complete.json').unlink() # synthetic failure fixture only
                with patch.object(pipeline,'mixed_update') as update:
                    with self.assertRaisesRegex(ValueError,'Incomplete directory retained'):
                        pipeline.train_stage(run,3,'cpu')
                    update.assert_not_called()
                self.assertTrue((run/'stage_3/training/final.pt').is_file())
                # Failed training directory must stop before any optimizer work.
                broken=run/'stage_4/training';broken.mkdir(parents=True)
                with self.assertRaises(ValueError):verify(broken)

    def test_loaded_label_semantics_independent_of_hashes(self):
        import json
        import method.pipeline as pipeline
        from method.protocol import RULE_SHA
        with tempfile.TemporaryDirectory() as d:
            run=Path(d); root=run/'stage_1/data'; folder=root/'embed_train/id_0';folder.mkdir(parents=True)
            rows=[dict(file_id='fixture/%d'%p,identity='id_0',kind='legal',split='embed_train',
                       position=p+1,sample_index=0,target_label=p%10,proxy_id=10+p) for p in range(16)]
            (root/'inventory.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            write(root/'manifest.json',dict(stage=1,rule_sha256=RULE_SHA,inventory_sha256=sha(root/'inventory.jsonl'),
                                           registry=[dict(identity='id_0',codeword=[p%10 for p in range(16)])]))
            write(folder/'labels.json',[p%10 for p in range(16)])
            seal(root)
            self.assertEqual(len(pipeline.inventories(run,1)),16)
            labels=[p%10 for p in range(16)];labels[0]=9
            (folder/'labels.json').write_text(json.dumps(labels))
            # Even if a file-integrity wrapper reports success, wrong label semantics must fail.
            with patch.object(pipeline,'verify',return_value={'passed':True}):
                with self.assertRaisesRegex(ValueError,'Loaded label'):
                    pipeline.inventories(run,1)

    def test_locked_configs_and_budgets(self):
        from method.common import SOURCE
        from method.core import warm_epochs, stage_lr
        for k in (3,5,10):
            c=config(SOURCE/'configs'/('k%d.json'%k))
            self.assertEqual(c['parameters'],FIXED)
            p=c['parameters']
            self.assertEqual(p['clean_per_epoch']*p['epochs']*k,6000000*k)
            # 40 warm epochs carry clean updates only: 80 watermark epochs per stage.
            self.assertEqual(warm_epochs(p),40)
            self.assertEqual(p['wm_per_epoch']*(p['epochs']-warm_epochs(p))*k,80000*k)
            self.assertLess(stage_lr(p,0),.0002)                     # ramp starts near lr_final
            self.assertAlmostEqual(stage_lr(p,2*500-1),.01)          # ramp peak
            self.assertAlmostEqual(stage_lr(p,40*500-1),.0001,places=6)  # cosine end of warm
            for step in (40*500, 80*500, 120*500-1):                 # every watermark step
                self.assertEqual(stage_lr(p,step),.0001)
        self.assertEqual(config(SOURCE/'configs/technical.json')['parameters']['mixed_steps'],10)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'bad.json'
            c=config(SOURCE/'configs/k3.json');c['parameters']['margin_weight']=.6
            write(path,c)
            with self.assertRaisesRegex(ValueError,'Locked config changed'):config(path)

    def test_init_reference_artifacts_and_full_run_gate(self):
        import method.pipeline as pipeline
        from method.common import SOURCE
        with tempfile.TemporaryDirectory() as d:
            project=Path(d);model=Tiny();m0=project/'synthetic_m0.pt'
            torch.save({'state_dict':model.state_dict()},m0)
            source={'synthetic':True}; env={'synthetic':'cpu'}
            rt=project/'tests.json';write(rt,dict(passed=True,skipped=0,source=source))
            pre=project/'preflight.json'
            write(pre,dict(passed=True,source=source,runtime_tests_sha256=sha(rt),project=str(project.resolve()),
                           inputs={str(m0):sha(m0)},environment=env,m0=str(m0),cifar_directory='not-read'))
            class FakeClean:
                targets=[i%10 for i in range(100)]
                def __init__(self,*args):pass
                def __getitem__(self,i):return torch.ones(3,32,32)*i/100,self.targets[i],i
            with patch.object(pipeline,'source_record',return_value=source), \
                 patch.object(pipeline,'environment',return_value=env), \
                 patch.object(pipeline,'M0_SHA',sha(m0)), \
                 patch.object(pipeline,'load_model',return_value=(model,{})), \
                 patch.object(pipeline,'CleanDataset',FakeClean):
                run=project/'runs/technical'
                pipeline.init_run(run,SOURCE/'configs/technical.json',project,'cpu',rt,pre)
                pipeline.references(run,'cpu')
                record=verify(run/'references')
                self.assertEqual(record['reference_forward_presentations'],20)
                ref=torch.load(run/'references/clean_proxies.pt',weights_only=True)
                self.assertEqual(ref.shape,(10,8))
                self.assertTrue(torch.allclose(ref.norm(dim=1),torch.ones(10)))
                with self.assertRaisesRegex(ValueError,'Full run requires'):
                    pipeline.init_run(project/'runs/formal',SOURCE/'configs/k3.json',project,'cpu',rt,pre)
                self.assertFalse((project/'runs/formal').exists())
                with self.assertRaises(FileExistsError):
                    pipeline.init_run(run,SOURCE/'configs/technical.json',project,'cpu',rt,pre)
                (run/'private/keys.json').write_text('{}')
                with self.assertRaisesRegex(ValueError,'Private key artifact changed'):
                    pipeline.load_checked_run(run,'cpu')


if __name__ == '__main__':
    unittest.main()
