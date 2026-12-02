"""Fixed clean-only plan. Public CLI has no hyperparameter or initialization overrides."""
import argparse
import math
import shutil
import unittest
from pathlib import Path
import torch
from torch.nn import functional as F
from models import ContinualAlexNet,ARCHITECTURE
from models.adapter import validate_state
from common import (ROOT,EXPERIMENT,require,read,write,append,sha,digest,canonical,tensor_sha,
                    state_sha,seal,verify,source_record,seed_all,environment)
from data import CleanDataset,cifar_directory,MEAN,STD

FIXED=dict(experiment=EXPERIMENT,architecture=ARCHITECTURE,seed=314159,batch_size=100,epochs=200,
           train_count=50000,test_count=10000,lr=.03,momentum=.9,weight_decay=.0005,scheduler='warmup_cosine',
           warmup_epochs=5,label_smoothing=.1,
           loss='cross_entropy_only',initialization='seeded_original_ext3200_constructor_no_checkpoint',
           normalization=dict(mean=list(MEAN),std=list(STD)),
           train_transform=['RandomCrop(32,padding=4)','RandomHorizontalFlip(p=0.5)','ToTensor','Normalize'],
           test_transform=['ToTensor','Normalize'],checkpoint_selection='fixed_final_epoch_200',
           test_evaluation='once_after_fixed_final_checkpoint',watermark_training_presentations=0)

def config():
    cfg=read(ROOT/'config.json');require(cfg==FIXED,'Locked clean M0 configuration changed');return cfg

def runtime_tests(output):
    require(not Path(output).exists(),'Test output exists; refusing overwrite')
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test_*.py',top_level_dir=str(ROOT))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    seed_all(314159)
    record=dict(passed=result.wasSuccessful() and not result.skipped,tests_run=result.testsRun,
                skipped=len(result.skipped),errors=len(result.errors),failures=len(result.failures),
                source=source_record(),environment=environment('cpu'),scope='synthetic CPU updates only; no real M0 training')
    write(output,record);require(record['passed'],'Runtime tests failed')

def preflight(project,tests,output):
    require(not Path(output).exists(),'Preflight output exists; refusing overwrite')
    cfg=config();src=source_record();test=read(tests)
    require(test['passed'] is True and test['skipped']==0 and test['source']==src,'Matching successful CPU tests required')
    seed_all(cfg['seed']);cpu_env=environment('cpu')
    for key in ('python','torch','torchvision','numpy','pillow','cuda'):
        require(test['environment'][key]==cpu_env[key],'Test/runtime environment differs: '+key)
    require(torch.cuda.is_available(),'CUDA unavailable; no CPU formal training fallback')
    project=Path(project).resolve()
    directory,inputs=cifar_directory(project/'data/cifar-10-python/cifar-10-python')
    write(output,dict(passed=True,project=str(project),source=src,config=cfg,
                      config_sha256=sha(ROOT/'config.json'),environment=environment('cuda'),
                      cifar_directory=str(directory),data_sha256=inputs,runtime_tests_path=str(Path(tests).resolve()),
                      runtime_tests_sha256=sha(tests),no_forward=True,no_model_initialized=True,
                      no_training=True,watermark_assets_accessed=False))

def make_optimizer(model,cfg):
    return torch.optim.SGD(model.parameters(),lr=cfg['lr'],momentum=cfg['momentum'],weight_decay=cfg['weight_decay'])

LR_LOG=[]  # (global optimizer step, lr actually applied) for audit; never used for selection

def lr_at_step(cfg,step):
    """Linear warmup over warmup_epochs, then cosine decay to zero over the remaining epochs."""
    steps_per_epoch=cfg['train_count']//cfg['batch_size']
    warm=max(1,cfg['warmup_epochs']*steps_per_epoch);total=cfg['epochs']*steps_per_epoch
    if warm>=total:warm=max(1,total//2)  # tiny synthetic configs only; the locked formal plan is 2500/100000
    if step<warm:return cfg['lr']*(step+1)/warm
    progress=(step-warm)/(total-warm)
    return cfg['lr']*.5*(1.+math.cos(math.pi*progress))

def apply_lr(optimizer,cfg,step):
    lr=lr_at_step(cfg,step)
    for group in optimizer.param_groups:group['lr']=lr
    LR_LOG.append((step,lr));return lr

def clean_update(model,optimizer,x,y,observer=None,label_smoothing=0.):
    model.train();optimizer.zero_grad(set_to_none=True)
    z=model(x);loss=F.cross_entropy(z,y,label_smoothing=label_smoothing)
    require(bool(torch.isfinite(loss)),'Nonfinite clean loss; stop before update')
    loss.backward()
    gradients=[p.grad for p in model.parameters() if p.requires_grad]
    require(gradients and all(g is not None for g in gradients),'Missing trainable parameter gradient')
    require(bool(torch.stack([torch.isfinite(g).all() for g in gradients]).all()),'Nonfinite gradient; stop before update')
    norm=torch.stack([g.detach().square().sum() for g in gradients]).sum().sqrt()
    require(bool(torch.isfinite(norm)),'Nonfinite gradient norm')
    if observer:observer('before_step',model)
    optimizer.step()
    require(bool(torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all()),'Nonfinite updated parameters')
    if observer:observer('after_step',model)
    return dict(loss=float(loss.detach()),correct=int((z.argmax(1)==y).sum()),presentations=len(y),
                optimizer_steps=1,gradient_norm=float(norm),finite=True)

def evaluate(model,dataset,out,device,batch):
    require(not Path(out).exists(),'Evaluation output exists')
    Path(out).mkdir();before=state_sha(model);model.eval()
    count=correct=0;loss_sum=0.
    with (Path(out)/'top1.jsonl').open('x') as log,(Path(out)/'inputs.jsonl').open('x') as inputs,torch.inference_mode():
        for x,y,indices in torch.utils.data.DataLoader(dataset,batch_size=batch,shuffle=False,num_workers=0):
            x,y=x.to(device),y.to(device);z=model(x)
            loss=F.cross_entropy(z,y,reduction='sum')
            require(bool(torch.isfinite(z).all() and torch.isfinite(loss)),'Nonfinite evaluation')
            pred=z.argmax(1);correct+=int((pred==y).sum());count+=len(y);loss_sum+=float(loss)
            append(inputs,dict(indices=indices.tolist(),input_sha256=tensor_sha(x)))
            for i,t,p in zip(indices.tolist(),y.tolist(),pred.tolist()):append(log,dict(index=i,target=t,prediction=p))
    require(state_sha(model)==before,'Evaluation changed parameters/BN')
    result=dict(correct=correct,count=count,accuracy=correct/count,mean_cross_entropy=loss_sum/count,
                evaluation_forward_presentations=count,parameters_and_bn_unchanged=True,
                checkpoint_selection='fixed final epoch; evaluation cannot select checkpoint')
    write(Path(out)/'result.json',result);return result

def execute_training(out,cfg,train_data,test_data,device,provenance,final_check):
    """Production engine. Only tests call it with tiny synthetic datasets/configs."""
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    require(len(train_data)==cfg['train_count'] and len(test_data)==cfg['test_count'],'Dataset size mismatch')
    require(len(train_data)%cfg['batch_size']==0,'Training batch must divide dataset')
    write(out/'config.json',cfg);write(out/'provenance.json',provenance)
    sources=out/'source';sources.mkdir()
    for name in provenance['source']['files']:
        target=sources/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
        require(sha(target)==provenance['source']['files'][name],'Source snapshot mismatch: '+name)
    shutil.copyfile(ROOT/'SOURCE_MANIFEST.json',sources/'SOURCE_MANIFEST.json')
    seed_all(cfg['seed'])
    rng_before=tensor_sha(torch.get_rng_state())
    model=ContinualAlexNet().to(device) # Explicit seeded random initialization; never load any M0 or stage asset.
    initial=state_sha(model);optimizer=make_optimizer(model,cfg)
    require(not optimizer.state,'Initial optimizer state must be empty')
    torch.save(dict(architecture=ARCHITECTURE,state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                    initialization=cfg['initialization']),out/'initial_random.pt')
    write(out/'initialization.json',dict(architecture=ARCHITECTURE,seed=cfg['seed'],initial_state_sha256=initial,
          checkpoint_sha256=sha(out/'initial_random.pt'),rng_before_constructor_sha256=rng_before,
          rng_after_constructor_sha256=tensor_sha(torch.get_rng_state()),optimizer_initial_state_empty=True,
          constructor='Original ext3200 AlexNet; ConvBlock original initialization; Passport conv Kaiming fan_out ReLU, scale=1,bias=0; classifier PyTorch Linear.reset_parameters',
          source_checkpoint=None,watermark_assets_loaded=False,optimizer=str(optimizer)))
    total=steps=0;first_update=None
    with (out/'steps.jsonl').open('x') as log,(out/'epochs.jsonl').open('x') as epochs:
        for epoch in range(cfg['epochs']):
            generator=torch.Generator().manual_seed(cfg['seed']+epoch)
            indices=torch.randperm(len(train_data),generator=generator).tolist()
            loader=torch.utils.data.DataLoader(torch.utils.data.Subset(train_data,indices),batch_size=cfg['batch_size'],shuffle=False,num_workers=0)
            ep_count=ep_steps=ep_correct=0;ep_loss=0.
            for batch,(x,y,ids) in enumerate(loader):
                events=[]
                def observer(event,m):
                    events.append(event)
                    if steps==0:
                        first_states[event]=state_sha(m)
                first_states={}
                x,y=x.to(device),y.to(device)
                apply_lr(optimizer,cfg,steps)
                values=clean_update(model,optimizer,x,y,observer,label_smoothing=cfg['label_smoothing'])
                require(events==['before_step','after_step'],'Update callback missing')
                if steps==0:
                    require(first_states['before_step']!=first_states['after_step'] and values['gradient_norm']>0,'No actual first optimizer update')
                    first_update=dict(**first_states,gradient_norm=values['gradient_norm'],passed=True)
                    write(out/'first_update.json',first_update)
                append(log,dict(epoch=epoch+1,batch=batch,indices=ids.tolist(),targets=y.tolist(),
                                input_sha256=tensor_sha(x),lr=optimizer.param_groups[0]['lr'],**values))
                ep_count+=values['presentations'];ep_steps+=1;ep_correct+=values['correct'];ep_loss+=values['loss']*len(y)
                total+=len(y);steps+=1
            require(ep_count==len(train_data) and ep_steps==len(train_data)//cfg['batch_size'],'Epoch budget mismatch')
            append(epochs,dict(epoch=epoch+1,presentations=ep_count,optimizer_steps=ep_steps,
                               mean_train_loss=ep_loss/ep_count,online_augmented_train_correct=ep_correct,
                               online_augmented_train_count=ep_count,lr=optimizer.param_groups[0]['lr'],
                               full_index_order_sha256=digest(canonical(indices))))
            print(f'epoch={epoch+1}/{cfg["epochs"]} loss={ep_loss/ep_count:.6f} correct={ep_correct}/{ep_count} presentations={total} steps={steps}',flush=True)
    require(total==cfg['epochs']*cfg['train_count'] and steps==total//cfg['batch_size'],'Final training budget mismatch')
    final_state=state_sha(model)
    payload=dict(architecture=ARCHITECTURE,state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                 clean_training=True,watermark_training_presentations=0,epoch=cfg['epochs'],
                 experiment=EXPERIMENT,config_sha256=sha(out/'config.json'),initial_state_sha256=initial,
                 train_presentations=total,optimizer_steps=steps,source_manifest_sha256=provenance['source']['manifest_sha256'])
    torch.save(payload,out/'final_m0.pt')
    raw=torch.load(out/'final_m0.pt',map_location='cpu',weights_only=True)
    reloaded=validate_state(raw['state_dict'])
    require(state_sha(reloaded)==final_state,'Strict final checkpoint reload mismatch')
    del model,optimizer
    result=evaluate(reloaded.to(device),test_data,out/'evaluation',device,cfg['batch_size'])
    require(result['count']==cfg['test_count'],'Evaluation denominator mismatch')
    budget=dict(train_presentations=total,optimizer_steps=steps,watermark_training_presentations=0,
                evaluation_forward_presentations=result['count'],evaluation_excluded_from_training=True)
    write(out/'actual_budget.json',budget)
    final_check() # Recheck immutable source, data, preflight and runtime evidence after work.
    # Completion covers actual source snapshots, initialization, model, losses, traces and evaluation.
    seal(out,architecture=ARCHITECTURE,checkpoint_sha256=sha(out/'final_m0.pt'),state_sha256=final_state,
         actual_budget=budget,strict_reload_passed=True,first_actual_update_verified=first_update['passed'],
         manual_review_passed=False,selection='fixed final epoch only')
    return verify(out)

def write_pending_contract(out):
    out=Path(out).resolve();complete=verify(out)
    # Outside the sealed evidence directory: no completion/contract hash cycle.
    target=out.parent/(out.name+'_pending_contract.json')
    evidence={str(out/name):value for name,value in complete['files'].items()}
    evidence[str(out/'complete.json')]=sha(out/'complete.json')
    cfg=read(out/'config.json')
    write(target,dict(status='pending_manual_review',architecture=ARCHITECTURE,
          checkpoint=str(out/'final_m0.pt'),checkpoint_sha256=sha(out/'final_m0.pt'),
          owner_attests_unwatermarked=False,watermark_training_presentations=0,
          dataset='CIFAR-10',num_classes=10,input_shape=[3,32,32],normalization=cfg['normalization'],review_note='',
          required_evidence_roles=dict(source=str(out/'source/SOURCE_MANIFEST.json'),config=str(out/'config.json'),
                                       training_log=str(out/'epochs.jsonl'),completion=str(out/'complete.json')),
          evidence_sha256=evidence,
          note='Generated evidence is not human approval; create a separate reviewed contract after inspection. Never edit sealed historical records.'))
    return target

def train(project,out,preflight_path):
    project=Path(project).resolve();out=Path(out).resolve()
    require(out.is_relative_to(project/'m0_runs') and out!=project/'m0_runs','Output must be new project/m0_runs child')
    require(not out.exists(),'Output already exists; retained without overwrite or restart')
    require(not (out.parent/(out.name+'_pending_contract.json')).exists(),'Pending contract already exists')
    cfg=config();src=source_record();pre=read(preflight_path);pre_hash=sha(preflight_path)
    require(pre['passed'] is True and pre['source']==src and pre['config']==cfg and pre['config_sha256']==sha(ROOT/'config.json'),'Preflight/source/config mismatch')
    require(pre['project']==str(project),'Wrong preflight project')
    seed_all(cfg['seed']);require(torch.cuda.is_available(),'CUDA unavailable')
    require(environment('cuda')==pre['environment'],'Preflight/runtime environment differs')
    def check():
        require(source_record()==src,'Source changed')
        require(sha(preflight_path)==pre_hash,'Preflight record changed')
        require(sha(pre['runtime_tests_path'])==pre['runtime_tests_sha256'],'Runtime test record changed')
        for p,h in pre['data_sha256'].items():require(sha(p)==h,'CIFAR input changed: '+p)
    check()
    directory,inputs=cifar_directory(project/'data/cifar-10-python/cifar-10-python')
    require(str(directory)==pre['cifar_directory'] and inputs==pre['data_sha256'],'CIFAR path/content mismatch')
    training=CleanDataset(directory,True,True);test=CleanDataset(directory,False,False)
    provenance=dict(source=src,data_sha256=inputs,environment=environment('cuda'),preflight=pre,
                    preflight_sha256=pre_hash,random_initialization_only=True,watermark_assets_accessed=False)
    execute_training(out,cfg,training,test,'cuda',provenance,check)
    contract=write_pending_contract(out)
    print('Clean M0 complete; manual review still pending:',contract,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['test','preflight','train','verify'])
    p.add_argument('--project',default='/root/autodl-tmp/WatermarkNN')
    p.add_argument('--tests');p.add_argument('--output');p.add_argument('--preflight');p.add_argument('--run')
    a=p.parse_args()
    if a.command=='test':require(a.output,'--output required');return runtime_tests(a.output)
    if a.command=='preflight':require(a.tests and a.output,'--tests --output required');return preflight(a.project,a.tests,a.output)
    if a.command=='verify':require(a.run,'--run required');r=verify(a.run);print('Verified clean M0 artifacts:',r['checkpoint_sha256']);return
    require(a.run and a.preflight,'--run --preflight required');return train(a.project,a.run,a.preflight)

if __name__=='__main__':main()
