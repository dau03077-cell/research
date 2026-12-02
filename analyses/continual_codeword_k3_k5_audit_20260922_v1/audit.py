"""Read-only downloaded result audit. No models constructed; no forward/optimizer.

CPU weights_only tensor deserialization and existing PNG decoding only. Never parse
private keys: their bytes are streamed through SHA256 just like sealed files.
"""
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SOURCE = ROOT / 'implementations/continual_codeword_20260918_v1'
M0 = 'd21b9e5a9d05d70249c68371399be14ebfa1e973d1541419378f5bd9e918fbfc'
SERVER = '/root/autodl-tmp/WatermarkNN/'
CHECKS, FILES, MARKERS, ISSUES, EXTERNAL = [], [], [], [], []
STAGES, IDENTITIES, POSITIONS, BUDGETS, LOSSES = [], [], [], [], []
BEFORE, RUNS, HEADERS = {}, {}, {}


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def read(p):
    if 'private' in Path(p).parts:
        raise ValueError('Private key parsing prohibited')
    return json.loads(Path(p).read_text(encoding='utf-8'))


def lines(p):
    if 'private' in Path(p).parts:
        raise ValueError('Private key parsing prohibited')
    with Path(p).open(encoding='utf-8') as f:
        for n,line in enumerate(f,1):
            try:
                yield json.loads(line)
            except Exception:
                raise ValueError('Invalid/truncated JSONL at %s line %d' % (p,n)) from None


def canon(v):
    return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def objsha(v):
    return hashlib.sha256(canon(v)).hexdigest()


def save(name,v):
    with (OUT/name).open('x',encoding='utf-8') as f:
        json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')


def csvsave(name,rows,fields=None):
    with (OUT/name).open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields or list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def req(ok,msg):
    if not ok:raise ValueError(msg)


def eq(a,b,msg):
    if isinstance(a,float) or isinstance(b,float):req(math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-9),msg)
    else:req(a==b,msg)


def record(k,stage,section,fn):
    try:
        value=fn()
        CHECKS.append(dict(K=k,stage=stage,section=section,status='PASS',detail=''))
        print('PASS K=%s stage=%s %s'%(k,stage,section),flush=True)
        return value
    except Exception as exc:
        # No exception can contain private contents because private files are never parsed.
        CHECKS.append(dict(K=k,stage=stage,section=section,status='FAIL',detail=str(exc)))
        print('FAIL K=%s stage=%s %s: %s'%(k,stage,section,str(exc)),flush=True)
        return None


def safe(root,relative):
    p=(root/relative).resolve()
    req(p.is_relative_to(root.resolve()),'Unsafe marker/reference path')
    return p


def snapshot(root):
    paths=sorted(p for p in root.rglob('*') if p.is_file())
    def one(p):
        try:return p.relative_to(root).as_posix(),dict(sha256=sha(p),bytes=p.stat().st_size)
        except OSError:return p.relative_to(root).as_posix(),dict(sha256=None,bytes=None)
    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(pool.map(one,paths))


def file_audit(k,r):
    snap=snapshot(r);BEFORE[k]=snap
    root=read(r/'complete.json')
    expected=root['files']
    for rel in sorted(set(expected)|set(snap)):
        actual=snap.get(rel,{})
        status=('LOCAL_ROOT_MARKER' if rel=='complete.json' else 'MISSING' if rel not in snap
                else 'UNREADABLE' if actual['sha256'] is None else 'EXTRA' if rel not in expected
                else 'MATCH' if expected[rel]==actual['sha256'] else 'SHA256_MISMATCH')
        row=dict(K=k,relative_path=rel,local_path=str(r/rel),server_relative_path='runs/'+r.name+'/'+rel,
                 expected_sha256=expected.get(rel,''),actual_sha256=actual.get('sha256',''),
                 bytes=actual.get('bytes',''),status=status,private_content='not_parsed' if rel.startswith('private/') else '')
        FILES.append(row)
        if status not in ('MATCH','LOCAL_ROOT_MARKER'):ISSUES.append(row)
    markers=['complete.json','references/complete.json']+[f'stage_{s}/{part}/complete.json' for s in range(1,k+1) for part in ('assets','data','training','evaluation')]
    required={'actual_budget.json','config.json','init_complete.json','run.json','private/keys.json',
              'references/clean_proxies.pt','references/inputs.jsonl',*markers}
    for s in range(1,k+1):
        for part,names in {
            'assets':['registered.pt','registration.json','init_inputs.json','optimization.jsonl','quantized_inputs.jsonl'],
            'data':['manifest.json','inventory.jsonl'],
            'training':['epochs.jsonl','final.pt','initial.json','presentation_counts.json','steps.jsonl'],
            'evaluation':['ordinary_top1.jsonl','ordinary_inputs.jsonl','top1_samples.jsonl','inputs.jsonl','result.json']}.items():
            required.update(f'stage_{s}/{part}/{n}' for n in names)
        for split,ident in [('trigger_opt',f'id_{s-1}'),('embed_train',f'id_{s-1}'),('dev_query',f'id_{s-1}'),('final_query',f'id_{s-1}'),('unregistered_query',f'unknown_{s-1}')]:
            base=f'stage_{s}/data/{split}/{ident}'
            required.add(base+'/labels.json')
            required.update(base+f'/pos_{p:02d}_sample_{i:03d}.png' for p in range(16) for i in range(200))
    for rel in sorted(required-set(snap)):
        if rel not in expected:
            row=dict(K=k,relative_path=rel,local_path=str(r/rel),server_relative_path='runs/'+r.name+'/'+rel,
                     expected_sha256='',actual_sha256='',bytes='',status='REQUIRED_MISSING',private_content='')
            ISSUES.append(row);FILES.append(row)
    for name in markers:
        def marker():
            m=read(r/name);req(m['passed'] is True,'Completion not passed')
            base=(r/name).parent
            expected_abs={safe(base,rel).relative_to(r).as_posix():h for rel,h in m['files'].items()}
            prefix=base.relative_to(r).as_posix()
            actual={rel for rel in snap if (prefix=='.' or rel.startswith(prefix+'/')) and rel!=name}
            missing=set(expected_abs)-actual;extra=actual-set(expected_abs)
            wrong=[rel for rel,h in expected_abs.items() if rel in snap and snap[rel]['sha256']!=h]
            MARKERS.append(dict(K=k,marker=name,expected_files=len(expected_abs),missing=len(missing),extra=len(extra),hash_mismatches=len(wrong),
                                status='PASS' if not (missing or extra or wrong) else 'FAIL'))
            req(not(missing or extra or wrong),f'Marker mismatch missing={len(missing)} extra={len(extra)} hash={len(wrong)}')
        record(k,0,name,marker)
    eq(root['K'],k,'Root K');eq(root['profile'],'full','Root full');req(root['chain_complete'],'Root chain incomplete')
    req(required.issubset(snap),'Missing required artifacts')
    return snap


def tensors():
    # Restricted tensor-only deserialization, never instantiate a model or import training package.
    import torch
    torch.set_num_threads(2)
    return torch


def tsha(t):
    a=t.detach().cpu().contiguous()
    return hashlib.sha256(canon([str(a.dtype),list(a.shape)])+a.numpy().tobytes()).hexdigest()


def statehash(state):return objsha({key:tsha(v) for key,v in state.items()})


def header_audit(k,r):
    h=read(r/'run.json');HEADERS[k]=h
    eq(sha(r/'run.json'),read(r/'init_complete.json')['run_sha256'],'Header init seal')
    eq(h['run_id'],read(r/'complete.json')['run_id'],'Root run ID')
    eq(read(r/'config.json'),h['config'],'Config header')
    eq(objsha(h['config']),h['config_sha256'],'Config canonical SHA')
    eq(h['config'],read(SOURCE/f'configs/k{k}.json'),'Locked shipped full config')
    eq(h['source']['manifest_sha256'],sha(SOURCE/'SOURCE_MANIFEST.json'),'Source manifest')
    source=read(SOURCE/'SOURCE_MANIFEST.json')
    eq(h['source']['files'],source['files'],'Source file records')
    for relative,expected in source['files'].items():
        eq(sha(SOURCE/relative),expected,'Source bytes '+relative)
        EXTERNAL.append(dict(K=k,reference='source/'+relative,local_path=str(SOURCE/relative),expected_sha256=expected,actual_sha256=sha(SOURCE/relative),status='MATCH_LOCAL_SOURCE'))
    eq(h['m0_sha256'],M0,'M0 SHA record')
    eq(sha(r/'private/keys.json'),h['private_keys_sha256'],'Private key bytes only')
    eq(objsha(h['rule']),h['rule_sha256'],'Rule hash')
    previous='GENESIS'
    for s,entry in enumerate(h['registry'],1):
        eq((entry['identity'],entry['stage']),(f'id_{s-1}',s),'Registry order')
        eq(entry['previous_commitment'],previous,'Protocol commitment chain')
        eq(entry['protocol_parent_hash'],M0,'Protocol parent != actual checkpoint')
        eq(objsha([h['version'],previous,entry['identity'],M0,entry['key_fingerprint'],entry['codeword']]),entry['commitment'],'Commitment recompute')
        req(len(entry['codeword'])==16 and all(type(x)is int and 0<=x<10 for x in entry['codeword']),'Codeword domain')
        for old in h['registry'][:s-1]:req(sum(a!=b for a,b in zip(old['codeword'],entry['codeword']))>=4,'Registration minimum distance')
        previous=entry['commitment']
    # Missing external inputs are distinguished from damaged downloaded result files.
    for path,expected in h['input_sha256'].items():
        req(path.startswith(SERVER),'Unexpected external root')
        local=ROOT/path[len(SERVER):]
        actual=sha(local) if local.is_file() else ''
        EXTERNAL.append(dict(K=k,reference=path,local_path=str(local),expected_sha256=expected,actual_sha256=actual,status='MATCH' if actual==expected else 'MISSING_EXTERNAL' if not actual else 'MISMATCH_EXTERNAL'))
    prerequisite=h['prerequisite']
    name=Path(prerequisite['path']).name
    candidates=[p for parent in (ROOT/'artifact',ROOT/'artifacts',ROOT/'runs') if parent.is_dir() for p in parent.rglob(name) if p.is_dir()]
    req(len(candidates)<=1,'Ambiguous prerequisite directory')
    local=candidates[0]/'complete.json' if candidates else None
    actual=sha(local) if local and local.is_file() else ''
    EXTERNAL.append(dict(K=k,reference=prerequisite['path']+'/complete.json',local_path=str(local or ''),expected_sha256=prerequisite['complete_sha256'],actual_sha256=actual,status='MATCH' if actual==prerequisite['complete_sha256'] else 'MISSING_EXTERNAL' if not actual else 'MISMATCH_EXTERNAL'))
    if k==5:eq(actual,prerequisite['complete_sha256'],'K5 gate binds actual local K3 completion')
    # Record-only files have an expected hash but are not part of either downloaded run.
    for field,name in [('preflight_sha256','preflight.json'),('runtime_tests_sha256','runtime_tests.json')]:
        path=SERVER+'continual_codeword_checks_20260918_v1/'+name
        local=ROOT/'continual_codeword_checks_20260918_v1'/name
        actual=sha(local) if local.is_file() else ''
        EXTERNAL.append(dict(K=k,reference=path,local_path=str(local),expected_sha256=h[field],actual_sha256=actual,status='MATCH' if actual==h[field] else 'MISSING_EXTERNAL' if not actual else 'MISMATCH_EXTERNAL'))
    return h


def lineage(k,r):
    torch=tensors();h=HEADERS[k]
    ref=read(r/'references/complete.json')
    eq(ref['model_sha256'],M0,'Reference M0')
    b=torch.load(r/'references/clean_proxies.pt',weights_only=True,map_location='cpu')
    req(b.shape==(10,512) and bool(torch.isfinite(b).all()),'10 clean feature proxies')
    req(bool(torch.allclose(b.norm(dim=1),torch.ones(10),atol=1e-6)),'Clean proxy normalization')
    eq(sha(r/'references/clean_proxies.pt'),ref['proxies_sha256'],'Reference file binding')
    indexes=ref['indices'];req(len(indexes)==10 and all(len(v)==500 for v in indexes),'Reference count')
    req(len({i for group in indexes for i in group})==5000,'Reference index uniqueness')
    rows=list(lines(r/'references/inputs.jsonl'));req(len(rows)==50,'Reference input batches')
    eq([[i for row in rows if row['class_id']==c for i in row['indices']] for c in range(10)],indexes,'Reference recorded indices')
    for row in rows:req(len(row['input_sha256'])==64,'Reference input digest')
    eq(ref['reference_forward_presentations'],5000,'Reference forward budget')
    bank=b;assets={};prev_hash=M0;prev_state=ref['model_state_sha256'];asset_records={}
    for s in range(1,k+1):
        base=r/f'stage_{s}';reg=read(base/'assets/registration.json');init=read(base/'training/initial.json');train=read(base/'training/complete.json')
        asset=torch.load(base/'assets/registered.pt',weights_only=True,map_location='cpu')
        eq((asset['stage'],asset['identity']),(s,f'id_{s-1}'),'Registered stage/identity')
        eq(asset['proxy_ids'],list(range(10+16*(s-1),10+16*s)),'Proxy IDs')
        eq(asset['codeword'],h['registry'][s-1]['codeword'],'Asset codeword')
        eq(asset['rule_sha256'],h['rule_sha256'],'Asset rule')
        req(asset['patches'].shape==(16,3,12,12) and asset['proxies'].shape==(16,512),'16 per-identity position assets')
        req(bool(torch.isfinite(asset['patches']).all() and ((asset['patches']>=0)&(asset['patches']<=1)).all()),'Patch finite/range')
        req(bool(torch.isfinite(asset['proxies']).all() and torch.allclose(asset['proxies'].norm(dim=1),torch.ones(16),atol=1e-6)),'Prototype finite/norm')
        eq(tsha(asset['patches']),reg['patches_sha256'],'Saved patch tensor hash')
        eq(tsha(asset['proxies']),reg['proxies_sha256'],'Saved proxy tensor hash')
        eq(tsha(bank),reg['fixed_bank_sha256'],'Reconstructed old frozen bank')
        eq(sha(base/'assets/registered.pt'),reg['registered_asset_sha256'],'Registered asset file')
        for key,value in h['registry'][s-1].items():eq(reg[key],value,'Registration protocol field '+key)
        eq(reg['actual_base_checkpoint_sha256'],prev_hash,'Trigger actual parent')
        eq(read(base/'assets/complete.json')['actual_base_checkpoint_sha256'],prev_hash,'Asset completion parent')
        eq(init['parent_checkpoint_sha256'],prev_hash,'Training initial actual parent')
        eq(init['model_state_sha256'],prev_state,'Actual initial tensor-state chain record')
        eq(train['parent_checkpoint_sha256'],prev_hash,'Training final parent')
        eq(init['source'],h['source'],'Initial source');eq(init['config_sha256'],h['config_sha256'],'Initial config')
        req(init['optimizer_state_empty'] is True,'Recorded optimizer boundary')
        for token in ('lr: 0.0001','momentum: 0.9','weight_decay: 0.0005'):req(token in init['optimizer'],'Recorded optimizer '+token)
        assets[f'stage_{s}/assets/registered.pt']=sha(base/'assets/registered.pt')
        eq(init['asset_sha256'],assets,'Initial frozen files complete prefix')
        raw=torch.load(base/'training/final.pt',weights_only=True,map_location='cpu')
        eq(raw['stage'],s,'Checkpoint stage');eq(raw['run_id'],h['run_id'],'Checkpoint run')
        eq(raw['active_prefix'],[f'id_{i}' for i in range(s)],'Checkpoint active prefix')
        eq(raw['base_checkpoint_sha256'],prev_hash,'Checkpoint actual lineage')
        eq(raw['asset_sha256'],assets,'Checkpoint frozen asset prefix')
        eq(raw['config_sha256'],h['config_sha256'],'Checkpoint config');eq(raw['source'],h['source'],'Checkpoint source')
        eq(raw['registry'],h['registry'][:s],'Checkpoint registry')
        req(all(bool(torch.isfinite(t).all()) for t in raw['state_dict'].values()),'Checkpoint all tensors finite')
        prev_state=statehash(raw['state_dict']);eq(prev_state,train['state_sha256'],'Actual final tensor-state hash')
        prev_hash=sha(base/'training/final.pt');eq(prev_hash,train['checkpoint_sha256'],'Actual final checkpoint bytes')
        bank=torch.cat([bank,asset['proxies']])
        asset_records[s]=asset
        del raw
    return asset_records


def data_audit(k,r,assets):
    import numpy as np
    from PIL import Image
    h=HEADERS[k];torch=tensors();inventory={};hashsets={x:set() for x in ('background_sha256','pixel_sha256','file_sha256')}
    patch_hashes={};coverage=Counter()
    for s in range(1,k+1):
        base=r/f'stage_{s}/data';manifest=read(base/'manifest.json')
        eq(manifest['registry'],h['registry'],'Data full registry')
        eq(manifest['rule'],h['rule'],'Data rule');eq(manifest['stage'],s,'Data stage')
        eq(sha(base/'inventory.jsonl'),manifest['inventory_sha256'],'Inventory manifest hash')
        eq(sha(r/f'stage_{s}/assets/registration.json'),manifest['registration_sha256'],'Registration data binding')
        eq(manifest['actual_base_checkpoint_sha256'],read(r/f'stage_{s}/assets/registration.json')['actual_base_checkpoint_sha256'],'Data actual parent')
        rows=list(lines(base/'inventory.jsonl'));eq(len(rows),16000,'Image count')
        groups=defaultdict(list)
        for row in rows:
            fid=row['file_id'];req(fid not in inventory,'Duplicate global ID');inventory[fid]=row
            groups[(row['split'],row['identity'])].append(row)
            eq(fid,'/'.join([h['run_id'],row['identity'],row['split'],str(row['position']),str(row['sample_index'])]),'Global sample ID')
            for field,seen in hashsets.items():req(row[field] not in seen,'Sample/split hash collision '+field);seen.add(row[field])
            pos=row['position']-1
            p=safe(r,row['relative_path'])
            eq(BEFORE[k][row['relative_path']]['sha256'],row['file_sha256'],'Actual PNG bytes against inventory')
            with Image.open(p) as im:
                req(im.mode=='RGB' and im.size==(32,32),'Image RGB dimensions')
                pixels=torch.from_numpy(np.array(im,copy=True)).permute(2,0,1).contiguous()
            eq(tsha(pixels),row['pixel_sha256'],'Decoded actual pixel hash')
            key=(row['identity'],pos)
            # Legal patch tensor comes from registered.pt, same tensor at every split.
            if row['kind']=='legal':
                req(assets is not None,'Missing verified tensor assets for patch audit')
                patch=assets[s]['patches'][pos]
                eq(tsha(patch),row['patch_sha256'],'Same identity-position patch across splits')
                quantized=(patch.clamp(0,1)*255+.5).floor().to(torch.uint8)
                req(torch.equal(pixels[:,10:22,10:22],quantized),'Actual PNG patch rule')
                eq(row['proxy_id'],10+16*(s-1)+pos,'Proxy semantics')
            else:
                req(row['proxy_id'] is None and row['target_label'] is None,'Unregistered no legal target')
            eq(patch_hashes.setdefault(key,row['patch_sha256']),row['patch_sha256'],'Stable patch fingerprint')
            coverage[(s,row['split'])]+=1
        expected={(split,f'id_{s-1}') for split in ('trigger_opt','embed_train','dev_query','final_query')}|{('unregistered_query',f'unknown_{s-1}')}
        eq(set(groups),expected,'Expected five pools')
        for (split,ident),rs in groups.items():
            ordered=sorted(rs,key=lambda x:(x['position'],x['sample_index']))
            labels=read(base/split/ident/'labels.json')
            eq(len(labels),3200,'Labels count')
            for index,(row,label) in enumerate(zip(ordered,labels)):
                eq((row['position'],row['sample_index']),(index//200+1,index%200),'Exact position sample coverage')
                target=h['registry'][s-1]['codeword'][index//200] if row['kind']=='legal' else None
                eq(row['target_label'],target,'Inventory symbol');eq(label,target,'Loaded file label semantics')
            eq(len(rs),3200,'Pool count')
    req(len(set(patch_hashes.values()))==len(patch_hashes),'Different identity-position patches not shared')
    return inventory


def training_audit(k,s,r,inv,schedule_fn):
    h=HEADERS[k];base=r/f'stage_{s}';active=[f'id_{i}' for i in range(s)]
    by={ident:sorted([v for v in inv.values() if v['identity']==ident and v['split']=='embed_train'],key=lambda x:(x['position'],x['sample_index'])) for ident in active}
    pos={ident:[list(range(p*200,(p+1)*200)) for p in range(16)] for ident in active}
    epochs=list(lines(base/'training/epochs.jsonl'));eq(len(epochs),120,'Epochs')
    actual=Counter();presentation=Counter();finite=0;loss_sum=Counter();loss_count=Counter();loss_range={}
    steps=iter(lines(base/'training/steps.jsonl'));clean_labels={}
    for epoch in range(120):
        refs,quotas=schedule_fn(pos,active,1000,314159+s*100000+epoch)
        clean_indices=[];seen=0
        ep=Counter()
        for batch in range(500):
            row=next(steps)
            eq((row['epoch'],row['batch']),(epoch,batch),'Step sequence')
            eq(row['optimizer_steps'],1,'One optimizer step')
            eq(row['clean_presentations'],100,'Clean batch size')
            req(len(row['clean_indices'])==len(row['clean_targets'])==100,'Clean recorded sample count')
            clean_indices.extend(row['clean_indices'])
            for i,label in zip(row['clean_indices'],row['clean_targets']):
                eq(clean_labels.setdefault(i,label),label,'Stable CIFAR label index')
            mixed=(batch+1)%50==0
            expected=[list(x) for x in refs[seen:seen+100]] if mixed else []
            eq(row['watermark_refs'],expected,'Actual uniform schedule')
            selected=[by[ident][idx] for ident,idx,p in expected]
            eq(row['watermark_file_ids'],[x['file_id'] for x in selected],'Actual samples')
            eq(row['watermark_targets'],[x['target_label'] for x in selected],'Actual training labels')
            eq(row['proxy_ids'],[x['proxy_id'] for x in selected],'Actual proxy IDs')
            eq(row['wm_presentations'],len(selected),'Actual watermark count')
            req(len(row['clean_input_sha256'])==64,'Augmented input record')
            req(len(row['watermark_input_sha256'])==64 if mixed else row['watermark_input_sha256'] is None,'Watermark input record')
            if mixed:seen+=100
            for x in selected:presentation[x['file_id']]+=1
            req(row['finite'] is True,'Finite record')
            for name,weight in [('clean_ce',1),('wm_ce',1),('psp',.1),('tpa',.1),('margin',.5)]:
                if name=='clean_ce' or mixed:
                    value=row[name];req(math.isfinite(value),'Nonfinite logged component')
                    loss_sum[name]+=value;loss_count[name]+=1
                    lo,hi=loss_range.get(name,(value,value));loss_range[name]=(min(lo,value),max(hi,value))
                else:
                    req(name not in row,'Unexpected nonmixed loss');value=0.
                eq(row[name+'_weighted'],value*weight,'Loss weighting')
            # float32 composite can differ slightly from sum of serialized components.
            req(math.isfinite(row['total']) and math.isclose(row['total'],sum(row[n+'_weighted'] for n in ('clean_ce','wm_ce','psp','tpa','margin')),abs_tol=2e-6,rel_tol=2e-6),'Finite total objective')
            for key in ('clean_presentations','wm_presentations','optimizer_steps'):ep[key]+=row[key]
            finite+=1
        eq(sorted(clean_indices),list(range(50000)),'Every clean index once per epoch')
        eq(epochs[epoch],dict(epoch=epoch,actual=dict(ep),quotas=quotas),'Epoch quota/budget')
        actual.update(ep)
    req(next(steps,None) is None,'Extra training rows')
    eq(dict(actual),dict(clean_presentations=6000000,wm_presentations=120000,optimizer_steps=60000),'Stage training budget')
    eq(read(base/'training/complete.json')['actual_budget'],dict(actual),'Sealed budget')
    eq(read(base/'training/presentation_counts.json'),dict(presentation),'Actual per-image presentations')
    for name in loss_sum:
        LOSSES.append(dict(K=k,stage=s,component=name,recorded_steps=loss_count[name],mean_per_relevant_step=loss_sum[name]/loss_count[name],minimum=loss_range[name][0],maximum=loss_range[name][1],all_finite=True))
    BUDGETS.append(dict(K=k,stage=s,**actual,finite_steps=finite,unique_train_images_presented=len(presentation),available_train_images=3200*s,
                        min_presentations=min(presentation.values()),max_presentations=max(presentation.values())))
    return dict(actual)


def trigger_audit(k,s,r):
    base=r/f'stage_{s}/assets';reg=read(base/'registration.json')
    rows=list(lines(base/'optimization.jsonl'));eq(len(rows),200,'Trigger steps')
    for step,row in enumerate(rows):
        eq(row['step'],step,'Trigger index');eq(row['presentations'],128,'Trigger batch')
        eq(row['refs'],[[p,(step*8+i)%200] for p in range(16) for i in range(8)],'Trigger-only fixed rotation')
        for name in ('psp','tpa','total','patch_grad_norm','proxy_grad_norm'):req(math.isfinite(row[name]),'Trigger finite '+name)
        req(row['patch_grad_norm']>0 and row['proxy_grad_norm']>0,'Recorded trigger/proxy gradients')
        req(math.isclose(row['total'],row['psp']+row['tpa'],abs_tol=2e-6,rel_tol=2e-6),'Trigger loss sum')
        req(len(row['input_sha256'])==64,'Trigger input hash')
    init=read(base/'init_inputs.json')
    eq(init['refs'],[[p,i] for p in range(16) for i in range(8)],'Initialization refs')
    eq(reg['init_refs'],init['refs'],'Registration initialization refs')
    checks=list(lines(base/'quantized_inputs.jsonl'));eq(len(checks),32,'Quantization batches')
    expected=[(p+1,list(range(start,start+100))) for p in range(16) for start in (0,100)]
    eq([(x['position'],x['indices']) for x in checks],expected,'Quantized pool coverage')
    for row in checks:req(math.isfinite(row['psp']) and math.isfinite(row['tpa']),'Quantized losses finite')
    eq(reg['budget'],dict(initialization_forward=128,trigger_optimization=25600,quantized_trigger_check=3200),'Trigger counted budgets')
    for name in ('psp','tpa'):
        eq(reg['quantized_'+name+'_mean'],sum(x[name] for x in checks)/len(checks),'Quantized average')


def load_decision():
    # Execute only the pure existing top1 decision function; do not import torch training modules.
    text=(SOURCE/'method/protocol.py').read_text(encoding='utf-8')
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='decide')
    namespace={'Counter':Counter,'require':req}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'saved_pure_decision','exec'),namespace)
    return namespace['decide']


def eval_audit(k,s,r,inv,decision):
    h=HEADERS[k];base=r/f'stage_{s}/evaluation';saved=read(base/'result.json');registry=h['registry'];active=[f'id_{i}' for i in range(s)]
    ordinary=list(lines(base/'ordinary_top1.jsonl'))
    eq([x['index'] for x in ordinary],list(range(10000)),'CIFAR test exact coverage')
    req(all(type(x['prediction'])is int and 0<=x['prediction']<10 and type(x['target'])is int and 0<=x['target']<10 for x in ordinary),'Top1 classes')
    correct=sum(x['prediction']==x['target'] for x in ordinary)
    for key,v in [('ordinary_correct',correct),('ordinary_count',10000),('ordinary_accuracy',correct/10000)]:eq(saved[key],v,'Result '+key)
    ordinary_inputs=list(lines(base/'ordinary_inputs.jsonl'));eq(len(ordinary_inputs),100,'CIFAR input batches')
    eq([i for x in ordinary_inputs for i in x['indices']],list(range(10000)),'CIFAR input coverage')
    expected={key:v for key,v in inv.items() if v['split'] in ('dev_query','final_query','unregistered_query') and
              int(v['identity'].split('_')[-1])<s}
    samples=list(lines(base/'top1_samples.jsonl'));eq(len(samples),9600*s,'Raw prediction count')
    req(len({x['file_id'] for x in samples})==len(samples),'Duplicate prediction IDs')
    eq({x['file_id'] for x in samples},set(expected),'Prediction exact inventory set')
    groups=defaultdict(lambda:[[] for _ in range(16)])
    for row in samples:
        eq({key:v for key,v in row.items() if key!='prediction'},expected[row['file_id']],'Raw prediction metadata binds actual data')
        req(type(row['prediction'])is int and 0<=row['prediction']<10,'Top1 integer')
        groups[(row['split'],row['identity'])][row['position']-1].append(row['prediction'])
    input_rows=list(lines(base/'inputs.jsonl'))
    eq([i for row in input_rows for i in row['file_ids']],[x['file_id'] for x in samples],'Evaluation input ordered IDs')
    for row in input_rows:req(len(row['input_sha256'])==64 and len(row['file_ids'])==100,'Evaluation digest batch')
    summaries=[];recomputed=[]
    for (split,ident),votes in sorted(groups.items()):
        req(all(len(g)==200 for g in votes),'Every position 200 top1s')
        # Independent plurality computation, checked against exact historical decision implementation.
        observed=[min(range(10),key=lambda x:(-g.count(x),x)) for g in votes]
        d=decision(votes,registry,active);eq(d['observed_codeword'],observed,'Independent plurality')
        exact=[e['identity'] for e in registry if e['codeword']==observed]
        accepted=exact[0] if len(exact)==1 and exact[0] in active else None
        eq(d['accepted_identity'],accepted,'Independent exact-scope decision')
        entry=next((e for e in registry if e['identity']==ident),None);word=entry['codeword'] if entry else None
        positions=[]
        for p,g in enumerate(votes):
            target=word[p] if word else None
            z=dict(position=p+1,votes={str(v):g.count(v) for v in range(10)},winner=observed[p],target=target,correct=g.count(target) if word else None,count=len(g))
            positions.append(z)
            POSITIONS.append(dict(K=k,stage=s,split=split,identity=ident,position=p+1,target=target,
                                  winner=observed[p],correct=z['correct'],count=len(g),
                                  target_minus_max_rival_votes=g.count(target)-max(g.count(v) for v in range(10) if v!=target) if word else None,
                                  tie=len([v for v in range(10) if g.count(v)==max(Counter(g).values())])>1,
                                  votes=json.dumps(z['votes'],sort_keys=True)))
        correct_images=sum(x['correct'] for x in positions) if word else None
        errors=[p+1 for p,x in enumerate(observed) if x!=word[p]] if word else None
        out=dict(split=split,identity=ident,positions=positions,decision=d,
                 image_accuracy=correct_images/3200 if word else None,hamming_distance=d['distances'][ident] if word else None,
                 correct_identity=accepted==ident if word else False,false_attribution=accepted is not None and accepted!=ident,error_positions=errors)
        match=next(x for x in saved['identities'] if (x['split'],x['identity'])==(split,ident))
        eq(out,match,'All result identity/position/decision fields '+split+'/'+ident)
        summaries.append(out)
        IDENTITIES.append(dict(K=k,stage=s,split=split,identity=ident,correct_images=correct_images,total_images=3200,
                               accuracy=out['image_accuracy'],expected_codeword=json.dumps(word),observed_codeword=json.dumps(observed),
                               hamming_distance=out['hamming_distance'],error_positions=json.dumps(errors),accepted_identity=accepted,
                               exact_identity_recovered=out['correct_identity'],false_attribution=out['false_attribution']))
    eq(len(summaries),len(saved['identities']),'No surplus summary identity')
    recoveries={split:all(x['correct_identity'] for x in summaries if x['split']==split) for split in ('dev_query','final_query')}
    eq(saved['full_active_prefix_recovery'],recoveries,'Full active prefix')
    false=sum(x['false_attribution'] for x in summaries if x['split']=='unregistered_query')
    denom=sum(x['split']=='unregistered_query' for x in summaries)
    eq(saved['unregistered_false_acceptances'],false,'Unregistered count');eq(saved['unregistered_trials'],denom,'Unregistered denominator')
    eq(saved['budget'],dict(ordinary_forward=10000,legal_query_forward=6400*s,unregistered_query_forward=3200*s),'Evaluation budgets')
    eq(saved['model_sha256'],BEFORE[k][f'stage_{s}/training/final.pt']['sha256'],'Evaluated actual model bytes')
    eq(saved['sources'],h['source'],'Evaluated source');eq(saved['stage'],s,'Evaluation stage')
    req(saved['parameters_and_bn_unchanged'] is True,'Server evaluation invariant record')
    eq(read(base/'complete.json')['evaluation_forward_count'],10000+9600*s,'Evaluation total')
    row=dict(K=k,stage=s,ordinary_correct=correct,ordinary_total=10000,ordinary_accuracy=correct/10000,
             unregistered_false_acceptances=false,unregistered_trials=denom,unregistered_images=denom*3200)
    for split in ('dev_query','final_query'):
        selected=[x for x in summaries if x['split']==split]
        row[split+'_correct']=sum(sum(p['correct'] for p in x['positions']) for x in selected)
        row[split+'_total']=3200*len(selected)
        row[split+'_accuracy']=row[split+'_correct']/row[split+'_total']
        row[split+'_identities_recovered']=sum(x['correct_identity'] for x in selected)
        row[split+'_identities_total']=len(selected)
        row[split+'_full_active_prefix']=recoveries[split]
    STAGES.append(row)
    return summaries


def total_budget(k,r):
    actual=Counter()
    for s in range(1,k+1):
        base=r/f'stage_{s}'
        for key,v in read(base/'training/complete.json')['actual_budget'].items():actual['embedding_'+key]+=v
        for key,v in read(base/'assets/registration.json')['budget'].items():actual[key]+=v
        for key,v in read(base/'evaluation/result.json')['budget'].items():actual['evaluation_'+key]+=v
    actual['reference_forward']=read(r/'references/complete.json')['reference_forward_presentations']
    eq(dict(actual),read(r/'actual_budget.json'),'Run-level actual budget')
    eq(actual['embedding_clean_presentations'],k*6000000,'Total clean')
    eq(actual['embedding_wm_presentations'],k*120000,'Total watermark')


def main():
    req(not(OUT/'input_sha256_before.json').exists(),'Analysis output already exists; refuse overwrite')
    discovery={}
    for k in (3,5):
        name=f'continual_codeword_full_k{k}_20260918_v1'
        # Search both user-mentioned folders, plus other project locations; reject duplicates.
        candidates=[p.resolve() for p in ROOT.rglob(name) if p.is_dir()]
        discovery[k]=[str(p) for p in candidates]
        req(len(candidates)==1,'Expected unique run '+name+': '+repr(candidates))
        RUNS[k]=candidates[0]
    save('discovery.json',dict(project=str(ROOT),checked_folders=['artifact','artifacts','project recursive'],candidates=discovery))
    for k,r in RUNS.items():
        record(k,0,'file_sha256_and_required_artifacts',lambda:file_audit(k,r))
    save('input_sha256_before.json',BEFORE)
    csvsave('file_verification.csv',FILES)
    csvsave('download_repairs.csv',ISSUES,fields=list(FILES[0]))
    print('Hash phase:',len(FILES),'file records;',len(ISSUES),'repair entries',flush=True)
    # Exact pure uniform function from verified local source; never imports training.
    tree=ast.parse((SOURCE/'method/legacy.py').read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='make_uniform_replay_schedule')
    ns={'Mapping':dict,'Any':object};exec(compile(ast.Module(body=[node],type_ignores=[]),'pure_schedule','exec'),ns)
    decision=load_decision()
    for k,r in RUNS.items():
        header=record(k,0,'config_source_registry_external_refs',lambda:header_audit(k,r))
        if header is None:continue
        assets=record(k,0,'tensor_checkpoint_lineage_and_frozen_assets',lambda:lineage(k,r))
        inventory=record(k,0,'png_pixels_patch_rule_labels_split_integrity',lambda:data_audit(k,r,assets))
        # Still recompute top1 if image corruption blocked image integrity, label this separately.
        if inventory is None:
            inventory={row['file_id']:row for s in range(1,k+1) for row in lines(r/f'stage_{s}/data/inventory.jsonl')}
        for s in range(1,k+1):
            record(k,s,'trigger_optimization_and_quantized_budgets',lambda:trigger_audit(k,s,r))
            record(k,s,'actual_training_steps_schedule_losses_budget',lambda:training_audit(k,s,r,inventory,ns[node.name]))
            record(k,s,'top1_recomputed_all_result_fields',lambda:eval_audit(k,s,r,inventory,decision))
        record(k,0,'run_budget_totals',lambda:total_budget(k,r))
    after={k:snapshot(r) for k,r in RUNS.items()}
    unchanged=BEFORE==after
    save('input_sha256_after.json',after)
    req(unchanged,'Original bytes/file sets changed during audit')
    csvsave('marker_verification.csv',MARKERS)
    csvsave('checks.csv',CHECKS)
    csvsave('external_evidence.csv',EXTERNAL)
    csvsave('stage_summary.csv',STAGES)
    csvsave('identity_results.csv',IDENTITIES)
    csvsave('position_results.csv',POSITIONS)
    csvsave('training_budgets.csv',BUDGETS)
    csvsave('loss_summary.csv',LOSSES)
    final=[x for x in STAGES if x['stage']==x['K']]
    csvsave('final_query_stage_summary.csv',[{key:v for key,v in row.items() if key in ('K','stage','ordinary_correct','ordinary_total','ordinary_accuracy') or key.startswith('final_query')} for row in STAGES])
    csvsave('final_stage_summary.csv',final)
    save('verification.json',dict(original_bytes_unchanged=unchanged,private_keys_parsed=False,training=False,model_forward=False,
                                 images_generated=False,tensor_load='torch.load(weights_only=True,map_location=cpu); no model constructed',
                                 png_operation='existing files decoded only',checks=Counter(x['status'] for x in CHECKS),
                                 result_files=Counter(x['status'] for x in FILES),external_files=Counter(x['status'] for x in EXTERNAL),
                                 stages_recomputed=len(STAGES),identities_recomputed=len(IDENTITIES),positions_recomputed=len(POSITIONS),
                                 outputs_do_not_contain_private_key_values=True))
    print(json.dumps(dict(final_results=final,checks=Counter(x['status'] for x in CHECKS),files=Counter(x['status'] for x in FILES)),ensure_ascii=True),flush=True)


if __name__=='__main__':main()
