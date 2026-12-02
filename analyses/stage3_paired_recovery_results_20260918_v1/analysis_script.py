"""Read-only JSON/bytes analysis; no torch, model forward, image access or training."""
import ast
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parent
NAME='stage3_paired_recovery_20260918_v1'
OUT=ROOT/'analyses/stage3_paired_recovery_results_20260918_v1'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def objsha(x):return hashlib.sha256(canonical(x).encode()).hexdigest()
def save(name,x):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def csvsave(name,rows):
    with (OUT/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def require(x,msg):
    if not x:raise ValueError(msg)
def equal(a,b,label):
    if isinstance(a,float) or isinstance(b,float):require(math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10),label)
    elif isinstance(a,dict):
        require(set(a)==set(b),label+' keys')
        for k in a:equal(a[k],b[k],label+'/'+str(k))
    elif isinstance(a,list):
        require(len(a)==len(b),label+' length')
        for i,(x,y) in enumerate(zip(a,b)):equal(x,y,label+'/'+str(i))
    else:require(a==b,label)


def dist(values):
    v=sorted(values);n=len(v)
    def q(p):
        z=(n-1)*p;i=math.floor(z);j=math.ceil(z);return v[i]+(v[j]-v[i])*(z-i)
    return dict(count=n,mean=statistics.fmean(v),min=v[0],max=v[-1],p10=q(.1),median=q(.5),p90=q(.9),fraction_le_zero=sum(x<=0 for x in v)/n)


def load_stdlib(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    import sys
    sys.modules[name]=m;spec.loader.exec_module(m);return m


def main():
    candidates=[]
    for folder in ('artifact','artifacts'):
        root=ROOT/folder
        if root.is_dir():candidates += [p.resolve() for p in root.rglob(NAME) if p.is_dir()]
    require(len(candidates)==1,'Require exactly one result candidate: '+repr(candidates))
    r=candidates[0];OUT.mkdir(parents=True,exist_ok=False)
    evidence=[];checks=[];watched={}
    before={p.relative_to(r).as_posix():sha(p) for p in sorted(r.rglob('*')) if p.is_file()}
    save('input_sha256_before.json',before)
    def ev(label,path,expected=None,status=None,original=None):
        actual=sha(path) if path is not None and path.is_file() else None
        if actual:watched[str(path)]=actual
        state=status or ('verified_local_bytes' if expected==actual and actual else 'local_snapshot' if actual and expected is None else 'MISSING_LOCAL' if not actual else 'HASH_MISMATCH')
        evidence.append(dict(evidence=label,original_reference=original or '',local_path=str(path) if path else '',expected_sha256=expected or '',actual_sha256=actual or '',status=state))
        require(state!='HASH_MISMATCH','hash mismatch: '+label)
        return actual
    for relative,h in before.items():ev('downloaded result snapshot',r/relative,h)
    def mark(directory,name):
        m=read(directory/name);require(m['passed'] is True,'failed completion '+str(directory/name))
        for relative,h in m['files'].items():
            p=(directory/relative).resolve();require(p.is_relative_to(r),'unsafe marker path');ev(name,p,h)
        checks.append(str((directory/name).relative_to(r))+': all referenced hashes verified')
        return m
    premark=mark(r,'preflight_complete.json')
    for b in 'AB':mark(r/b,'training_complete.json');mark(r/b/'evaluation','evaluation_complete.json')
    mark(r/'comparison','comparison_complete.json')
    rec=read(r/'recovery.json');pre=read(r/'preflight.json');comp=read(r/'comparison/comparison.json')
    old=ROOT/'deliverables/stage3_paired_ablation_20260917_v2';new=ROOT/'deliverables'/NAME
    def source(root,record,label):
        ev(label+' bundle manifest',root/'ABLATION_BUNDLE.json',record['manifest_sha256'])
        for name,h in record['files'].items():ev(label+' source',root/name,h)
        require(read(root/'ABLATION_BUNDLE.json')['file_sha256']==record['files'],'source bundle mapping mismatch')
    source(old,rec['A_audit']['old_source'],'A pinned v2')
    source(new,rec['repair_source'],'B repair')
    contract=read(new/'RECOVERY_CONTRACT.json')
    equal(contract['old_bundle'],rec['A_audit']['old_source'],'recovery contract old source')
    ev('complete permitted repair diff',new/'SOURCE_CHANGES.diff',contract['full_diff_sha256'])
    for name,change in contract['allowed_changed_files'].items():
        ev('allowlisted old file',old/name,change['old_sha256']);ev('allowlisted new file',new/name,change['new_sha256'])
    excluded={'TEST_RESULTS.txt','FILE_LIST.txt','docs/STAGE3_PAIRED_ABLATION_V2.md'}
    for name,h in contract['old_bundle']['files'].items():
        if name not in contract['allowed_changed_files'] and name not in excluded:require(sha(new/name)==h,'unapproved dependency difference '+name)
    require((new/'paired_epoch.py').read_text()==(old/'paired_epoch.py').read_text().replace('watermark_forward)\n','watermark_forward, watermark_margin_loss)\n'),'epoch changed beyond import')
    for rel,h in rec['copied_sha256'].items():ev('byte-identical copied A/preflight',r/rel,h)
    for absolute,h in rec['A_audit']['audited_files'].items():
        prefix=rec['A_audit']['old_pair'].rstrip('/')+'/'
        require(absolute.startswith(prefix),'unmapped A audited path')
        ev('old absolute A audit reference: verified downloaded copy',r/absolute[len(prefix):],h,original=absolute)
    # Server inputs: resolve explicit project-prefix equivalents only, never rewrite any record.
    server_root='/root/autodl-tmp/WatermarkNN/'
    missing=Counter()
    for absolute,h in read(r/'input_hashes.json').items():
        require(absolute.startswith(server_root),'unexpected server input root')
        rel=absolute[len(server_root):];possible=[ROOT/rel]
        if rel.startswith('runs/'):possible.append(ROOT/rel[5:])
        existing=[p for p in possible if p.is_file()]
        require(len(existing)<=1,'ambiguous local counterpart '+absolute)
        local=existing[0] if existing else None
        ev('server preflight input reference',local,h,original=absolute)
        if local is None:
            missing['train/query images' if rel.endswith('.png') else 'labels' if rel.endswith('labels.txt') else 'manifest' if rel.endswith('codeword_manifest.json') else 'CIFAR10' if 'cifar-10-python' in rel else 'other']+=1
    rt=rec['runtime_tests']
    require(rt['passed'] is True and rt['tests_run']==2 and rt['skipped']==0,'server runtime tests not passed')
    equal(rt['source'],rec['repair_source'],'runtime test source')
    equal(comp['recovery_provenance'],rec,'comparison recovery provenance')
    require(comp['cross_repair_version_pair'] is True and comp['sources_byte_identical'] is False and comp['pairing_passed'] is True,'comparison source status')
    init={b:read(r/b/'initial_state.json') for b in 'AB'}
    for b,expected in [('A',rec['A_audit']['old_source']),('B',rec['repair_source'])]:equal(init[b]['source'],expected,'initial source '+b)
    equal({k:v for k,v in init['A'].items() if k!='source'},{k:v for k,v in init['B'].items() if k!='source'},'paired initial non-source state')
    require(init['A']['model_state_sha256']==pre['parent_state_sha256'],'parent state record')
    require(init['A']['optimizer_state']['state']=={} and init['A']['optimizer_state_sha256']==objsha(init['A']['optimizer_state']),'empty optimizer')
    require(before['A/training_trace.jsonl']==before['B/training_trace.jsonl']==comp['training_trace_sha256'],'training trace pair')
    require(before['A/evaluation/input_trace.json']==before['B/evaluation/input_trace.json']==comp['evaluation_input_trace_sha256'],'evaluation trace pair')
    equal(read(r/'A/presentation_counts.json'),read(r/'B/presentation_counts.json'),'presentation count pair')
    ev('recorded A initial hash',r/'A/initial_state.json',comp['initial_state_sha256'])
    decision=load_stdlib(new/'codeword_decision.py','recovery_analysis_decision')
    # Extract only pure historical schedule: no helpers package, torch, training or model imports.
    tree=ast.parse((new/'helpers/codeword_training.py').read_text(encoding='utf-8'))
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='make_uniform_replay_schedule')
    namespace={'Mapping':dict,'Any':object};exec(compile(ast.Module(body=[node],type_ignores=[]),'pure_saved_schedule','exec'),namespace)
    schedule=namespace[node.name]
    inventory=[json.loads(line) for line in (r/'sample_inventory.jsonl').open(encoding='utf-8')]
    inv={x['file_id']:x for x in inventory};require(len(inv)==19200,'inventory count')
    results={b:read(r/b/'evaluation/result.json') for b in 'AB'}
    registry=[{'identity':i,'codeword':next(x['expected_codeword'] for x in results['A']['identities'] if x['identity']==i)} for i in ('id_0','id_1','id_2')]
    words={x['identity']:x['codeword'] for x in registry}
    counts={i:[0]*3200 for i in words};posmap={i:[list(range(p*200,(p+1)*200)) for p in range(16)] for i in words}
    ledgers={b:read(r/b/'ledger.json') for b in 'AB'}
    epochrows={b:[json.loads(x) for x in (r/b/'epochs.jsonl').open()] for b in 'AB'}
    for b in 'AB':
        equal(epochrows[b],ledgers[b]['epoch_records'],'ledger vs epoch rows '+b)
        require(len(epochrows[b])==120,'120 epochs')
        equal(ledgers[b]['actual_budget'],dict(clean_presentations=6000000,wm_presentations=120000,optimizer_steps=60000),'actual budget '+b)
        ev('branch checkpoint recorded SHA',r/b/'final.t7',ledgers[b]['checkpoint_sha256'])
        require(ledgers[b]['parent_sha256']==pre['parent_sha256'],'fixed parent '+b)
        equal(ledgers[b]['source'],init[b]['source'],'ledger source '+b)
        equal(results[b]['source'],init[b]['source'],'evaluation source '+b)
        equal(results[b]['checkpoint_sha256'],ledgers[b]['checkpoint_sha256'],'evaluation checkpoint '+b)
        require(results[b]['model_state_unchanged'] is True,'recorded eval state invariant')
        equal(ledgers[b]['config_sha256'],objsha(ledgers[b]['config']),'config hash '+b)
        require(ledgers[b]['config']['margin_weight']==(0 if b=='A' else .5) and ledgers[b]['config']['margin']==1.,'fixed margin')
    ca,cb=[{k:v for k,v in ledgers[b]['config'].items() if k not in ('branch','margin_weight','margin_enabled')} for b in 'AB'];equal(ca,cb,'shared configs')
    clean_labels={}
    with (r/'A/training_trace.jsonl').open() as f:
        for epoch in range(120):
            refs,quota=schedule(posmap,list(words),1000,614159+epoch);ix=[];seen=[]
            for batch in range(500):
                row=json.loads(f.readline());require((row['epoch'],row['clean_batch'],row['optimizer_step'])==(epoch,batch,epoch*500+batch+1),'trace step')
                require(len(row['clean_indices'])==len(row['clean_targets'])==100 and len(row['clean_tensor_sha256'])==64,'clean input trace')
                ix.extend(row['clean_indices'])
                for index,label in zip(row['clean_indices'],row['clean_targets']):
                    require(clean_labels.setdefault(index,label)==label,'clean label changed between epochs')
                expected=[list(x) for x in refs[len(seen):len(seen)+100]] if (batch+1)%50==0 else []
                equal(row['watermark_refs'],expected,'actual wm schedule')
                equal(row['watermark_targets'],[words[i][pos] for i,index,pos in expected],'actual wm labels')
                require(len(row['watermark_tensor_sha256'])==64 if expected else row['watermark_tensor_sha256'] is None,'wm tensor trace')
                for i,index,pos in expected:counts[i][index]+=1
                seen.extend(expected)
            require(sorted(ix)==list(range(50000)),'clean epoch permutation')
            for b in 'AB':
                e=epochrows[b][epoch]
                for k,v in dict(n_clean_batches=500,n_clean_samples=50000,n_wm_samples=1000,mixed_steps=10,actual_lr=.0001,finite_losses=True,margin_weight=0. if b=='A' else .5,margin=1.).items():equal(e[k],v,'epoch '+k)
                require(all(math.isfinite(v) for k,v in e.items() if 'loss' in k),'finite losses')
                for key in quota:equal(e[key],quota[key],'quota')
                equal(e['identity_sample_counts'],quota['identity_budget_quotas'],'identity counts')
                equal(e['identity_position_sample_counts'],quota['identity_position_quotas'],'position counts')
                equal(e['pairing'],dict(epoch=epoch,optimizer_steps=500,clean_order_sha256=objsha(ix),watermark_order_sha256=objsha(seen)),'epoch pairing hashes')
        require(not f.readline(),'extra steps')
    equal(counts,read(r/'A/presentation_counts.json'),'recomputed per-image presentations')
    data={b:{} for b in 'AB'};groups={b:defaultdict(list) for b in 'AB'}
    for b in 'AB':
        for line in (r/b/'evaluation/samples.jsonl').open():
            x=json.loads(line);fid=x['file_id'];require(fid not in data[b] and fid in inv,'sample id duplicate/missing')
            sample=inv[fid]
            for key in ('file_sha256','identity','position','split','target_label'):equal(x[key],sample[key],'inventory vs evaluation '+key)
            pos=x['position'];identity=x['identity'];target=words[identity][pos-1];equal(target,x['target_label'],'codeword target')
            logits=x['logits'];require(len(logits)==10 and all(math.isfinite(z) for z in logits),'finite logits')
            pred=max(range(10),key=lambda i:(logits[i],-i));gap=logits[target]-max(logits[i] for i in range(10) if i!=target)
            equal(pred,x['prediction'],'top1 from full logits');equal(pred==target,x['correct'],'correct flag');equal(gap,x['target_minus_max_nontarget'],'raw gap')
            present=counts[identity][(pos-1)*200+sample['sample_index']] if x['split']=='train' else 0
            equal(present,x['presentation_count'],'actual pool presentation count')
            data[b][fid]=x;groups[b][(x['split'],identity,pos)].append(x)
        require(len(data[b])==19200 and set(data[b])==set(inv),'all paired samples')
    rows=[];changes=[];position_details={};ranking=[]
    for key in sorted(groups['A']):
        split,identity,pos=key;target=words[identity][pos-1];ab={};samplesA=groups['A'][key];samplesB=groups['B'][key]
        equal([x['file_id'] for x in samplesA],[x['file_id'] for x in samplesB],'paired order')
        require(len(samplesA)==len(samplesB)==200,'position sample count')
        for b,samples in [('A',samplesA),('B',samplesB)]:
            votes=Counter(x['prediction'] for x in samples);winner=min(range(10),key=lambda i:(-votes[i],i))
            competitors=[i for i in range(10) if i!=target];rival=min(competitors,key=lambda i:(-votes[i],i))
            part=dict(votes={str(i):votes[i] for i in range(10)},winner=winner,target_votes=votes[target],rival=rival,rival_votes=votes[rival],vote_difference=votes[target]-votes[rival],accuracy=votes[target]/200,gap=dist([x['target_minus_max_nontarget'] for x in samples]))
            ab[b]=part
            stored=next(z for z in results[b]['positions'] if (z['split'],z['identity'],z['position'])==key)
            for k,v in [('votes',part['votes']),('recovered_symbol',winner),('accuracy',part['accuracy']),('target_gap',part['gap'])]:equal(stored[k],v,'saved position '+b+'/'+str(key)+'/'+k)
            if winner==target:
                ranking.append(dict(branch=b,split=split,identity=identity,position=pos,target=target,target_votes=votes[target],rival=rival,rival_votes=votes[rival],vote_difference=part['vote_difference']))
        cw=sum(x['correct'] and not y['correct'] for x,y in zip(samplesA,samplesB));wc=sum(not x['correct'] and y['correct'] for x,y in zip(samplesA,samplesB))
        presentation=counts[identity][(pos-1)*200:pos*200]
        row=dict(split=split,identity=identity,position=pos,target=target,
                 A_winner=ab['A']['winner'],B_winner=ab['B']['winner'],
                 A_target_votes=ab['A']['target_votes'],B_target_votes=ab['B']['target_votes'],
                 A_rival=ab['A']['rival'],B_rival=ab['B']['rival'],A_rival_votes=ab['A']['rival_votes'],B_rival_votes=ab['B']['rival_votes'],
                 A_vote_difference=ab['A']['vote_difference'],B_vote_difference=ab['B']['vote_difference'],
                 A_image_accuracy=ab['A']['accuracy'],B_image_accuracy=ab['B']['accuracy'],delta_accuracy_pp=100*(ab['B']['accuracy']-ab['A']['accuracy']),
                 image_correct_to_wrong=cw,image_wrong_to_correct=wc,
                 codeword_correct_to_wrong=ab['A']['winner']==target and ab['B']['winner']!=target,
                 codeword_wrong_to_correct=ab['A']['winner']!=target and ab['B']['winner']==target,
                 stage3_pool_presentations=sum(presentation),pool_images_presented=sum(n>0 for n in presentation),
                 per_image_presentations_min=min(presentation),per_image_presentations_max=max(presentation),
                 id0_symbol=words['id_0'][pos-1],id1_symbol=words['id_1'][pos-1],id2_symbol=words['id_2'][pos-1],
                 B_error_matches_id0=ab['B']['winner']!=target and ab['B']['winner']==words['id_0'][pos-1],
                 B_error_matches_id1=ab['B']['winner']!=target and ab['B']['winner']==words['id_1'][pos-1])
        for b in 'AB':
            for k,v in ab[b]['gap'].items():row[b+'_gap_'+k]=v
            row[b+'_all_votes']=canonical(ab[b]['votes'])
        rows.append(row);changes.append({k:row[k] for k in ('split','identity','position','target','A_winner','B_winner','codeword_correct_to_wrong','codeword_wrong_to_correct','image_correct_to_wrong','image_wrong_to_correct','delta_accuracy_pp')})
        position_details['/'.join(map(str,key))]=ab
        existing=next(x for x in comp['positions'] if (x['split'],x['identity'],x['position'])==key)
        for k,v in [('A_accuracy',ab['A']['accuracy']),('B_accuracy',ab['B']['accuracy']),('delta_accuracy_pp',row['delta_accuracy_pp']),('A_recovered',row['A_winner']),('B_recovered',row['B_winner']),('A_to_B_correct_to_wrong_fraction',cw/200),('A_to_B_wrong_to_correct_fraction',wc/200),('A_target_gap_mean',ab['A']['gap']['mean']),('B_target_gap_mean',ab['B']['gap']['mean'])]:equal(existing[k],v,'comparison position '+k)
    identities=[]
    for b in 'AB':
        for split in ('train','query'):
            for identity in words:
                samples=[x for x in data[b].values() if x['split']==split and x['identity']==identity]
                rr=[x for x in rows if x['split']==split and x['identity']==identity]
                observed=[x[b+'_winner'] for x in rr];errors=[p+1 for p,(x,y) in enumerate(zip(observed,words[identity])) if x!=y]
                dec=decision.decide_identity(observed,registry,list(words),pre['calibration']);score=decision.score_identity_decision(dec,identity)
                saved=next(x for x in results[b]['identities'] if x['identity']==identity and x['split']==split)
                computed=dict(observed_codeword=observed,hamming_distance=len(errors),exact_codeword_match=not errors,symbol_accuracy=1-len(errors)/16,image_accuracy=sum(x['correct'] for x in samples)/3200,target_gap=dist([x['target_minus_max_nontarget'] for x in samples]),**dec,**score)
                for k,v in computed.items():equal(saved[k],v,'identity recovery '+b+'/'+split+'/'+identity+'/'+k)
                equal(comp['identities'][b][results[b]['identities'].index(saved)],saved,'comparison identity copy')
                identities.append(dict(branch=b,split=split,identity=identity,image_accuracy=computed['image_accuracy'],hamming_distance=len(errors),error_positions=errors,observed_codeword=observed,exact_recovery=not errors,symbol_accuracy=computed['symbol_accuracy'],accepted_identity=dec['accepted_identity'],distance_acceptance=dec['distance_based_acceptance']))
    # Verify paired per-sample results directly, including cases that cancel in averages.
    for line in (r/'comparison/paired_samples.jsonl').open():
        x=json.loads(line);a,b=data['A'][x['file_id']],data['B'][x['file_id']]
        equal(x['A_to_B_correct_to_wrong'],a['correct'] and not b['correct'],'paired C-W')
        equal(x['A_to_B_wrong_to_correct'],not a['correct'] and b['correct'],'paired W-C')
        equal(x['B_minus_A_target_gap'],b['target_minus_max_nontarget']-a['target_minus_max_nontarget'],'paired logit delta')
    clean={}
    for branch in 'AB':
        preds=[json.loads(x) for x in (r/branch/'evaluation/clean_predictions.jsonl').open()]
        require([x['index'] for x in preds]==list(range(10000)),'clean evaluation samples')
        clean[branch]=sum(x['target']==x['prediction'] for x in preds)/10000
        equal(clean[branch],results[branch]['clean_accuracy'],'clean accuracy')
    # Input trace shape, exact sample ordering and labels; underlying image tensors not reconstructed.
    trace=read(r/'A/evaluation/input_trace.json');require(len(trace)==292,'eval trace length')
    off=0
    for split in ('train','query'):
        for identity in words:
            samples=[x for x in data['A'].values() if x['split']==split and x['identity']==identity]
            for start in range(0,3200,100):
                rec_in=trace[off];equal(rec_in['file_ids'],[x['file_id'] for x in samples[start:start+100]],'eval trace file ids');equal(rec_in['labels'],[x['target_label'] for x in samples[start:start+100]],'eval trace labels');off+=1
    checks += ['both training traces byte-identical; 120 epochs of exact schedules, quotas, steps and presentation counts recomputed',
               'both initial records identical except exact allowed source records; evaluation input traces byte-identical',
               '19200 paired samples: predictions and gap recomputed from 10 logits; 96 position rows, 12 identity/split/branch outcomes match result.json and comparison.json',
               'recorded server CPU epoch runtime tests: 2 passed, 0 skipped; not rerun locally',
               'CIFAR top1 accuracy recomputed from 10000 recorded predictions per branch; no original test data/model forward used']
    csvsave('all_positions.csv',rows);csvsave('error_changes.csv',changes)
    ranking=sorted(ranking,key=lambda x:(x['split'],x['branch'],x['vote_difference'],x['identity'],x['position']))
    csvsave('closest_correct_positions.csv',ranking)
    save('recomputed_metrics.json',dict(identities=identities,positions=position_details,clean_accuracy=clean,codewords=words,checks=checks,missing_local_counts=dict(missing)))
    print(json.dumps(dict(identities=identities,focus=[x for x in rows if (x['identity'],x['position']) in [('id_2',11),('id_0',5),('id_0',11),('id_1',8),('id_1',13)]],near=[x for split in ('train','query') for b in 'AB' for x in [z for z in ranking if z['split']==split and z['branch']==b][:5]],missing=dict(missing)),ensure_ascii=False,indent=2))
    write_report(r,rows,identities,ranking,counts,missing,checks,clean,rec)
    after={p.relative_to(r).as_posix():sha(p) for p in sorted(r.rglob('*')) if p.is_file()}
    require(before==after,'original result files changed during analysis')
    for p,h in watched.items():require(sha(Path(p))==h,'referenced evidence changed during analysis: '+p)
    save('input_sha256_after.json',after);csvsave('evidence_sha256.csv',evidence)
    save('verification.json',dict(passed=True,actual_result_root=str(r),searched_folders=['artifact','artifacts'],candidate_count=1,
                                  result_file_count=len(before),all_original_result_hashes_unchanged=True,
                                  checked_local_evidence_files=len(watched),evidence_status_counts=dict(Counter(x['status'] for x in evidence)),
                                  missing_local_counts=dict(missing),checks=checks,model_deserialization=False,model_forward=False,training=False,images_generated=False))
    (OUT/'analysis_script.py').write_bytes(Path(__file__).read_bytes())
    print('REPORT: '+str(OUT/'report.md'))


def write_report(r,rows,identities,ranking,counts,missing,checks,clean,recovery):
    def row(split,identity,pos):return next(x for x in rows if (x['split'],x['identity'],x['position'])==(split,identity,pos))
    def ident(b,split,identity):return next(x for x in identities if (x['branch'],x['split'],x['identity'])==(b,split,identity))
    def pct(x):return '%.2f%%'%(100*x)
    rel='../../'+r.relative_to(ROOT).as_posix()
    lines=['# 阶段三配对条件消融：恢复结果只读复核','',
      '**结论：B提高了三个身份的平均图片正确率，但新身份 id_2 的 query 第11位由正确多数票变成错误多数票，完整代码字从16/16降至15/16。旧身份错误位置逐一重算后没有位置交换或抵消修复；不能把平均准确率提升写成完整恢复改善。**','',
      f'实际结果目录为 `{r.relative_to(ROOT).as_posix()}`。同时检查了 artifact 和 artifacts：artifact 不存在，artifacts 中仅一个同名结果目录；没有按时间选择。所有分析只读JSON和文件字节，不反序列化模型、不做前向、不训练、不生成图片、不调参。','',
      '## 1. 完整性、配对与证据范围','',
      '下载目录内预检、A/B训练、A/B评估、comparison六个完成标记均为passed；全部所引本地文件SHA256一致。recovery中的A复制清单和原A绝对路径审计哈希，与下载的对应副本逐一匹配。A/B训练trace逐字节相同；按原纯调度规则重算120轮水印引用、配额、标签、呈现次数及普通索引完整排列，预算一致。两支各6,000,000普通呈现、120,000水印呈现和60,000更新；有效配对合计12,000,000/240,000/120,000，评估另计58,400图片前向。旧失败B的额外尝试不在该有效配对预算内。','',
      'A/B初始记录除source外完全相同，包含父模型/初始模型摘要、空SGD状态及参数组、CPU/CUDA RNG摘要、环境；评估输入trace也逐字节相同。现有本地阶段二权重字节可对照预检固定SHA256核验，但本轮没有用权重重算内部张量状态。','',
      'A保持原v2来源，B记录修复包来源。本地交付源码与各自记录一致，RECOVERY_CONTRACT中固定的允许差异及SOURCE_CHANGES.diff哈希均通过；paired_epoch函数体未变，仅增加原watermark_margin_loss导入。最终比较明确为跨修复版本，sources_byte_identical=false。原始source字段未改写。','',
      '服务器runtime_tests记录两项CPU真实更新测试均成功、0跳过。本地核验了该记录、所属修复源码及其在恢复记录中的一致性，**未重新执行运行时测试**。GPU确定性、实际执行模型/BN状态不变及tensor摘要确来自当时输入，属于服务器运行记录证据；本地只确认这些记录自洽和配对一致，不将记录核验冒充重新运行。','',
      f'缺少本地原始材料：{dict(missing)}。具体服务器绝对路径逐条保留在 [evidence_sha256.csv](evidence_sha256.csv) 的 MISSING_LOCAL 行；不改写历史路径。当前缺失主要是train/query的19,200张原图、6份labels、2份manifest及7个CIFAR文件。本轮不能重验图片像素/标签语义、原始CIFAR目标或重新计算增强tensor摘要，只能核验下载的inventory/trace与原预测。旧服务器A本体、失败B目录和原服务器源码目录未直接访问；A下载副本及本地固定源码包的字节可核验。','',
      '输入文件分析前后SHA256一致，见 [前](input_sha256_before.json)、[后](input_sha256_after.json) 和 [核验记录](verification.json)。没有缺失此次原预测、完成标记、权重或trace文件。','',
      '## 2. 从原始logits与预测重算的身份结果','',
      '每身份每split 3,200张；每位置200张。所有38,400组10类logits重算top-1及目标分数差，与保存预测一致；96个位置对比组、身份级恢复/归因与已存result.json、comparison.json一致。统一判定使用固定阈值14（严格<），距离条件还须结合唯一精确代码字匹配及激活范围；密码学绑定仍未验证。','',
      '| split / 身份 | 图片正确率 A→B | 代码字符号正确率 A→B | 汉明距离 A→B | A错误位置 → B错误位置 | 精确恢复 / 接受身份 A→B |','|---|---:|---:|---:|---|---|']
    for split in ('train','query'):
        for i in counts:
            a,b=ident('A',split,i),ident('B',split,i)
            lines.append(f"| {split} / {i} | {pct(a['image_accuracy'])}→{pct(b['image_accuracy'])} | {pct(a['symbol_accuracy'])}→{pct(b['symbol_accuracy'])} | {a['hamming_distance']}→{b['hamming_distance']} | {a['error_positions']}→{b['error_positions']} | {a['exact_recovery']}/{a['accepted_identity']} → {b['exact_recovery']}/{b['accepted_identity']} |")
    lines += ['',f"普通CIFAR测试逐图记录重算：A={pct(clean['A'])}，B={pct(clean['B'])}，+{100*(clean['B']-clean['A']):.2f}个百分点。未进行普通分类模型前向。",'',
      '## 3. 新身份 id_2 第11位：准确率均值提高但多数票翻转','',
      '目标符号为4；旧身份同位置 id_0=9、id_1=7。B在query的错误胜出符号9等于id_0同位置符号，不等于id_1。这里只是符号关联，不证明由id_0造成错误，也不证明梯度冲突。','',
      '| split | 目标 | A胜出 / 目标票 / 最大竞争票 / 票差 | B胜出 / 目标票 / 最大竞争票 / 票差 | 图片正确率 A→B | A对→B错 / A错→B对 |','|---|---:|---|---|---:|---:|']
    for split in ('train','query'):
        x=row(split,'id_2',11)
        lines.append(f"| {split} | 4 | {x['A_winner']} / {x['A_target_votes']} / {x['A_rival']}:{x['A_rival_votes']} / {x['A_vote_difference']:+d} | {x['B_winner']} / {x['B_target_votes']} / {x['B_rival']}:{x['B_rival_votes']} / {x['B_vote_difference']:+d} | {pct(x['A_image_accuracy'])}→{pct(x['B_image_accuracy'])} | {x['image_correct_to_wrong']} / {x['image_wrong_to_correct']} |")
    x=row('train','id_2',11)
    lines += ['',f"该位置训练池200张中实际呈现过{x['pool_images_presented']}张，两支每张呈现次数一致，总{x['stage3_pool_presentations']}次，单图范围{x['per_image_presentations_min']}–{x['per_image_presentations_max']}次；这是本阶段次数，不是历史总次数。query的presentation_count=0表示未用于本阶段更新，并非没有该位置训练数据。",'',
      '目标logit减最大非目标logit分布（原始分数差，非概率或校准置信度）：','',
      '| split / 分支 | 均值 | 中位数 | p10 | p90 | 最小 / 最大 | ≤0比例 |','|---|---:|---:|---:|---:|---:|---:|']
    for split in ('train','query'):
        x=row(split,'id_2',11)
        for b in 'AB':
            lines.append(f"| {split} / {b} | {x[b+'_gap_mean']:.6f} | {x[b+'_gap_median']:.6f} | {x[b+'_gap_p10']:.6f} | {x[b+'_gap_p90']:.6f} | {x[b+'_gap_min']:.6f} / {x[b+'_gap_max']:.6f} | {pct(x[b+'_gap_fraction_le_zero'])} |")
    q=row('query','id_2',11);train=row('train','id_2',11)
    gain=round((ident('B','query','id_2')['image_accuracy']-ident('A','query','id_2')['image_accuracy'])*3200)
    lines += ['',f"id_2 query总正确图片净增{gain}张，其中第11位净减{q['image_correct_to_wrong']-q['image_wrong_to_correct']}张，其他15位合计净增{gain+q['image_correct_to_wrong']-q['image_wrong_to_correct']}张。平均图片准确率可上升，而只要一个位置的胜出符号错误，完整16位精确恢复就失败。该query位置99:96→96:99仅跨越很小的离散票数边界；其余票为7:4、3:1，不能把目标票低于100就直接判错。",'',
      '该query位置平均logit差从负转正但目标正确图片减少：分数差的均值受幅度影响，图片正确率主要由逐样本分数符号/平票规则决定，多数票又是类别计数。正均值不意味着多数图片或多数票正确。训练池表现与query方向不一致，支持描述为该固定样本下查询泛化差异及投票边界变化，而非仅凭这一位认定新身份训练失败。','',
      '## 4. 全部位置错误转移与接近平票位置','',
      '[全部位置表](all_positions.csv)含48位置×train/query=96行、全部10类票数、logit分布、逐样本转移及呈现次数；[错误变化表](error_changes.csv)对每行明确标记代码字对→错/错→对及图片转移。','',
      '| split | 代码字正确→错误位置 | 代码字错误→正确位置 | 错误符号发生变化的位置 |','|---|---|---|---|']
    for split in ('train','query'):
        rs=[x for x in rows if x['split']==split]
        cw=[f"{x['identity']}第{x['position']}位" for x in rs if x['codeword_correct_to_wrong']]
        wc=[f"{x['identity']}第{x['position']}位" for x in rs if x['codeword_wrong_to_correct']]
        wrongchange=[f"{x['identity']}第{x['position']}位" for x in rs if x['A_winner']!=x['target'] and x['B_winner']!=x['target'] and x['A_winner']!=x['B_winner']]
        lines.append(f"| {split} | {cw or '无'} | {wc or '无'} | {wrongchange or '无'} |")
    for split in ('train','query'):
        rs=[x for x in rows if x['split']==split];cw=sum(x['image_correct_to_wrong'] for x in rs);wc=sum(x['image_wrong_to_correct'] for x in rs)
        cancelling=[f"{x['identity']}第{x['position']}位({x['image_correct_to_wrong']}↔{x['image_wrong_to_correct']})" for x in rs if x['image_correct_to_wrong']==x['image_wrong_to_correct']>0]
        lines += ['',f"{split}逐图片对→错{cw}张、错→对{wc}张，净增{wc-cw}张正确。相同位置内两向转移都存在的有{sum(x['image_correct_to_wrong']>0 and x['image_wrong_to_correct']>0 for x in rs)}处；净变化为0但两向样本发生抵消的为：{', '.join(cancelling) or '无'}。因此代码字错误位置不变并不意味着逐图片预测不变。"]
    lines += ['', '按“目标票−最大非目标类别票”从小到大列出每分支/split最接近平票的正确位置（完整排序见 [排序表](closest_correct_positions.csv)）。平票取最小类别；这是离散票差，不是logit间隔。','',
      '| split / 分支 | 正确位置 | 目标票 | 最大竞争票 | 票差 |','|---|---|---:|---:|---:|']
    for split in ('query','train'):
        for b in 'AB':
            for z in [x for x in ranking if x['split']==split and x['branch']==b][:3]:
                lines.append(f"| {split} / {b} | {z['identity']}第{z['position']}位，目标{z['target']} | {z['target_votes']} | {z['rival']}:{z['rival_votes']} | {z['vote_difference']} |")
    lines += ['', 'id_2第11位A的4领先9三票；两张原4票改投9即可翻转为97:98。B中9领先4三票，两张9票改投4可改为98:97。这是现有200张样本的组合敏感性说明，不是新增预测或稳定性概率。id_1第13位B虽仍错，但目标3:91落后5:95四票；两张5改投3会93:93，按小符号规则恢复3。不能据此断言更多数据必然修复。','',
      '## 5. 旧身份重点位置与解释','',
      '| 身份/位置 | train正确率 A→B（对→错/错→对） | query正确率 A→B（对→错/错→对） | query胜出 A→B | 实际训练呈现总数 / 覆盖张数 |','|---|---|---|---|---:|']
    for i,p in [('id_0',5),('id_0',11),('id_1',8),('id_1',13)]:
        t,q=row('train',i,p),row('query',i,p)
        lines.append(f"| {i}第{p}位 | {pct(t['A_image_accuracy'])}→{pct(t['B_image_accuracy'])}（{t['image_correct_to_wrong']}/{t['image_wrong_to_correct']}） | {pct(q['A_image_accuracy'])}→{pct(q['B_image_accuracy'])}（{q['image_correct_to_wrong']}/{q['image_wrong_to_correct']}） | {q['A_winner']}→{q['B_winner']} | {t['stage3_pool_presentations']} / {t['pool_images_presented']} |")
    allshown=sum(n>0 for values in counts.values() for n in values)
    lines += ['',f'从逐步采样记录重算，本次train池共9,600张中实际至少呈现过{allshown}张。因此本次可将这些图片称为阶段三实际呈现样本；不是预先假定训练池全被使用。', '',
      '- **实际呈现训练图片上的不足**：id_0第5位在train仍由5胜出，且B较A更差（43.5%→42%），不是只在query出错。可说旧身份这批呈现过的图片仍有保持/拟合不足；没有共同父模型对这批图片的确定性预测，不能据此计算从阶段二到三“遗忘了多少”。',
      '- **train/query泛化差异**：id_1第8位train改善77%→82.5%，query却40.5%→35.5%，两支query均错。新身份id_2第11位train的变化与query翻转也不一致。该差异与训练/查询输入不同、固定模型的泛化表现有关，但不是已识别原因。train使用确定性评估预处理，不能与在线增强训练准确率直接等同。',
      '- **阈值与聚合边界**：id_0第11位query两支均正确；id_1第13位query改善40%→45.5%但3仍未超过5；id_2第11位query损失3张净正确图片即翻转。平均图片指标对全池求均值，精确代码字要求每个位置胜出都正确，方向不同是可由原预测验证的聚合结果。','',
      '## 6. 条件结论及最小下一步','',
      '在共同且已有margin训练历史的阶段二模型条件下，本次stage3 B（weight=0.5、margin=1）相对A（weight=0）的平均图片指标总体提高，但没有修复旧身份的代码字错误，并新增id_2 query第11位错误，query精确恢复身份数由1/3变为0/3；不能称间隔项改善了完整代码字恢复或对每个身份/位置均有利。该结论仅属于这一次严格输入配对、跨允许修复版本的条件消融，不是全流程有无margin比较。','',
      '最小下一步是保留现有配置与结果，先补齐/归档原始manifest、labels及已有train/query文件或服务器只读文件核验记录，使输入语义与字节证据完整；并补充共同阶段二固定模型在相同train/query样本的已存在诊断记录（若有），才能区分阶段三绝对遗忘与A/B相对差别。本报告不安排新训练或模型前向。',
      '若要解释为何第11位及第8位呈现这种模式，目前仍缺对机制的独立证据：现有logits/票数不能证明参数或梯度冲突；区域隔离需另外的局部冲突/归因证据，改变图案需验证实际图案可区分性，增加权重需独立验证而不能拿此开发query调参。现有样本近票结果也不足以说明泛化稳定性；之后若讨论方法优越性需预先规定的独立数据和重复性证据。本轮不提出自动增加权重、区域隔离或修改身份图案。','',
      'query仍为已使用的开发诊断集，未用于本次更新不等于未接触最终测试集；单次配对不证明统计显著性或完整方法优越性，密码学绑定未验证，区域隔离未实现。','',
      '## 证据入口','',
      f'- [恢复溯源]({rel}/recovery.json)、[原预检]({rel}/preflight.json)、[配对比较]({rel}/comparison/comparison.json)。',
      f'- [A原始样本]({rel}/A/evaluation/samples.jsonl)、[B原始样本]({rel}/B/evaluation/samples.jsonl)：含完整logits、目标/预测和呈现次数。',
      f'- [A训练trace]({rel}/A/training_trace.jsonl)、[B训练trace]({rel}/B/training_trace.jsonl)：真实索引、批次、标签及输入摘要。',
      '- [全部位置表](all_positions.csv)、[错误转移表](error_changes.csv)、[最接近平票排序](closest_correct_positions.csv)、[重算详情](recomputed_metrics.json)。',
      '- [逐文件证据路径/SHA256/状态](evidence_sha256.csv)、[核验记录](verification.json)、[复核脚本](analysis_script.py)。所有引用绝对服务器路径只作为证据记录，未改写。','']
    with (OUT/'report.md').open('x',encoding='utf-8',newline='\n') as f:f.write('\n'.join(lines))


if __name__=='__main__':main()
