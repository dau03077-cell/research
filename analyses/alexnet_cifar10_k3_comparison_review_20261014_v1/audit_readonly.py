"""Standard-library-only source/package audit. No torch, forward or training imports."""
import hashlib
import json
import tarfile
from pathlib import Path

OUT=Path(__file__).resolve().parent
WM=OUT.parents[1]
FED=WM.parent/'FedIPR'
EXT=FED/'deliverables/fedipr_ext3200_20260925_v1/FedIPR_ext3200'
NAMES=['continual_codeword_alexnet_k3_20261009_v1','clean_alexnet_m0_20261009_v1']

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def read(p):return json.loads(p.read_text(encoding='utf-8'))

def main():
    target=OUT/'evidence.json'
    if target.exists():raise FileExistsError('Analysis evidence already exists; never overwrite')
    evidence={};checks={};receipts=[]
    def observe(p,expected=None):
        value=sha(p)
        if expected is not None:assert value==expected,str(p)
        evidence[str(p.resolve())]=dict(sha256_before=value,bytes=p.stat().st_size,
                                      validation='matches recorded SHA256' if expected else 'read-only evidence hashed')
        return value
    for name in NAMES:
        root=WM/'implementations'/name;manifest=read(root/'SOURCE_MANIFEST.json')
        observe(root/'SOURCE_MANIFEST.json')
        for file,value in manifest['files'].items():observe(root/file,value)
        for line in (root/'SHA256SUMS').read_text().splitlines():
            value,file=line.split('  ',1);observe(root/file,value)
        observe(root/'SHA256SUMS')
        tests=read(root/'LOCAL_RUNTIME_TESTS.json')
        assert tests['passed'] and tests['skipped']==0
        assert tests['source']['manifest_sha256']==sha(root/'SOURCE_MANIFEST.json')
        assert tests['source']['files']==manifest['files']
        receipts.append(dict(package=name,tests_recorded=tests['tests_run'],skipped=tests['skipped'],
                             result='previous recorded CPU execution; not rerun in this read-only review'))
        archive=WM/'deliverables'/(name+'.tar.gz');checksum=archive.with_name(archive.name+'.sha256')
        observe(checksum);observe(archive,checksum.read_text().split()[0])
        with tarfile.open(archive,'r:gz') as tar:
            files={m.name[len(name)+1:]:m for m in tar.getmembers()}
            assert len(files)==len(tar.getmembers())
            for file,member in files.items():
                assert member.isfile() and member.name.startswith(name+'/') and '..' not in Path(file).parts
                assert hashlib.sha256(tar.extractfile(member).read()).hexdigest()==sha(root/file)
        checks[name+'_archive_matches_local']=True
    original=WM/'artifacts/continual_codeword_full_k3_20260918_v1/run.json'
    header=read(original);observe(original)
    old=WM/'implementations/continual_codeword_20260918_v1'
    for name,value in header['source']['files'].items():observe(old/name,value)
    new=WM/'implementations'/NAMES[0]
    cfg=read(new/'configs/k3.json')
    assert {k:v for k,v in cfg.items() if k not in ('architecture','experiment')}==header['config']
    checks['all_original_formal_K3_configuration_fields_preserved']=True
    for name in ('method/protocol.py','method/legacy.py','method/data.py'):
        assert sha(new/name)==sha(old/name)
    checks['protocol_replay_and_data_source_unchanged']=True
    ext_manifest=read(EXT/'SOURCE_SHA256.json');observe(EXT/'SOURCE_SHA256.json')
    names=['models/alexnet.py','models/layers/conv2d.py','models/layers/passportconv2d_private.py',
           'configs/alexnet_passport.json','configs/ext3200_k3.json','run_extended_stage.py',
           'utils/datasets.py','utils/continual.py','experiments/utils.py','experiments/trainer_private.py',
           'experiments/continual.py','extension/accounting.py','extension/server.py','DATA_PLAN.md','AUTODL.md']
    for name in names:observe(EXT/name,ext_manifest[name])
    for name in names[:3]:
        assert sha(EXT/name)==sha(new/name)==sha(WM/'implementations'/NAMES[1]/name)
    checks['three_exact_ext3200_model_files_equal_in_both_packages']=True
    m0cfg=read(WM/'implementations'/NAMES[1]/'config.json')
    assert m0cfg['epochs']==120 and m0cfg['lr']==.01 and m0cfg['scheduler'] is None
    assert m0cfg['batch_size']==100 and m0cfg['train_count']*m0cfg['epochs']==6000000
    checks['clean_M0_120_epochs_6000000_presentations_60000_steps']=True
    # Filename-only candidate inventory. Never inspect private directories or pickle models.
    candidates=[]
    for project in (WM,FED):
        for name in ('artifacts','artifact','m0_runs','m0_provenance','diagnostics','runs','outputs','outputs_continual_formal'):
            root=project/name
            if not root.exists():continue
            for p in root.rglob('*'):
                if not p.is_file() or 'private' in p.relative_to(root).parts:continue
                if p.name=='final_m0.pt' or 'pending_contract' in p.name or ('alexnet' in p.name.lower() and p.suffix=='.json'):
                    candidates.append(str(p))
    checks['local_M0_candidate_paths_in_named_output_roots']=candidates
    for path,row in evidence.items():
        row['sha256_after']=sha(Path(path));row['unchanged']=row['sha256_after']==row['sha256_before']
        assert row['unchanged'],path
    result=dict(scope='CIFAR-10 AlexNet K=3 only; no CIFAR-100 activity, no forward/training, no server contact',
                passed=True,checks=checks,prior_test_receipts=receipts,evidence_files=evidence,
                limitation='Historical ext3200 runtime result bundle not located in inspected projects; code/config evidence is not server execution verification')
    with target.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,ensure_ascii=False)
    print('Read-only evidence files verified:',len(evidence),'checks:',json.dumps(checks))

if __name__=='__main__':main()
