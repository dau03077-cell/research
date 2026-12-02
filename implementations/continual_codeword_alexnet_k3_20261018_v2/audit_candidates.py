"""Read-only local model inventory. No forwards; no private key files opened."""
import hashlib
import json
from pathlib import Path
import torch

OUT=Path(__file__).resolve().parent/'audit'
ROOT=Path(__file__).resolve().parents[2]
FED=ROOT.parent/'FedIPR'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    rows=[]
    for root in (ROOT,FED):
        for p in sorted(root.rglob('*')):
            if not p.is_file() or p.suffix not in ('.pth','.pt','.t7','.ckpt'):continue
            if any(v.startswith('.') or v in ('site-packages','_validation_env','private') for v in p.relative_to(root).parts):continue
            if 'implementations/continual_codeword_alexnet' in p.as_posix():continue
            before=sha(p)
            row=dict(path=str(p),bytes=p.stat().st_size,sha256=before)
            try:
                raw=torch.load(p,map_location='cpu',weights_only=True)
                state=raw.get('state_dict',raw.get('net',raw)) if isinstance(raw,dict) else None
                if not isinstance(state,dict):raise ValueError('not a tensor state dict')
                tensors={k:v for k,v in state.items() if isinstance(v,torch.Tensor)}
                if 'classifier.weight' in tensors:
                    row['architecture']='AlexNet-like state_dict'
                    row['classifier_shape']=list(tensors['classifier.weight'].shape)
                    row['passport_bn_layers']=[k for k in tensors if k.endswith('bn.running_mean')]
                elif 'linear.weight' in tensors:
                    row['architecture']='ResNet-like state_dict';row['classifier_shape']=list(tensors['linear.weight'].shape)
                else:row['architecture']='registered asset or unknown state layout'
                row['metadata_fields']=[k for k in raw if k!='state_dict'] if isinstance(raw,dict) and 'state_dict' in raw else []
                # Only public provenance fields, never entire checkpoint/RNG/key values.
                for key in ('stage','global_round','model_name','architecture','task'):
                    if isinstance(raw,dict) and isinstance(raw.get(key),(str,int,float,bool)):row['recorded_'+key]=raw[key]
            except Exception as exc:
                row['architecture']='not inspected by restricted tensor loader'
                row['safe_load_status']=type(exc).__name__ # no unsafe unpickling fallback
            row['unwatermarked_eligibility']='REJECT: no reviewed architecture-compatible clean provenance'
            if p.name=='M0.pth':row['unwatermarked_eligibility']='REJECT: shared M0 sidecar identifies WatermarkNN PreAct ResNet18'
            elif any(v in p.parts for v in ('runs','outputs_continual_formal','outputs')):
                row['unwatermarked_eligibility']='REJECT: FedIPR watermark training output, not clean M0'
            elif 'training' in p.parts or 'checkpoint' in p.parts:
                row['unwatermarked_eligibility']='REJECT: no clean AlexNet provenance; historical WatermarkNN model/asset'
            row['unchanged_after_read']=sha(p)==before
            rows.append(row)
    side=FED/'shared/M0.pth.json';meta=json.loads(side.read_text(encoding='utf-8'))
    result=dict(roots_searched=[str(ROOT),str(FED)],checkpoints=rows,
                shared_m0_sidecar=dict(path=str(side),sha256=sha(side),model=meta['model_info']['model'],
                                       original_sha256=meta['original_sha256'],cleanliness=meta['cleanliness']),
                accepted_alexnet_m0=None,training_performed=False,model_forward=False)
    with (OUT/'M0_SEARCH.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,ensure_ascii=False)
    print('Checkpoint candidates:',len(rows),'accepted clean AlexNet M0: 0; source bytes unchanged:',all(r['unchanged_after_read'] for r in rows))

if __name__=='__main__':main()
