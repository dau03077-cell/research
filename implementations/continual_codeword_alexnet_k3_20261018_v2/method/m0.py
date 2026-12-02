"""Fail-closed M0 provenance contract, separate from the immutable source bundle."""
from pathlib import Path
import re
from models import ARCHITECTURE
from .common import require,read,sha,state_sha
from .core import load_model,MEAN,STD

def validate_m0(contract_path):
    contract_path=Path(contract_path).resolve()
    c=read(contract_path)
    require(c.get('status')=='reviewed_clean_m0','BLOCKED: no reviewed clean AlexNet M0; proposal requires user confirmation')
    require(c.get('architecture')==ARCHITECTURE,'M0 architecture provenance mismatch')
    require(c.get('owner_attests_unwatermarked') is True,'Missing owner clean-model attestation')
    require(c.get('watermark_training_presentations')==0,'Watermarked model cannot be M0')
    require(c.get('normalization')==dict(mean=list(MEAN),std=list(STD)),
            'M0 normalization differs: stop for explicit review; no silent preprocessing change')
    require(c.get('dataset')=='CIFAR-10' and c.get('num_classes')==10 and c.get('input_shape')==[3,32,32],'M0 input/task provenance')
    require(isinstance(c.get('review_note'),str) and c['review_note'].strip(),'Missing provenance review note')
    require(isinstance(c.get('checkpoint_sha256'),str) and re.fullmatch('[0-9a-f]{64}',c['checkpoint_sha256']), 'Missing pinned M0 SHA256')
    p=Path(c['checkpoint']).resolve()
    require(p.is_file() and sha(p)==c['checkpoint_sha256'],'M0 missing/hash mismatch; no fallback')
    evidence=c.get('evidence_sha256')
    require(isinstance(evidence,dict) and evidence,'Clean training source/config/log evidence required')
    require(set(c.get('required_evidence_roles',{}))=={'source','config','training_log','completion'},'Four M0 provenance evidence roles required')
    for path in c['required_evidence_roles'].values():require(path in evidence,'Evidence role not hashed')
    for path,expected in evidence.items():
        require(Path(path).is_file() and sha(path)==expected,'M0 evidence missing/hash mismatch: '+path)
    model,raw=load_model(p,'cpu')
    require(not any(k in raw for k in ('stage','active_prefix','registry','passport_kwargs','global_round','trigger_manifest')),
            'Watermark/stage provenance detected; not an approved clean M0')
    return dict(contract_path=str(contract_path),contract_sha256=sha(contract_path),checkpoint=str(p),
                checkpoint_sha256=c['checkpoint_sha256'],state_sha256=state_sha(model),architecture=ARCHITECTURE,
                inputs={str(p):sha(p),str(contract_path):sha(contract_path),**evidence},
                cleanliness='owner attestation plus inspected provenance; hash alone does not establish absence of watermark')
