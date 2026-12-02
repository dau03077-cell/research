"""Integrity utilities; writes are exclusive, never resumptive."""
import hashlib
import json
import os
import platform
import random
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
EXPERIMENT='clean_alexnet_m0_20261009_v1'

def require(ok,message):
    if not ok:raise ValueError(message)

def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(value):return hashlib.sha256(value).hexdigest()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,value):
    with Path(path).open('x',encoding='utf-8') as f:
        json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
def append(log,value):log.write(canonical(value).decode()+'\n');log.flush()
def tensor_sha(t):
    t=t.detach().cpu().contiguous()
    return digest(canonical([str(t.dtype),list(t.shape)])+t.numpy().tobytes())
def state_sha(model):return digest(canonical({k:tensor_sha(v) for k,v in model.state_dict().items()}))
def snapshot(root):
    root=Path(root)
    return {p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob('*'))
            if p.is_file() and p!=root/'complete.json'}
def seal(root,**metadata):write(Path(root)/'complete.json',dict(passed=True,files=snapshot(root),**metadata))
def verify(root):
    root=Path(root)
    require((root/'complete.json').is_file(),'Incomplete output retained; no overwrite or automatic restart: '+str(root))
    r=read(root/'complete.json')
    require(r['passed'] is True and r['files']==snapshot(root),'Completed output integrity mismatch')
    return r
def source_record():
    r=read(ROOT/'SOURCE_MANIFEST.json')
    for p,h in r['files'].items():require(sha(ROOT/p)==h,'Source changed: '+p)
    actual={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*.py') if '__pycache__' not in p.parts}
    require(actual=={p for p in r['files'] if p.endswith('.py')},'Unexpected/missing Python source')
    return dict(manifest_sha256=sha(ROOT/'SOURCE_MANIFEST.json'),**r)
def seed_all(seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
def environment(device):
    import torchvision,PIL
    return dict(python=platform.python_version(),torch=str(torch.__version__),torchvision=str(torchvision.__version__),
                numpy=np.__version__,pillow=PIL.__version__,cuda=torch.version.cuda,device=device,
                device_name=torch.cuda.get_device_name(0) if device=='cuda' else platform.processor(),
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                reproducibility='No cross-hardware/version bitwise guarantee; unsupported deterministic operations stop')
