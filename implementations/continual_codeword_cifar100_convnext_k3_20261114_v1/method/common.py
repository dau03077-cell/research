import hashlib
import json
import os
import platform
from pathlib import Path

VERSION = 'continual-codeword-proxy-v1'
# CIFAR-100 clean ConvNeXt-T M0 (m0_runs/cifar100_convnext_t_m0_v1/final_m0.pt, test 6880/10000).
M0_SHA = 'd7d926654255c710096c6f68cf169d085f00091d34153e936e5a9f17bb445e78'
M0_RELATIVE = 'm0_runs/cifar100_convnext_t_m0_v1/final_m0.pt'
CIFAR_RELATIVE = 'data/cifar-100-python'
NUM_CLASSES = 100
# Codeword symbol s (0..9) is the CIFAR-100 fine class with index s. The 10 clean class
# references in the proxy bank are the references of exactly these symbol classes.
SYMBOLS = 10
FEATURE_DIM = 768
SOURCE = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def append(f, value):
    f.write(canonical(value).decode() + '\n')
    f.flush()


def snapshot(root):
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(Path(root).rglob('*'))
            if p.is_file() and p != Path(root) / 'complete.json'}


def seal(root, **metadata):
    write(Path(root) / 'complete.json', dict(passed=True, files=snapshot(root), **metadata))


def verify(root):
    root = Path(root)
    require((root / 'complete.json').is_file(), 'Incomplete directory retained; refusing reuse/overwrite: ' + str(root))
    record = read(root / 'complete.json')
    require(record.get('passed') is True and record['files'] == snapshot(root), 'Sealed artifact changed: ' + str(root))
    return record


def reserve(root):
    Path(root).mkdir(parents=True, exist_ok=False)
    return Path(root)


def source_record():
    record = read(SOURCE / 'SOURCE_MANIFEST.json')
    for name, expected in record['files'].items():
        require(sha(SOURCE / name) == expected, 'Source mismatch: ' + name)
    actual = {p.relative_to(SOURCE).as_posix() for p in SOURCE.rglob('*.py') if '__pycache__' not in p.parts}
    require(actual == {n for n in record['files'] if n.endswith('.py')}, 'Unexpected/missing Python source')
    return {'version': VERSION, 'manifest_sha256': sha(SOURCE / 'SOURCE_MANIFEST.json'), **record}


def tensor_sha(t):
    a = t.detach().cpu().contiguous()
    return digest(canonical([str(a.dtype), list(a.shape)]) + a.numpy().tobytes())


def state_sha(model):
    return digest(canonical({k: tensor_sha(v) for k, v in model.state_dict().items()}))


def seed_all(seed):
    import random
    import numpy as np
    import torch
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def environment(device):
    import torch
    import torchvision
    import numpy
    import PIL
    return dict(python=platform.python_version(), torch=torch.__version__, torchvision=torchvision.__version__,
                numpy=numpy.__version__, pillow=PIL.__version__, cuda=torch.version.cuda, device=device,
                device_name=torch.cuda.get_device_name(0) if device.startswith('cuda') else platform.processor(),
                deterministic_algorithms=True, cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                limitation='No cross-hardware/version bitwise reproducibility claim; unsupported deterministic ops fail closed.')
