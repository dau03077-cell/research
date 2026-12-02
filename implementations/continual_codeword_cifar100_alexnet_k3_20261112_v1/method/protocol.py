"""Domain-separated identity x position patches; no symbol-derived color rule."""
import hashlib
import hmac
import io
from collections import Counter
import numpy as np
import torch
from PIL import Image
from .common import VERSION, canonical, digest, require, NUM_CLASSES

SPLITS = ('trigger_opt', 'embed_train', 'dev_query', 'final_query')
RULE = dict(version=VERSION, mask=[10, 22, 10, 22], channels='RGB',
            operation='overwrite', quantization='floor(clamp(x,0,1)*255+0.5)',
            background='independent uniform uint8 RGB 32x32; PCG64 seeded by HMAC-SHA256 domain',
            patch_initialization='HMAC(secret identity key, protocol/patch/position); independent of symbol and split')
RULE_SHA = digest(canonical(RULE))


def stream(key, domain, *parts):
    payload = canonical([VERSION, domain, *parts])
    seed = int.from_bytes(hmac.new(bytes.fromhex(key), payload, hashlib.sha256).digest(), 'big')
    return np.random.Generator(np.random.PCG64(seed))


def initial_patches(key):
    return torch.from_numpy(np.stack([stream(key, 'patch', p).random((3, 12, 12), dtype=np.float32)
                                     for p in range(16)]))


def background(key, run_id, identity, split, position, index):
    require(split in SPLITS + ('unregistered_query',), 'Unknown background domain')
    return torch.from_numpy(stream(key, 'background', run_id, identity, split, position, index)
                            .integers(0, 256, (3, 32, 32), dtype=np.uint8))


def trigger_batch(key, run_id, identity, update, per_position, pool_size, device):
    # This API cannot accept query split; only trigger_opt is accessible.
    refs = [(p, (update * per_position + k) % pool_size) for p in range(16) for k in range(per_position)]
    x = torch.stack([background(key, run_id, identity, 'trigger_opt', p, i) for p, i in refs]).to(device).float() / 255
    return x, torch.tensor([p for p, _ in refs], device=device), refs


def codeword(key):
    return stream(key, 'codeword').integers(0, 10, 16).tolist()


def png_bytes(pixels):
    require(pixels.dtype == torch.uint8 and pixels.shape == (3, 32, 32), 'PNG expects quantized RGB')
    data = io.BytesIO()
    Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy()).save(data, format='PNG')
    return data.getvalue()


def decode(raw):
    with Image.open(io.BytesIO(raw)) as im:
        require(im.mode == 'RGB' and im.size == (32, 32), 'PNG format mismatch')
        return torch.from_numpy(np.array(im, copy=True)).permute(2, 0, 1)


def decide(groups, registry, active):
    """Source-blind top-1 only. No expected identity, feature, proxy or logit argument."""
    require(len(groups) == 16 and len({len(g) for g in groups}) == 1 and len(groups[0]) > 0, '16 equally sized positions required')
    require(all(type(v) is int and 0 <= v < NUM_CLASSES for g in groups for v in g), 'Only class top-1 allowed')
    require(len({e['identity'] for e in registry}) == len(registry), 'Duplicate identity')
    require(set(active).issubset({e['identity'] for e in registry}), 'Unknown active identity')
    observed = [min(Counter(g), key=lambda v: (-g.count(v), v)) for g in groups]
    exact = [e['identity'] for e in registry if e['codeword'] == observed]
    distances = {e['identity']: sum(a != b for a, b in zip(observed, e['codeword'])) for e in registry}
    accepted = exact[0] if len(exact) == 1 and exact[0] in active else None
    return dict(observed_codeword=observed, exact_matches=exact, accepted_identity=accepted,
                distances=distances, active_prefix=list(active), tie_rule='smallest symbol',
                decision_rule='unique exact registered codeword AND active identity; no calibrated distance threshold',
                cryptographic_binding='unverified', full_chain_false_attribution='not_tested')
