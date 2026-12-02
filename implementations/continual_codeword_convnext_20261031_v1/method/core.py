"""Actual classifier features, PSP/TPA, frozen-encoder trigger step, mixed update."""
from contextlib import contextmanager
import torch
from torch import nn
from torch.nn import functional as F
from .common import require, state_sha, tensor_sha
from .legacy import watermark_margin_loss

MEAN = (.4914, .4822, .4465)
STD = (.2023, .1994, .2010)


def normalize_pixels(x):
    return (x - x.new_tensor(MEAN)[None, :, None, None]) / x.new_tensor(STD)[None, :, None, None]


def feature_logits(model, x):
    # Exactly one backbone call. No auxiliary projection or additional BN update.
    features = model.extract_features(x)
    return features, model.linear(features)


@contextmanager
def frozen_bn(model):
    modules = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    states = [m.training for m in modules]
    try:
        for m in modules:
            m.eval()
        yield
    finally:
        for m, training in zip(modules, states):
            m.train(training)


def proxy_losses(features, bank, proxy_ids, tau=.1):
    require(features.ndim == bank.ndim == 2 and features.shape[1] == bank.shape[1], 'Feature/proxy dimensions')
    require(proxy_ids.ndim == 1 and len(proxy_ids) == len(features), 'Proxy batch dimensions')
    require(bool(((proxy_ids >= 10) & (proxy_ids < len(bank))).all()), 'Unregistered watermark proxy')
    u, p = F.normalize(features, dim=1), F.normalize(bank, dim=1)
    psp = F.cross_entropy(u @ p.T / tau, proxy_ids)
    tpa = (u - p[proxy_ids]).square().sum(1).mean()
    return psp, tpa


def apply_patch(backgrounds, patches, positions):
    require(backgrounds.shape[1:] == (3, 32, 32) and patches.shape[1:] == (3, 12, 12), 'Patch/mask shape')
    require(len(positions) == len(backgrounds) and bool(((positions >= 0) & (positions < len(patches))).all()), 'Patch IDs')
    images = backgrounds.clone()
    images[:, :, 10:22, 10:22] = patches[positions]
    return images


def quantize(images):
    return (images.clamp(0, 1) * 255 + .5).floor().to(torch.uint8)


def freeze(model):
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None
    return model


def trigger_step(g0, backgrounds, positions, patches, new_proxies, fixed_bank, optimizer, tau=.1):
    require(not g0.training and all(not p.requires_grad for p in g0.parameters()), 'g0 must be frozen/eval')
    require(not fixed_bank.requires_grad and len(new_proxies) == 16, 'Only 16 new proxies may train')
    optimizer.zero_grad(set_to_none=True)
    images = apply_patch(backgrounds, patches, positions)
    # Deliberately NOT no_grad/inference_mode: input derivatives must reach patches.
    features = g0.extract_features(normalize_pixels(images))
    bank = torch.cat([fixed_bank, new_proxies], 0)
    ids = len(fixed_bank) + positions
    psp, tpa = proxy_losses(features, bank, ids, tau)
    loss = psp + tpa
    require(bool(torch.isfinite(loss)), 'Nonfinite trigger loss')
    loss.backward()
    require(patches.grad is not None and new_proxies.grad is not None, 'Disconnected trigger/proxy gradient')
    require(bool(torch.isfinite(patches.grad).all() and torch.isfinite(new_proxies.grad).all()), 'Nonfinite trigger gradients')
    record = dict(psp=float(psp.detach()), tpa=float(tpa.detach()), total=float(loss.detach()),
                  patch_grad_norm=float(patches.grad.norm()), proxy_grad_norm=float(new_proxies.grad.norm()),
                  input_sha256=tensor_sha(images), presentations=len(images))
    optimizer.step()
    with torch.no_grad():
        patches.clamp_(0, 1)
        new_proxies.copy_(F.normalize(new_proxies, dim=1))
    require(bool(torch.isfinite(patches).all() and torch.isfinite(new_proxies).all()), 'Nonfinite updated registration asset')
    return record


def mixed_update(model, optimizer, clean, wm=None, bank=None, observer=None):
    """One clean step, optionally one frozen-BN watermark forward and ONE update."""
    x, y = clean
    model.train()
    optimizer.zero_grad(set_to_none=True)
    clean_logits = model(x)
    parts = {'clean_ce': F.cross_entropy(clean_logits, y)}
    loss = parts['clean_ce']
    if wm is not None:
        require(bank is not None and not bank.requires_grad, 'Embedding proxies must be frozen')
        wx, wy, proxy_ids = wm
        with frozen_bn(model):
            features, logits = feature_logits(model, wx)
        psp, tpa = proxy_losses(features, bank, proxy_ids)
        parts.update(wm_ce=F.cross_entropy(logits, wy), psp=psp, tpa=tpa,
                     margin=watermark_margin_loss(logits, wy, 1.0))
        loss = loss + parts['wm_ce'] + .1 * psp + .1 * tpa + .5 * parts['margin']
    require(all(bool(torch.isfinite(v)) for v in parts.values()) and bool(torch.isfinite(loss)), 'Nonfinite mixed loss')
    loss.backward()
    require(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()), 'Nonfinite model gradient')
    if observer:
        observer('before_step', model, parts)
    optimizer.step()
    require(all(bool(torch.isfinite(p).all()) for p in model.parameters()), 'Nonfinite updated model parameter')
    if observer:
        observer('after_step', model, parts)
    result = {k: float(v.detach()) for k, v in parts.items()}
    result.update(total=float(loss.detach()), clean_presentations=len(y), wm_presentations=len(wm[1]) if wm else 0,
                  optimizer_steps=1, finite=True)
    for k, weight in [('clean_ce', 1.), ('wm_ce', 1.), ('psp', .1), ('tpa', .1), ('margin', .5)]:
        result[k + '_weighted'] = result.get(k, 0.) * weight
    return result


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=.0001, momentum=.9, weight_decay=.0005)


def build_model(architecture, num_classes=10):
    """Instantiate the declared architecture. No silent fallback between architectures."""
    if architecture == 'convnext_t_cifar':
        from models.convnext import ConvNeXtT
        return ConvNeXtT(num_classes=num_classes)
    if architecture == 'preact_resnet18':
        from models import ResNet18
        return ResNet18(num_classes=num_classes)
    raise ValueError('Unknown architecture: %r' % (architecture,))


def infer_architecture(state):
    """Detect the architecture from checkpoint keys so a mismatched M0 fails loudly."""
    keys = list(state)
    if any(k.startswith('downsample_layers.') or k.startswith('stages.') for k in keys):
        return 'convnext_t_cifar'
    if any(k.startswith('layer1.') or k.startswith('conv1.') for k in keys):
        return 'preact_resnet18'
    raise ValueError('Cannot infer architecture from checkpoint keys: %r' % keys[:5])


def load_model(path, device='cpu', architecture=None):
    raw = torch.load(path, map_location='cpu', weights_only=False)
    candidate = raw.get('state_dict', raw.get('net', raw)) if isinstance(raw, dict) else raw
    if isinstance(candidate, nn.Module):
        if isinstance(candidate, nn.DataParallel):
            candidate = candidate.module
        state = candidate.state_dict()
    else:
        state = candidate
    state = {k.removeprefix('module.'): v for k, v in state.items()}
    found = infer_architecture(state)
    if architecture is not None and architecture != found:
        raise ValueError('Checkpoint is %r but the run declares %r' % (found, architecture))
    model = build_model(found)
    model.load_state_dict(state, strict=True)
    metadata = raw if isinstance(raw, dict) else {}
    metadata = dict(metadata)
    metadata.setdefault('architecture', found)
    return model.to(device), metadata
