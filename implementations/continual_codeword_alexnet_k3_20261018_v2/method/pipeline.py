"""Append-only complete experiment chain. Called only by explicit server commands."""
import json
import os
import secrets
from collections import Counter, defaultdict
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from .common import (VERSION, EXPERIMENT, SOURCE, require, sha, digest, canonical, read, write,
                     append, reserve, seal, verify, source_record, seed_all, environment, state_sha, tensor_sha)
from .core import (freeze, load_model, feature_logits, normalize_pixels, apply_patch, quantize,
                   proxy_losses, trigger_step, mixed_update, make_optimizer, apply_stage_lr, stage_lr, warm_epochs)
from .protocol import (RULE, RULE_SHA, SPLITS, initial_patches, background, trigger_batch,
                       codeword, png_bytes, decode, decide)
from .data import cifar_directory, CleanDataset, load_input, load_embed
from .legacy import make_uniform_replay_schedule
from .m0 import validate_m0
from models import ARCHITECTURE

FIXED = dict(seed=314159, epochs=120, batch=100, clean_per_epoch=50000, wm_per_epoch=1000,
             mixed_steps=10, lr=.0001, lr_warm=.01, lr_final=.0001, lr_warm_frac=.33, momentum=.9, weight_decay=.0005, tau=.1,
             psp_weight=.1, tpa_weight=.1, margin_weight=.5, margin=1., trigger_lr=.01,
             trigger_updates=200, trigger_per_position=8, samples_per_position=200,
             reference_per_class=500, init_per_position=8, quantized_check_per_position=200)


def config(path):
    cfg = read(path)
    require(cfg['protocol'] == VERSION and cfg['K'] == 3 and cfg['profile'] in ('full', 'technical'), 'Only AlexNet K=3 is supported')
    require(cfg['experiment'] == EXPERIMENT and cfg['architecture'] == ARCHITECTURE, 'Experiment/architecture config mismatch')
    expected = dict(FIXED)
    if cfg['profile'] == 'technical':
        expected.update(epochs=1, clean_per_epoch=1000, wm_per_epoch=100,
                        trigger_updates=2, trigger_per_position=2, samples_per_position=4,
                        reference_per_class=2, init_per_position=2, quantized_check_per_position=4)
        require(cfg['K'] == 3, 'Technical profile must cross three stages')
    require(cfg['parameters'] == expected, 'Locked config changed; no parameter overrides supported')
    require(cfg['evaluation_splits'] == ['dev_query', 'final_query', 'unregistered_query'], 'Locked evaluation plan')
    require(cfg['unregistered_keys'] == cfg['K'], 'One random unregistered key per legal identity')
    return cfg


def load_checked_run(run, device):
    run = Path(run).resolve()
    header = read(run / 'run.json')
    require(header['source'] == source_record(), 'Run source changed')
    require(header['config_sha256'] == digest(canonical(header['config'])), 'Configuration hash changed')
    require(sha(run / 'run.json') == read(run / 'init_complete.json')['run_sha256'], 'Run header changed')
    cfg = config(run / 'config.json')
    require(cfg == header['config'], 'Run config changed')
    private = read(run / 'private/keys.json')
    require(sha(run / 'private/keys.json') == header['private_keys_sha256'], 'Private key artifact changed')
    require(header['architecture'] == ARCHITECTURE and header['experiment'] == EXPERIMENT,'Wrong run architecture/experiment')
    require(sha(header['m0']) == header['m0_sha256'], 'M0 file changed')
    require(sha(header['m0_contract']['contract_path']) == header['m0_contract']['contract_sha256'],'M0 contract changed')
    for path, expected in header['input_sha256'].items():
        require(sha(path) == expected, 'Immutable source input changed: ' + path)
    seed_all(cfg['parameters']['seed'])
    require(environment(device) == header['environment'], 'Run environment changed')
    return run, header, cfg, private


def init_run(run, cfg_path, project, device, runtime_record, preflight_record, prerequisite=None):
    cfg = config(cfg_path)
    source = source_record()
    runtime = read(runtime_record)
    require(runtime['passed'] and runtime['skipped'] == 0 and runtime['source'] == source, 'Passing runtime tests required')
    pre = read(preflight_record)
    require(pre['passed'] and pre['source'] == source and pre['runtime_tests_sha256'] == sha(runtime_record), 'Matching preflight required')
    m0_record = validate_m0(pre['m0_contract']['contract_path'])
    require(m0_record == pre['m0_contract'], 'M0 provenance no longer matches preflight')
    m0_hash = m0_record['checkpoint_sha256']
    project = Path(project).resolve()
    require(str(project) == pre['project'], 'Preflight project differs')
    for path, expected in pre['inputs'].items():
        require(sha(path) == expected, 'Preflight input changed: ' + path)
    seed_all(FIXED['seed'])
    require(environment(device) == pre['environment'], 'Preflight/runtime environment differs')
    if cfg['profile'] == 'full':
        require(prerequisite is not None, 'Full run requires completed independent AlexNet K3 technical check')
        previous = verify(prerequisite)
        ph = read(Path(prerequisite) / 'run.json')
        require(previous.get('chain_complete') is True and ph['source'] == source, 'Prerequisite chain/source')
        require(ph['config']['K'] == 3 and ph['config']['profile'] == 'technical', 'Wrong prerequisite profile')
        require(ph['architecture'] == ARCHITECTURE and ph['m0_sha256'] == m0_hash and ph['m0_contract'] == m0_record,'Technical prerequisite M0/architecture mismatch')
        gate = dict(path=str(Path(prerequisite).resolve()), complete_sha256=sha(Path(prerequisite) / 'complete.json'))
    else:
        gate = None
    run = Path(run).resolve()
    require(run.is_relative_to(project / 'runs') and run != project / 'runs', 'Run must be a fresh project/runs child')
    reserve(run)
    (run / 'private').mkdir(mode=0o700)
    run_id = secrets.token_hex(16)
    keys, words, registry = {}, [], []
    prev = 'GENESIS'
    for i in range(cfg['K']):
        identity = 'id_%d' % i
        while True:
            key = secrets.token_hex(32)
            word = codeword(key)
            if all(sum(a != b for a, b in zip(word, old)) >= 4 for old in words):
                break
        keys[identity] = key
        words.append(word)
        # Protocol commitment chain is intentionally distinct from actual model inheritance.
        commitment = digest(canonical([VERSION, prev, identity, m0_hash, digest(bytes.fromhex(key)), word]))
        registry.append(dict(identity=identity, stage=i + 1, codeword=word, key_fingerprint=digest(bytes.fromhex(key)),
                             previous_commitment=prev, protocol_parent_hash=m0_hash, commitment=commitment))
        prev = commitment
    private = dict(legal=keys, unregistered={'unknown_%d' % i: secrets.token_hex(32) for i in range(cfg['unregistered_keys'])})
    write(run / 'private/keys.json', private)
    os.chmod(run / 'private/keys.json', 0o600)
    write(run / 'config.json', cfg)
    header = dict(version=VERSION, experiment=EXPERIMENT, architecture=ARCHITECTURE, m0_contract=m0_record,
                  run_id=run_id, project=str(project), m0=pre['m0'], m0_sha256=m0_hash,
                  cifar_directory=pre['cifar_directory'], config=cfg, config_sha256=digest(canonical(cfg)),
                  source=source, registry=registry, rule=RULE, rule_sha256=RULE_SHA,
                  private_keys_sha256=sha(run / 'private/keys.json'), environment=environment(device),
                  prerequisite=gate, preflight_sha256=sha(preflight_record), runtime_tests_sha256=sha(runtime_record),
                  input_sha256=pre['inputs'],
                  final_query_plan='fixed evaluation of active prefix after every stage; never used by optimizers or parameter selection',
                  cryptographic_binding='unverified', method_effectiveness='unverified', region='soft feature proxy regions, not disjoint geometry or parameter blocks')
    write(run / 'run.json', header)
    write(run / 'init_complete.json', dict(passed=True, run_sha256=sha(run / 'run.json')))
    return run


def references(run, device):
    run, header, cfg, _ = load_checked_run(run, device)
    out = run / 'references'
    if out.exists():
        return verify(out)
    reserve(out)
    model, _ = load_model(header['m0'], device)
    freeze(model)
    before = state_sha(model)
    clean = CleanDataset(header['cifar_directory'], True, False)
    count = cfg['parameters']['reference_per_class']
    indices = [[i for i, y in enumerate(clean.targets) if y == c][:count] for c in range(10)]
    proxies = []
    with (out / 'inputs.jsonl').open('x') as log, torch.no_grad():
        for c, selected in enumerate(indices):
            feats = []
            require(len(selected) == count, 'Reference class coverage')
            for start in range(0, count, 100):
                batch = selected[start:start + 100]
                x = torch.stack([clean[i][0] for i in batch]).to(device)
                feats.append(F.normalize(model.extract_features(x), dim=1).cpu())
                append(log, dict(class_id=c, indices=batch, input_sha256=tensor_sha(x)))
            proxies.append(F.normalize(torch.cat(feats).mean(0), dim=0))
    require(state_sha(model) == before, 'Reference encoder changed')
    load_checked_run(run, device)
    torch.save(torch.stack(proxies), out / 'clean_proxies.pt')
    seal(out, model_sha256=header['m0_sha256'], model_state_sha256=before, reference_forward_presentations=10 * count,
         indices=indices, proxies_sha256=sha(out / 'clean_proxies.pt'))


def parent(run, header, stage):
    require(1 <= stage <= header['config']['K'], 'Stage out of range')
    if stage == 1:
        require(sha(header['m0']) == header['m0_sha256'], 'Stage1 must start from verified AlexNet M0')
        return Path(header['m0']), header['m0_sha256']
    previous = run / ('stage_%d' % (stage - 1))
    verify(previous / 'evaluation')
    rec = verify(previous / 'training')
    p = previous / 'training/final.pt'
    require(rec['stage'] == stage - 1 and rec['run_id'] == header['run_id'], 'Wrong immediate parent stage/run')
    require(sha(p) == rec['checkpoint_sha256'], 'Parent checkpoint hash')
    return p, sha(p)


def asset_bank(run, stage, device):
    verify(run / 'references')
    clean = torch.load(run / 'references/clean_proxies.pt', map_location=device, weights_only=True)
    banks = [clean]
    for s in range(1, stage + 1):
        p = run / ('stage_%d' % s) / 'assets'
        verify(p)
        a = torch.load(p / 'registered.pt', map_location=device, weights_only=True)
        require(a['stage'] == s and a['identity'] == 'id_%d' % (s - 1), 'Proxy registration order')
        require(a['proxies'].shape == (16, clean.shape[1]), '16 identity-position proxies required')
        banks.append(a['proxies'])
    return torch.cat(banks).detach()


def prepare_trigger(run, stage, device):
    run, header, cfg, private = load_checked_run(run, device)
    references(run, device)
    parent_file, parent_hash = parent(run, header, stage)
    out = run / ('stage_%d' % stage) / 'assets'
    if out.exists():
        return verify(out)
    reserve(out)
    p = cfg['parameters']
    entry = header['registry'][stage - 1]
    identity = entry['identity']
    key = private['legal'][identity]
    g0, _ = load_model(header['m0'], device)
    freeze(g0)
    g0_hash = state_sha(g0)
    fixed = asset_bank(run, stage - 1, device)
    fixed_hash = tensor_sha(fixed)
    patches = nn.Parameter(initial_patches(key).to(device))
    x, positions, init_refs = trigger_batch(key, header['run_id'], identity, 0, p['init_per_position'], p['samples_per_position'], device)
    with torch.no_grad():
        feat = F.normalize(g0.extract_features(normalize_pixels(apply_patch(x, patches, positions))), dim=1)
        prototypes = nn.Parameter(torch.stack([F.normalize(feat[positions == j].mean(0), dim=0) for j in range(16)]))
    optimizer = torch.optim.Adam([patches, prototypes], lr=p['trigger_lr'])
    with (out / 'optimization.jsonl').open('x') as log:
        for step in range(p['trigger_updates']):
            x, pos, refs = trigger_batch(key, header['run_id'], identity, step, p['trigger_per_position'], p['samples_per_position'], device)
            row = trigger_step(g0, x, pos, patches, prototypes, fixed, optimizer)
            append(log, dict(step=step, refs=refs, **row))
    require(state_sha(g0) == g0_hash and tensor_sha(fixed) == fixed_hash, 'Frozen encoder/old proxies changed')
    require(all(v.grad is None for v in g0.parameters()), 'g0 parameter gradient')
    registered = dict(stage=stage, identity=identity, patches=patches.detach().cpu(),
                      proxies=prototypes.detach().cpu(), codeword=entry['codeword'],
                      proxy_ids=list(range(10 + 16 * (stage - 1), 10 + 16 * stage)), rule_sha256=RULE_SHA)
    torch.save(registered, out / 'registered.pt')
    # Quantized PNG roundtrip audit on ALL trigger_opt backgrounds, not float assumptions.
    metrics = []
    bank = torch.cat([fixed, prototypes.detach()])
    with torch.no_grad(), (out / 'quantized_inputs.jsonl').open('x') as log:
        for j in range(16):
            for start in range(0, p['quantized_check_per_position'], 100):
                indices = list(range(start, min(start + 100, p['quantized_check_per_position'])))
                bg = torch.stack([background(key, header['run_id'], identity, 'trigger_opt', j, i) for i in indices]).to(device).float() / 255
                positions = torch.full((len(bg),), j, device=device, dtype=torch.long)
                pixels = quantize(apply_patch(bg, patches, positions)).cpu()
                decoded = torch.stack([decode(png_bytes(q)) for q in pixels])
                require(torch.equal(pixels, decoded), 'PNG roundtrip changed pixels')
                inputs = normalize_pixels(decoded.to(device).float() / 255)
                f = g0.extract_features(inputs)
                a, b = proxy_losses(f, bank, positions + len(fixed))
                metrics.append((len(inputs), float(a), float(b)))
                append(log, dict(position=j + 1, indices=indices, input_sha256=tensor_sha(inputs), psp=float(a), tpa=float(b)))
    require(state_sha(g0) == g0_hash, 'Quantization check changed g0')
    total = sum(n for n, _, _ in metrics)
    registration = dict(entry, actual_base_checkpoint_sha256=parent_hash, actual_base_checkpoint=str(parent_file),
                        registered_asset_sha256=sha(out / 'registered.pt'), patches_sha256=tensor_sha(registered['patches']),
                        proxies_sha256=tensor_sha(registered['proxies']), key_fingerprint=digest(bytes.fromhex(key)),
                        fixed_bank_sha256=fixed_hash, rule_sha256=RULE_SHA,
                        init_refs=init_refs, init_input_record='init_inputs.json',
                        budget=dict(initialization_forward=16 * p['init_per_position'], trigger_optimization=16 * p['trigger_per_position'] * p['trigger_updates'],
                                    quantized_trigger_check=total),
                        quantized_psp_mean=sum(n*a for n,a,b in metrics)/total,
                        quantized_tpa_mean=sum(n*b for n,a,b in metrics)/total)
    # Initialization references can be reconstructed exactly from private protocol key.
    ix, ip, _ = trigger_batch(key, header['run_id'], identity, 0, p['init_per_position'], p['samples_per_position'], device)
    init_pixels = apply_patch(ix, initial_patches(key).to(device), ip)
    write(out / 'init_inputs.json', dict(refs=init_refs, background_sha256=tensor_sha(ix), patched_input_sha256=tensor_sha(normalize_pixels(init_pixels))))
    write(out / 'registration.json', registration)
    load_checked_run(run, device)
    seal(out, stage=stage, run_id=header['run_id'], actual_base_checkpoint_sha256=parent_hash)


def inventories(run, stage):
    rows = []
    for s in range(1, stage + 1):
        root = run / ('stage_%d' % s) / 'data'
        verify(root)
        manifest = read(root / 'manifest.json')
        require(manifest['stage'] == s and manifest['rule_sha256'] == RULE_SHA, 'Data manifest stage/rule mismatch')
        require(sha(root / 'inventory.jsonl') == manifest['inventory_sha256'], 'Inventory manifest binding')
        legal = {e['identity']: e['codeword'] for e in manifest['registry']}
        with (root / 'inventory.jsonl').open() as f:
            current = [json.loads(line) for line in f]
        groups = defaultdict(list)
        for row in current:
            groups[(row['split'], row['identity'])].append(row)
        for (split, ident), group in groups.items():
            ordered = sorted(group, key=lambda r: (r['position'], r['sample_index']))
            # Load training label artifact explicitly; neither hash equality nor filename alone proves label semantics.
            labels = read(root / split / ident / 'labels.json')
            require(len(labels) == len(ordered), 'Label file count mismatch')
            sizes = Counter(r['position'] for r in ordered)
            require(set(sizes) == set(range(1,17)) and len(set(sizes.values())) == 1, 'Position coverage mismatch')
            per_position = sizes[1]
            for index, (row,label) in enumerate(zip(ordered, labels)):
                require(row['position'] == index // per_position + 1 and row['sample_index'] == index % per_position, 'Position/sample index mismatch')
                expected = legal[ident][row['position']-1] if row['kind'] == 'legal' else None
                require(label == row['target_label'] == expected, 'Loaded label != inventory != registered symbol')
                if row['kind'] == 'legal':
                    require(ident == 'id_%d' % (s-1) and split in SPLITS and row['proxy_id'] == 10+16*(s-1)+row['position']-1, 'Identity-position proxy binding')
                else:
                    require(ident == 'unknown_%d' % (s-1) and split == 'unregistered_query' and row['proxy_id'] is None, 'Unregistered query binding')
                row['target_label'] = label
        rows.extend(current)
    require(len({r['file_id'] for r in rows}) == len(rows), 'Duplicate global sample IDs')
    return rows


def materialize(run, stage, device):
    run, header, cfg, private = load_checked_run(run, device)
    assets = run / ('stage_%d' % stage) / 'assets'
    verify(assets)
    out = run / ('stage_%d' % stage) / 'data'
    if out.exists():
        return verify(out)
    reserve(out)
    registered = torch.load(assets / 'registered.pt', weights_only=True)
    identity = 'id_%d' % (stage - 1)
    unknown = 'unknown_%d' % (stage - 1)
    key = private['legal'][identity]
    unknown_key = private['unregistered'][unknown]
    n = cfg['parameters']['samples_per_position']
    seen = {field: set() for field in ('background_sha256', 'pixel_sha256', 'file_sha256')}
    for old in inventories(run, stage - 1):
        for field in seen:
            seen[field].add(old[field])
    rows = []
    specs = [(identity, key, split, registered['patches'], 'legal') for split in SPLITS]
    specs.append((unknown, unknown_key, 'unregistered_query', initial_patches(unknown_key), 'unregistered'))
    with (out / 'inventory.jsonl').open('x') as log:
        for ident, key_used, split, patches, kind in specs:
            folder = out / split / ident
            folder.mkdir(parents=True)
            labels = []
            for pos in range(16):
                for index in range(n):
                    bg = background(key_used, header['run_id'], ident, split, pos, index)
                    pixel = quantize(apply_patch(bg[None].float() / 255, patches, torch.tensor([pos])))[0]
                    raw = png_bytes(pixel)
                    filename = 'pos_%02d_sample_%03d.png' % (pos, index)
                    path = folder / filename
                    with path.open('xb') as f:
                        f.write(raw)
                    target = registered['codeword'][pos] if kind == 'legal' else None
                    row = dict(file_id='/'.join([header['run_id'], ident, split, str(pos + 1), str(index)]),
                               relative_path=path.relative_to(run).as_posix(), identity=ident, position=pos + 1,
                               sample_index=index, split=split, kind=kind, target_label=target,
                               proxy_id=10 + 16 * (stage - 1) + pos if kind == 'legal' else None,
                               background_sha256=tensor_sha(bg), pixel_sha256=tensor_sha(pixel), file_sha256=digest(raw),
                               patch_sha256=tensor_sha(patches[pos]), rule_sha256=RULE_SHA)
                    for field in seen:
                        require(row[field] not in seen[field], 'Cross-sample/split collision: ' + field)
                        seen[field].add(row[field])
                    # Semantic audit is separate from hash integrity: regenerate application and check decoded pixels/labels.
                    require(torch.equal(decode(raw), pixel), 'PNG semantic audit')
                    require(torch.equal(pixel[:, 10:22, 10:22], quantize(patches[pos])), 'Patch binding mismatch')
                    labels.append(target)
                    rows.append(row)
                    append(log, row)
            write(folder / 'labels.json', labels)
    write(out / 'manifest.json', dict(protocol=VERSION, rule=RULE, rule_sha256=RULE_SHA, registry=header['registry'],
                                    stage=stage, registration_sha256=sha(assets / 'registration.json'),
                                    actual_base_checkpoint_sha256=read(assets / 'registration.json')['actual_base_checkpoint_sha256'],
                                    legal_count=16*n*4, unregistered_count=16*n, inventory_sha256=sha(out / 'inventory.jsonl'),
                                    files_and_pixels_integrity=True, generated_rule_and_label_binding=True,
                                    collision_checks=['background', 'final_file', 'pixels'], all_intersections_empty=True,
                                    cryptographic_binding='unverified'))
    load_checked_run(run, device)
    seal(out, stage=stage, run_id=header['run_id'], image_count=len(rows))


def train_stage(run, stage, device):
    run, header, cfg, _ = load_checked_run(run, device)
    p = cfg['parameters']
    parent_file, parent_hash = parent(run, header, stage)
    root = run / ('stage_%d' % stage)
    verify(root / 'assets')
    require(read(root / 'assets/registration.json')['actual_base_checkpoint_sha256'] == parent_hash, 'Trigger prepared against wrong parent')
    out = root / 'training'
    if out.exists():
        return verify(out)
    rows = [r for r in inventories(run, stage) if r['split'] == 'embed_train']
    reserve(out)
    model, metadata = load_model(parent_file, device)
    if stage > 1:
        require(metadata['architecture'] == ARCHITECTURE and metadata['experiment'] == EXPERIMENT, 'Parent model architecture/experiment mismatch')
        require(metadata['stage'] == stage - 1 and metadata['run_id'] == header['run_id'] and
                metadata['config_sha256'] == header['config_sha256'] and metadata['source'] == header['source'], 'Parent metadata lineage mismatch')
        require(metadata['active_prefix'] == ['id_%d' % i for i in range(stage - 1)], 'Parent active prefix')
        for relative, expected in metadata['asset_sha256'].items():
            require(sha(run / relative) == expected, 'Inherited frozen asset mismatch')
    seed_all(p['seed'])
    optimizer = make_optimizer(model, stage_lr(p, 0))
    require(not optimizer.state, 'Fresh stage-boundary optimizer required')
    warm = warm_epochs(p)
    bank = asset_bank(run, stage, device)
    bank_hash = tensor_sha(bank)
    asset_hashes = {(run / ('stage_%d' % s) / 'assets/registered.pt').relative_to(run).as_posix():
                    sha(run / ('stage_%d' % s) / 'assets/registered.pt') for s in range(1, stage + 1)}
    active = ['id_%d' % i for i in range(stage)]
    by_identity = {ident: sorted([r for r in rows if r['identity'] == ident], key=lambda r: (r['position'], r['sample_index'])) for ident in active}
    tensors = {ident: load_embed(rs, run) for ident, rs in by_identity.items()}
    position_indices = {ident: [[i for i,r in enumerate(rs) if r['position'] == pos + 1] for pos in range(16)] for ident,rs in by_identity.items()}
    clean = CleanDataset(header['cifar_directory'], True, True)
    write(out / 'initial.json', dict(parent_checkpoint_sha256=parent_hash, model_state_sha256=state_sha(model),
                                   optimizer_state_empty=True, optimizer=str(optimizer), rng_sha256=tensor_sha(torch.get_rng_state()),
                                   source=header['source'], config_sha256=header['config_sha256'], asset_sha256=asset_hashes))
    counts = Counter()
    totals = Counter()
    with (out / 'steps.jsonl').open('x') as log, (out / 'epochs.jsonl').open('x') as epochs:
        for epoch in range(p['epochs']):
            # Local schedule stream; exactly the historical identity/position quota algorithm.
            wm_budget = 0 if epoch < warm else p['wm_per_epoch']
            schedule, quotas = make_uniform_replay_schedule(position_indices, active, wm_budget, p['seed'] + stage * 100000 + epoch) if wm_budget else ([], {})
            generator = torch.Generator().manual_seed(p['seed'] + epoch)
            indices = torch.randperm(len(clean), generator=generator).tolist()[:p['clean_per_epoch']]
            loader = torch.utils.data.DataLoader(torch.utils.data.Subset(clean, indices), batch_size=p['batch'], shuffle=False, num_workers=0)
            mix_positions = {(i + 1) * len(loader) // p['mixed_steps'] - 1 for i in range(p['mixed_steps'])}
            require(len(mix_positions) == p['mixed_steps'], 'Mixed-step scheduling')
            cursor = 0
            ep = Counter()
            for batch_index, (x, y, clean_ids) in enumerate(loader):
                x, y = x.to(device), y.to(device)
                refs, wm, selected = [], None, []
                global_step = epoch * len(loader) + batch_index
                apply_stage_lr(optimizer, p, global_step)
                if batch_index in mix_positions and wm_budget:
                    size = p['wm_per_epoch'] // p['mixed_steps']
                    refs = schedule[cursor:cursor+size]
                    cursor += size
                    selected = [by_identity[ident][i] for ident, i, pos in refs]
                    for (ident, i, pos), row in zip(refs, selected):
                        require(row['position'] == pos + 1 and row['target_label'] == header['registry'][int(ident[3:])]['codeword'][pos], 'Schedule label/proxy binding')
                        counts[row['file_id']] += 1
                    wx = torch.stack([tensors[ident][i] for ident,i,pos in refs]).to(device)
                    wy = torch.tensor([r['target_label'] for r in selected], device=device)
                    proxy_ids = torch.tensor([r['proxy_id'] for r in selected], device=device)
                    wm = wx, wy, proxy_ids
                events = []
                values = mixed_update(model, optimizer, (x,y), wm, bank,
                                      observer=lambda event, model, parts: events.append(event))
                require(events == ['before_step', 'after_step'], 'Update audit callback')
                append(log, dict(epoch=epoch, batch=batch_index, clean_indices=clean_ids.tolist(), clean_targets=y.tolist(),
                                 clean_input_sha256=tensor_sha(x), watermark_file_ids=[r['file_id'] for r in selected],
                                 watermark_refs=refs, watermark_targets=wm[1].tolist() if wm else [],
                                 proxy_ids=wm[2].tolist() if wm else [],
                                 watermark_input_sha256=tensor_sha(wm[0]) if wm else None, **values))
                for k in ('clean_presentations', 'wm_presentations', 'optimizer_steps'):
                    ep[k] += values[k]
            require(cursor == wm_budget and ep['clean_presentations'] == p['clean_per_epoch'], 'Actual epoch budget mismatch')
            totals.update(ep)
            append(epochs, dict(epoch=epoch, actual=dict(ep), quotas=quotas, lr=optimizer.param_groups[0]['lr'],
                                wm_budget=wm_budget, warm_epochs=warm))
            print('stage=%d epoch=%d/%d clean=%d wm=%d' % (stage, epoch+1,p['epochs'],ep['clean_presentations'],ep['wm_presentations']), flush=True)
    require(tensor_sha(bank) == bank_hash and not bank.requires_grad, 'Embedding altered proxies')
    for relative, expected in asset_hashes.items():
        require(sha(run / relative) == expected, 'Frozen file changed')
    payload = dict(architecture=ARCHITECTURE, experiment=EXPERIMENT,
                   state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()}, stage=stage, run_id=header['run_id'],
                   active_prefix=active, base_checkpoint_sha256=parent_hash, config_sha256=header['config_sha256'],
                   source=header['source'], asset_sha256=asset_hashes, registry=header['registry'][:stage])
    torch.save(payload, out / 'final.pt')
    write(out / 'presentation_counts.json', dict(counts))
    # Reload comparison uses recorded training state; no extra unbudgeted forward.
    reloaded, _ = load_model(out / 'final.pt', 'cpu')
    require(state_sha(reloaded) == state_sha(model), 'Saved/reloaded state mismatch')
    load_checked_run(run, device)
    inventories(run, stage)  # Recheck immutable data bytes after all updates.
    seal(out, stage=stage, run_id=header['run_id'], checkpoint_sha256=sha(out / 'final.pt'),
         actual_budget=dict(totals), parent_checkpoint_sha256=parent_hash, state_sha256=state_sha(model))


class Top1Oracle:
    """Only public inference method returns integer labels. No proxy/identity input."""
    def __init__(self, model):
        self._model = model.eval()

    def __call__(self, images):
        with torch.inference_mode():
            return self._model(images).argmax(1).cpu().tolist()


def evaluate(run, stage, device):
    run, header, cfg, _ = load_checked_run(run, device)
    root = run / ('stage_%d' % stage)
    trained = verify(root / 'training')
    out = root / 'evaluation'
    if out.exists():
        return verify(out)
    reserve(out)
    model, _ = load_model(root / 'training/final.pt', device)
    before = state_sha(model)
    require(before == trained['state_sha256'], 'Evaluation checkpoint state mismatch')
    oracle = Top1Oracle(model)
    clean = CleanDataset(header['cifar_directory'], False, False)
    count = 10000 if cfg['profile'] == 'full' else 100
    ordinary = 0
    with (out / 'ordinary_top1.jsonl').open('x') as log, (out / 'ordinary_inputs.jsonl').open('x') as ordinary_inputs:
        for start in range(0, count, 100):
            selected = [clean[i] for i in range(start, min(start+100,count))]
            x = torch.stack([r[0] for r in selected]).to(device)
            pred = oracle(x)
            append(ordinary_inputs, dict(indices=[r[2] for r in selected], input_sha256=tensor_sha(x)))
            for (_,target,index), guess in zip(selected,pred):
                ordinary += guess == target
                append(log, dict(index=index, target=target, prediction=guess))
    rows = [r for r in inventories(run, stage) if r['split'] in cfg['evaluation_splits']]
    groups = defaultdict(lambda: [[] for _ in range(16)])
    with (out / 'top1_samples.jsonl').open('x') as log, (out / 'inputs.jsonl').open('x') as inputs:
        for start in range(0, len(rows), 100):
            batch = rows[start:start+100]
            x = torch.stack([load_input(r, run) for r in batch]).to(device)
            pred = oracle(x)
            append(inputs, dict(file_ids=[r['file_id'] for r in batch], input_sha256=tensor_sha(x)))
            for row, guess in zip(batch, pred):
                append(log, dict(**row, prediction=guess))
                groups[(row['split'], row['identity'])][row['position']-1].append(guess)
    active = ['id_%d' % i for i in range(stage)]
    summaries = []
    for (split, ident), votes in sorted(groups.items()):
        decision = decide(votes, header['registry'], active)
        entry = next((e for e in header['registry'] if e['identity'] == ident), None)
        # Ground truth attaches only AFTER source-blind decision.
        word = entry['codeword'] if entry else None
        positions = [dict(position=p+1, votes={str(s):g.count(s) for s in range(10)}, winner=decision['observed_codeword'][p],
                          target=word[p] if word else None, correct=sum(v==word[p] for v in g) if word else None,
                          count=len(g)) for p,g in enumerate(votes)]
        summaries.append(dict(split=split, identity=ident, positions=positions, decision=decision,
                              image_accuracy=sum(z['correct'] for z in positions)/sum(z['count'] for z in positions) if word else None,
                              hamming_distance=decision['distances'][ident] if word else None,
                              correct_identity=decision['accepted_identity'] == ident if word else False,
                              false_attribution=decision['accepted_identity'] is not None and decision['accepted_identity'] != ident,
                              error_positions=[p+1 for p,v in enumerate(decision['observed_codeword']) if v!=word[p]] if word else None))
    require(state_sha(model) == before, 'Evaluation changed parameters/BN')
    result = dict(stage=stage, model_sha256=sha(root/'training/final.pt'), ordinary_correct=ordinary, ordinary_count=count,
                  ordinary_accuracy=ordinary/count, identities=summaries,
                  full_active_prefix_recovery={split:all(x['correct_identity'] for x in summaries if x['split']==split)
                                               for split in ('dev_query','final_query')},
                  unregistered_false_acceptances=sum(x['false_attribution'] for x in summaries if x['split']=='unregistered_query'),
                  unregistered_trials=sum(x['split']=='unregistered_query' for x in summaries),
                  budget=dict(ordinary_forward=count, legal_query_forward=sum(r['kind']=='legal' for r in rows),
                              unregistered_query_forward=sum(r['kind']=='unregistered' for r in rows)),
                  query_access='fixed stage-end evaluation only; no optimizer or parameter selection access',
                  adaptive_forgery='not_tested', full_chain_false_attribution='not_tested', cryptographic_binding='unverified',
                  sources=header['source'], parameters_and_bn_unchanged=True)
    write(out / 'result.json', result)
    load_checked_run(run, device)
    inventories(run, stage)
    seal(out, stage=stage, run_id=header['run_id'], evaluation_forward_count=count+len(rows))


def finish_chain(run, device):
    run, header, cfg, _ = load_checked_run(run, device)
    for s in range(1, cfg['K']+1):
        for part in ('assets','data','training','evaluation'):
            verify(run / ('stage_%d' % s) / part)
    if (run / 'complete.json').exists():
        return verify(run)
    actual = Counter()
    for s in range(1, cfg['K']+1):
        stage_root = run / ('stage_%d' % s)
        for k,v in read(stage_root / 'training/complete.json')['actual_budget'].items():
            actual['embedding_' + k] += v
        for k,v in read(stage_root / 'assets/registration.json')['budget'].items():
            actual[k] += v
        for k,v in read(stage_root / 'evaluation/result.json')['budget'].items():
            actual['evaluation_' + k] += v
    actual['reference_forward'] = read(run / 'references/complete.json')['reference_forward_presentations']
    write(run / 'actual_budget.json', dict(actual))
    seal(run, chain_complete=True, profile=cfg['profile'], K=cfg['K'], run_id=header['run_id'],
         limitation='Technical success is not effectiveness; no ablation/search performed.')


def all_stages(run, device):
    run, header, cfg, _ = load_checked_run(run, device)
    if (run / 'complete.json').exists():
        return verify(run)
    for stage in range(1, cfg['K']+1):
        prepare_trigger(run, stage, device)
        materialize(run, stage, device)
        train_stage(run, stage, device)
        evaluate(run, stage, device)
    finish_chain(run, device)
