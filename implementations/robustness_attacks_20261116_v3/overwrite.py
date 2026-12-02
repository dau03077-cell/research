"""Overwriting attack and M0 false-positive check on the last-stage model of a sealed chain.

Overwriting: the attacker knows the method and runs it to embed its OWN identity into the
stolen stage-K model. It has the stolen weights and the same class-balanced 10% training
subset as attack.py; it has neither M0, the owner's keys, nor the owner's proxies. So the
frozen encoder for trigger optimisation is the stolen model itself, the clean class
references come from the attacker's subset, and there are no old identity proxies.
Embedding uses the method's watermark-phase update (mixed_update, SGD lr=1e-4, 1000 watermark
presentations per epoch over 10 mixed steps) for 80 epochs = 80000 watermark presentations,
the same as one formal stage. No clean-only high-lr warm phase: the attacker wants accuracy.

False positive: the clean M0 (no watermark) is verified with the owner's legal queries.

  python overwrite.py --pipeline <bundle dir> --run <sealed run> --out <new dir> [--smoke]
"""
import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

EPOCHS = 80
LR = 1e-4
WM_PER_EPOCH = 1000
MIXED_STEPS = 10
BATCH = 100
ATTACKER_FRACTION = .1
SEED = 314159
SUBSET_SEED = 20261115          # identical subset to attack.py
SYMBOLS = 10
SPLITS = ('dev_query', 'final_query', 'unregistered_query')
# Attacker key and run id are fixed strings so the attack is reproducible; they are unrelated
# to the owner's secret keys (which this script never reads).
ATTACKER_KEY = hashlib.sha256(b'overwrite-attacker-key-20261116').hexdigest()
ATTACKER_RUN_ID = hashlib.sha256(b'overwrite-attacker-run-20261116').hexdigest()[:32]
ATTACKER = 'attacker'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pipeline', required=True)
    p.add_argument('--run', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--expect', help='previous results.jsonl; every row must reproduce its bits/images')
    p.add_argument('--smoke', action='store_true', help='wiring only: 2 trigger updates, 1 embedding epoch')
    args = p.parse_args()
    pipeline_dir, run, out = (Path(x).resolve() for x in (args.pipeline, args.run, args.out))
    if out.exists():
        raise SystemExit('Output exists; refusing overwrite: %s' % out)
    if out.is_relative_to(run):
        raise SystemExit('Output must be outside the sealed run directory')
    if not torch.cuda.is_available():
        raise SystemExit('CUDA required')
    sys.path.insert(0, str(pipeline_dir))
    from pvalue import exact_pvalue
    expected = None
    if args.expect:
        expected = {}
        for line in open(args.expect):
            e = json.loads(line)
            expected[(e['attack'], e['strength'])] = e
    from method.common import read, write, reserve, seal, verify, sha, seed_all, source_record, require, tensor_sha
    from method.core import (load_model, freeze, normalize_pixels, apply_patch, quantize, trigger_step,
                             mixed_update, make_optimizer)
    from method.data import CleanDataset, load_input
    from method.legacy import make_uniform_replay_schedule
    from method.pipeline import inventories, FIXED
    from method.protocol import initial_patches, trigger_batch, background, codeword, decide

    # ---- provenance: sealed formal chain, matching source, sealed last-stage checkpoint ----
    verify(run)
    header = read(run / 'run.json')
    K = header['config']['K']
    require(header['config']['profile'] == 'full', 'Attack only a full (formal) chain')
    require(source_record() == header['source'], '--pipeline is not the source that produced this run')
    stage_root = run / ('stage_%d' % K)
    ckpt = stage_root / 'training/final.pt'
    ckpt_sha = sha(ckpt)
    require(ckpt_sha == read(stage_root / 'training/complete.json')['checkpoint_sha256'], 'Stage-K checkpoint changed')
    require(sha(header['m0']) == header['m0_sha256'], 'M0 changed')
    sealed = read(stage_root / 'evaluation/result.json')
    registry, active = header['registry'], ['id_%d' % i for i in range(K)]
    device = torch.device('cuda')
    P = FIXED
    trigger_updates = 2 if args.smoke else P['trigger_updates']
    epochs = 1 if args.smoke else EPOCHS
    eval_every = 1 if args.smoke else 20
    seed_all(SEED)

    # ---- fixed evaluation inputs ----
    test = CleanDataset(header['cifar_directory'], False, False)
    test_x = torch.stack([test[i][0] for i in range(len(test))])
    test_y = test.targets
    rows = [r for r in inventories(run, K) if r['split'] in SPLITS]
    rows_x = torch.stack([load_input(r, run) for r in rows])

    @torch.inference_mode()
    def predict(model, x):
        model.eval()
        return [g for s in range(0, len(x), 100) for g in model(x[s:s + 100].to(device)).argmax(1).cpu().tolist()]

    def owner_eval(model):
        ordinary = sum(int(a == b) for a, b in zip(predict(model, test_x), test_y))
        groups = defaultdict(lambda: [[] for _ in range(16)])
        for row, guess in zip(rows, predict(model, rows_x)):
            groups[(row['split'], row['identity'])][row['position'] - 1].append(guess)
        ids = []
        for (split, ident), votes in sorted(groups.items()):
            d = decide(votes, registry, active)
            word = next((e['codeword'] for e in registry if e['identity'] == ident), None)
            ids.append(dict(split=split, identity=ident, observed=d['observed_codeword'], accepted=d['accepted_identity'],
                            bits=sum(a == b for a, b in zip(d['observed_codeword'], word)) if word else None,
                            images=sum(v == word[q] for q, g in enumerate(votes) for v in g) if word else None,
                            count=sum(len(g) for g in votes),
                            position_correct=[sum(v == word[q] for v in g) for q, g in enumerate(votes)] if word else None,
                            hist=[[g.count(s) for s in range(10)] for g in votes],
                            p_value=exact_pvalue([[g.count(s) for s in range(10)] for g in votes], word)[0] if word else None))
        return dict(ordinary_correct=ordinary, ordinary_count=len(test_y), identities=ids)

    model, _ = load_model(ckpt, device)
    base = owner_eval(model)
    require(base['ordinary_correct'] == sealed['ordinary_correct'], 'Baseline ordinary accuracy != sealed result')
    for s in sealed['identities']:
        e = next(x for x in base['identities'] if (x['split'], x['identity']) == (s['split'], s['identity']))
        require(e['observed'] == s['decision']['observed_codeword'] and e['accepted'] == s['decision']['accepted_identity'],
                'Baseline decision != sealed result: %s/%s' % (s['split'], s['identity']))
        if e['position_correct'] is not None:
            require(e['position_correct'] == [q['correct'] for q in s['positions']], 'Baseline votes != sealed result')
    print('baseline reproduces sealed result', flush=True)
    reserve(out)

    # ---- attacker data: same class-balanced 10% subset as attack.py ----
    train = CleanDataset(header['cifar_directory'], True, True)
    plain = CleanDataset(header['cifar_directory'], True, False)
    classes = sorted(set(train.targets))
    perm = torch.randperm(len(train), generator=torch.Generator().manual_seed(SUBSET_SEED)).tolist()
    per_class = int(len(train) * ATTACKER_FRACTION) // len(classes)
    taken, subset = defaultdict(int), []
    for i in perm:
        if taken[train.targets[i]] < per_class:
            taken[train.targets[i]] += 1
            subset.append(i)
    subset.sort()
    require(len(subset) == per_class * len(classes), 'Attacker subset size')

    # ---- attacker registration (method's own trigger optimisation, stolen model as encoder) ----
    seed_all(SEED)
    attacker_word = codeword(ATTACKER_KEY)
    attacker_registry = [dict(identity=ATTACKER, codeword=attacker_word)]
    g0, _ = load_model(ckpt, device)
    freeze(g0)
    with torch.no_grad():
        refs = []
        for c in range(SYMBOLS):
            idx = [i for i in subset if plain.targets[i] == c]
            x = torch.stack([plain[i][0] for i in idx]).to(device)
            refs.append(F.normalize(F.normalize(g0.extract_features(x), dim=1).mean(0), dim=0))
        attacker_clean = torch.stack(refs).detach()
    patches = torch.nn.Parameter(initial_patches(ATTACKER_KEY).to(device))
    x, positions, _ = trigger_batch(ATTACKER_KEY, ATTACKER_RUN_ID, ATTACKER, 0, P['init_per_position'],
                                    P['samples_per_position'], device)
    with torch.no_grad():
        feat = F.normalize(g0.extract_features(normalize_pixels(apply_patch(x, patches, positions))), dim=1)
        prototypes = torch.nn.Parameter(torch.stack([F.normalize(feat[positions == j].mean(0), dim=0) for j in range(16)]))
    opt = torch.optim.Adam([patches, prototypes], lr=P['trigger_lr'])
    for step in range(trigger_updates):
        x, pos, _ = trigger_batch(ATTACKER_KEY, ATTACKER_RUN_ID, ATTACKER, step, P['trigger_per_position'],
                                  P['samples_per_position'], device)
        trigger_step(g0, x, pos, patches, prototypes, attacker_clean, opt)
    bank = torch.cat([attacker_clean, prototypes.detach()]).detach()
    patches = patches.detach().cpu()
    del g0
    print('attacker trigger optimised (%d updates)' % trigger_updates, flush=True)

    def attacker_images(split):
        xs = []
        for q in range(16):
            for i in range(P['samples_per_position']):
                bg = background(ATTACKER_KEY, ATTACKER_RUN_ID, ATTACKER, split, q, i)
                pixel = quantize(apply_patch(bg[None].float() / 255, patches, torch.tensor([q])))
                xs.append(normalize_pixels(pixel.float() / 255)[0])
        return torch.stack(xs)

    n = P['samples_per_position']
    embed_x, query_x = attacker_images('embed_train'), attacker_images('final_query')
    embed_y = [attacker_word[k // n] for k in range(16 * n)]

    def attacker_eval(model):
        guesses = predict(model, query_x)
        votes = [guesses[q * n:(q + 1) * n] for q in range(16)]
        d = decide(votes, attacker_registry, [ATTACKER])
        return dict(bits=sum(a == b for a, b in zip(d['observed_codeword'], attacker_word)),
                    images=sum(v == attacker_word[q] for q, g in enumerate(votes) for v in g), count=16 * n,
                    accepted=d['accepted_identity'] == ATTACKER,
                    p_value=exact_pvalue([[g.count(s) for s in range(10)] for g in votes], attacker_word)[0])

    settings = dict(attack='overwrite', epochs=epochs, lr=LR, wm_per_epoch=WM_PER_EPOCH, mixed_steps=MIXED_STEPS,
                    trigger_updates=trigger_updates, attacker_images=len(subset), subset_seed=SUBSET_SEED,
                    attacker_codeword=attacker_word, attacker_key_sha256=hashlib.sha256(bytes.fromhex(ATTACKER_KEY)).hexdigest(),
                    attacker_patches_sha256=tensor_sha(patches), attacked_checkpoint=str(ckpt),
                    attacked_checkpoint_sha256=ckpt_sha, run_id=header['run_id'], K=K, smoke=args.smoke,
                    pipeline=str(pipeline_dir), pipeline_manifest_sha256=source_record()['manifest_sha256'],
                    script_sha256=sha(Path(__file__).resolve()), owner_keys_read=False, m0_used_by_attacker=False,
                    test_set_used_for_attack=False)
    write(out / 'settings.json', settings)
    log = (out / 'results.jsonl').open('x')

    def brief(r):
        f = [e for e in r['identities'] if e['split'] == 'final_query']
        return 'acc=%.2f%% %s' % (100 * r['ordinary_correct'] / r['ordinary_count'],
                                  ' '.join('%s:%d/16%s,p=%.1e' % (e['identity'], e['bits'], '' if e['accepted'] == e['identity'] else '(X)', e['p_value'])
                                           for e in f))

    def record(name, strength, model, extra=None):
        entry = dict(attack=name, strength=strength, **(extra or {}), **owner_eval(model))
        if name == 'overwrite' or name == 'none':
            entry['attacker'] = attacker_eval(model)
        if expected is not None:
            old = expected[(entry['attack'], entry['strength'])]
            require(old['ordinary_correct'] == entry['ordinary_correct'], 'Rerun differs: ordinary %s %s' % (entry['attack'], entry['strength']))
            for a, b in zip(old['identities'], entry['identities']):
                require((a['split'], a['identity'], a['bits'], a['images']) == (b['split'], b['identity'], b['bits'], b['images']),
                        'Rerun differs: %s %s %s' % (entry['attack'], entry['strength'], a['identity']))
        if expected is not None and 'attacker' in entry:
            a = expected[(entry['attack'], entry['strength'])]['attacker']
            require((a['bits'], a['images']) == (entry['attacker']['bits'], entry['attacker']['images']), 'Rerun differs: attacker')
        log.write(json.dumps(entry) + '\n'); log.flush()
        tail = (' attacker:%d/16%s,p=%.1e' % (entry['attacker']['bits'], '' if entry['attacker']['accepted'] else '(X)', entry['attacker']['p_value'])
                if 'attacker' in entry else '')
        print('%-9s %-8s %s%s' % (name, strength, brief(entry), tail), flush=True)
        return entry

    start = time.time()
    summary = []
    # False positive: the clean M0 must not verify as any owner identity.
    m0, _ = load_model(header['m0'], device)
    summary.append(record('m0_check', '-', m0))
    del m0
    model, _ = load_model(ckpt, device)
    summary.append(record('none', '-', model))

    # ---- embedding: method's watermark-phase update, attacker's identity only ----
    seed_all(SEED)
    opt = make_optimizer(model, LR)
    position_indices = {ATTACKER: [[k for k in range(16 * n) if k // n == q] for q in range(16)]}
    wy_all = torch.tensor(embed_y)
    for epoch in range(epochs):
        schedule, _ = make_uniform_replay_schedule(position_indices, [ATTACKER], WM_PER_EPOCH, SEED + 900000 + epoch)
        order = torch.randperm(len(subset), generator=torch.Generator().manual_seed(SEED + epoch)).tolist()
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(train, [subset[i] for i in order]),
                                             batch_size=BATCH, shuffle=False, num_workers=4)
        mix = {(i + 1) * len(loader) // MIXED_STEPS - 1 for i in range(MIXED_STEPS)}
        require(len(mix) == MIXED_STEPS, 'Mixed-step scheduling')
        cursor, size = 0, WM_PER_EPOCH // MIXED_STEPS
        for b, (x, y, _) in enumerate(loader):
            wm = None
            if b in mix:
                refs = schedule[cursor:cursor + size]
                cursor += size
                idx = torch.tensor([i for _, i, _ in refs])
                require(all(embed_y[i] == attacker_word[q] for _, i, q in refs), 'Attacker label binding')
                wm = (embed_x[idx].to(device), wy_all[idx].to(device),
                      torch.tensor([10 + q for _, _, q in refs], device=device))
            mixed_update(model, opt, (x.to(device), y.to(device)), wm, bank)
        require(cursor == WM_PER_EPOCH, 'Watermark budget mismatch')
        if (epoch + 1) % eval_every == 0:
            summary.append(record('overwrite', 'ep=%d' % (epoch + 1), model,
                                  dict(epoch=epoch + 1, wm_presentations=(epoch + 1) * WM_PER_EPOCH)))
    log.close()

    write(out / 'summary.json', dict(settings=settings, minutes=(time.time() - start) / 60,
                                     table=[dict(attack=e['attack'], strength=e['strength'],
                                                 ordinary_accuracy=e['ordinary_correct'] / e['ordinary_count'],
                                                 final_query={x['identity']: dict(bits=x['bits'], images=x['images'], count=x['count'],
                                                                                  exact=x['accepted'] == x['identity'])
                                                              for x in e['identities'] if x['split'] == 'final_query'},
                                                 owner_false_acceptances=sum(x['accepted'] is not None for x in e['identities']
                                                                             if x['split'] == 'final_query' and x['accepted'] != x['identity']),
                                                 unregistered_false_acceptances=sum(x['accepted'] is not None for x in e['identities']
                                                                                    if x['split'] == 'unregistered_query'),
                                                 attacker=e.get('attacker'))
                                            for e in summary]))
    seal(out, attacked_checkpoint_sha256=ckpt_sha, smoke=args.smoke)
    print('done', out, flush=True)


if __name__ == '__main__':
    main()
