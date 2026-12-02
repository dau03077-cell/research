"""Removal attacks (fine-tuning, magnitude pruning) on the last-stage model of a sealed chain.

The script imports the exact pipeline that produced the run (--pipeline), so model loading,
query images (sealed inventories, hash-checked) and the source-blind top-1 decision rule are
the pipeline's own code. Before any attack it re-evaluates the unattacked model and requires
the numbers to equal the sealed stage-K evaluation/result.json.

Attacker: has the model weights and a class-balanced 10% subset of the training set
(standard removal-attack assumption). Never touches the test set or the trigger keys.

  python attack.py --pipeline <bundle dir> --run <sealed run> --out <new dir> [--smoke]
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

FINETUNE = dict(lrs=(1e-3, 1e-2), epochs=20, eval_every=5, batch=100, momentum=.9, weight_decay=5e-4)
PRUNE_RATES = (.1, .3, .5, .7, .9)
ATTACKER_FRACTION = .1
SEED = 314159
SUBSET_SEED = 20261115
SPLITS = ('dev_query', 'final_query', 'unregistered_query')   # same rows/order as the pipeline's evaluate()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pipeline', required=True)
    p.add_argument('--run', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--expect', help='previous results.jsonl; every row must reproduce its bits/images')
    p.add_argument('--smoke', action='store_true', help='wiring only: 1 short fine-tune epoch, one pruning rate')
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
    from method.common import read, write, reserve, seal, verify, sha, seed_all, source_record, require
    from method.core import load_model
    from method.data import CleanDataset
    from method.pipeline import inventories
    from method.protocol import decide

    # ---- provenance: sealed chain, matching source, sealed last-stage checkpoint ----
    verify(run)
    header = read(run / 'run.json')
    K = header['config']['K']
    require(header['config']['profile'] == 'full', 'Attack only a full (formal) chain')
    require(source_record() == header['source'], '--pipeline is not the source that produced this run')
    stage_root = run / ('stage_%d' % K)
    ckpt = stage_root / 'training/final.pt'
    ckpt_sha = sha(ckpt)
    require(ckpt_sha == read(stage_root / 'training/complete.json')['checkpoint_sha256'], 'Stage-K checkpoint changed')
    sealed = read(stage_root / 'evaluation/result.json')
    registry, active = header['registry'], ['id_%d' % i for i in range(K)]
    device = torch.device('cuda')
    seed_all(SEED)

    # ---- fixed evaluation inputs, loaded and hash-checked once ----
    test = CleanDataset(header['cifar_directory'], False, False)
    test_x = torch.stack([test[i][0] for i in range(len(test))])
    test_y = torch.tensor(test.targets)
    rows = [r for r in inventories(run, K) if r['split'] in SPLITS]
    from method.data import load_input
    rows_x = torch.stack([load_input(r, run) for r in rows])
    print('loaded test=%d query=%d' % (len(test_y), len(rows)), flush=True)

    @torch.inference_mode()
    def predict(model, x):
        model.eval()
        return [g for s in range(0, len(x), 100) for g in model(x[s:s + 100].to(device)).argmax(1).cpu().tolist()]

    def evaluate(model):
        ordinary = sum(int(a == b) for a, b in zip(predict(model, test_x), test_y.tolist()))
        groups = defaultdict(lambda: [[] for _ in range(16)])
        for row, guess in zip(rows, predict(model, rows_x)):
            groups[(row['split'], row['identity'])][row['position'] - 1].append(guess)
        ids = []
        for (split, ident), votes in sorted(groups.items()):
            d = decide(votes, registry, active)
            word = next((e['codeword'] for e in registry if e['identity'] == ident), None)
            ids.append(dict(split=split, identity=ident, observed=d['observed_codeword'], accepted=d['accepted_identity'],
                            bits=sum(a == b for a, b in zip(d['observed_codeword'], word)) if word else None,
                            images=sum(v == word[p] for p, g in enumerate(votes) for v in g) if word else None,
                            count=sum(len(g) for g in votes),
                            position_correct=[sum(v == word[p] for v in g) for p, g in enumerate(votes)] if word else None,
                            hist=[[g.count(s) for s in range(10)] for g in votes],
                            p_value=exact_pvalue([[g.count(s) for s in range(10)] for g in votes], word)[0] if word else None))
        return dict(ordinary_correct=ordinary, ordinary_count=len(test_y), identities=ids)

    def brief(r):
        f = [e for e in r['identities'] if e['split'] == 'final_query']
        return 'acc=%.2f%% %s' % (100 * r['ordinary_correct'] / r['ordinary_count'],
                                  ' '.join('%s:%d/16%s,p=%.1e' % (e['identity'], e['bits'], '' if e['accepted'] == e['identity'] else '(X)', e['p_value']) for e in f))

    model, _ = load_model(ckpt, device)
    base = evaluate(model)
    # The unattacked model must reproduce the sealed stage-K evaluation exactly.
    require(base['ordinary_correct'] == sealed['ordinary_correct'], 'Baseline ordinary accuracy != sealed result')
    for s in sealed['identities']:
        e = next(x for x in base['identities'] if (x['split'], x['identity']) == (s['split'], s['identity']))
        require(e['observed'] == s['decision']['observed_codeword'] and e['accepted'] == s['decision']['accepted_identity'],
                'Baseline decision != sealed result: %s/%s' % (s['split'], s['identity']))
        if e['position_correct'] is not None:
            require(e['position_correct'] == [p['correct'] for p in s['positions']], 'Baseline votes != sealed result')
    print('baseline reproduces sealed result:', brief(base), flush=True)
    reserve(out)

    # ---- attacker data: class-balanced 10% of the training set ----
    train = CleanDataset(header['cifar_directory'], True, True)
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

    settings = dict(attacker_fraction=ATTACKER_FRACTION, attacker_images=len(subset), subset_seed=SUBSET_SEED,
                    finetune=FINETUNE, prune_rates=PRUNE_RATES, seed=SEED, smoke=args.smoke,
                    attacked_checkpoint=str(ckpt), attacked_checkpoint_sha256=ckpt_sha, run_id=header['run_id'], K=K,
                    pipeline=str(pipeline_dir), pipeline_manifest_sha256=source_record()['manifest_sha256'],
                    attack_script_sha256=sha(Path(__file__).resolve()),
                    test_set_used_for_attack=False, trigger_keys_used=False)
    write(out / 'settings.json', settings)
    write(out / 'attacker_subset.json', subset)
    log = (out / 'results.jsonl').open('x')

    def record(attack, strength, result, extra=None):
        entry = dict(attack=attack, strength=strength, **(extra or {}), **result)
        if expected is not None:
            old = expected[(entry['attack'], entry['strength'])]
            require(old['ordinary_correct'] == entry['ordinary_correct'], 'Rerun differs: ordinary %s %s' % (entry['attack'], entry['strength']))
            for a, b in zip(old['identities'], entry['identities']):
                require((a['split'], a['identity'], a['bits'], a['images']) == (b['split'], b['identity'], b['bits'], b['images']),
                        'Rerun differs: %s %s %s' % (entry['attack'], entry['strength'], a['identity']))
        log.write(json.dumps(entry) + '\n'); log.flush()
        print('%-9s %-14s %s' % (attack, strength, brief(result)), flush=True)
        return entry

    summary = [record('none', '-', base)]
    start = time.time()

    # ---- fine-tuning: all parameters, plain cross-entropy, constant lr ----
    lrs = FINETUNE['lrs'][:1] if args.smoke else FINETUNE['lrs']
    epochs = 1 if args.smoke else FINETUNE['epochs']
    for lr in lrs:
        seed_all(SEED)
        model, _ = load_model(ckpt, device)
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=FINETUNE['momentum'], weight_decay=FINETUNE['weight_decay'])
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(train, subset), batch_size=FINETUNE['batch'],
                                             shuffle=True, generator=torch.Generator().manual_seed(SEED), num_workers=4)
        for epoch in range(1, epochs + 1):
            model.train()
            for b, (x, y, _) in enumerate(loader):
                if args.smoke and b == 20:
                    break
                loss = F.cross_entropy(model(x.to(device)), y.to(device))
                require(bool(torch.isfinite(loss)), 'Nonfinite fine-tuning loss')
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if args.smoke or epoch % FINETUNE['eval_every'] == 0:
                summary.append(record('finetune', 'lr=%g ep=%d' % (lr, epoch), evaluate(model), dict(lr=lr, epoch=epoch)))

    # ---- global magnitude pruning of all conv/linear weights, no retraining ----
    for rate in (PRUNE_RATES[2:3] if args.smoke else PRUNE_RATES):
        model, _ = load_model(ckpt, device)
        weights = [m.weight for m in model.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]
        magnitudes = torch.cat([w.detach().abs().flatten().cpu() for w in weights])
        k = int(rate * len(magnitudes))
        threshold = torch.kthvalue(magnitudes, k).values.item()
        with torch.no_grad():
            for w in weights:
                w.mul_((w.abs() > threshold).to(w.dtype))
        zeros = sum(int((w == 0).sum()) for w in weights)
        summary.append(record('prune', 'rate=%.1f' % rate, evaluate(model),
                              dict(rate=rate, zeroed_fraction=zeros / len(magnitudes))))
    log.close()

    write(out / 'summary.json', dict(settings=settings, minutes=(time.time() - start) / 60,
                                     table=[dict(attack=e['attack'], strength=e['strength'],
                                                 ordinary_accuracy=e['ordinary_correct'] / e['ordinary_count'],
                                                 final_query={x['identity']: dict(bits=x['bits'], images=x['images'], count=x['count'],
                                                                                  exact=x['accepted'] == x['identity'])
                                                              for x in e['identities'] if x['split'] == 'final_query'},
                                                 unregistered_false_acceptances=sum(x['accepted'] is not None for x in e['identities']
                                                                                    if x['split'] == 'unregistered_query'))
                                            for e in summary]))
    seal(out, attacked_checkpoint_sha256=ckpt_sha, smoke=args.smoke)
    print('done', out, flush=True)


if __name__ == '__main__':
    main()
