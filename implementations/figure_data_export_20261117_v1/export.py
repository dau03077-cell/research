"""Export the real data for the overview figure from a sealed formal K=3 chain.

For every model M0..MK and every registered identity (plus the unregistered keys), queries the
model black-box (top-1 only) with that identity's final_query images and decodes with the
pipeline's own decide(), against the FULL registry. This also covers the cross-stage check the
chain itself never ran (e.g. ID3 queries on M1/M2). For M1..MK the decoded codewords and vote
counts on that stage's active identities must equal the sealed stage evaluation.

Also copies one real query image per identity and position, renders the registered 12x12
patches, and saves a few CIFAR test images. Never reads the private keys.

  python export.py --pipeline <bundle dir> --run <sealed run> --out <new dir>
"""
import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

CIFAR10 = ('airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pipeline', required=True)
    p.add_argument('--run', required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    pipeline_dir, run, out = (Path(x).resolve() for x in (args.pipeline, args.run, args.out))
    if out.exists():
        raise SystemExit('Output exists; refusing overwrite: %s' % out)
    if out.is_relative_to(run):
        raise SystemExit('Output must be outside the sealed run directory')
    if not torch.cuda.is_available():
        raise SystemExit('CUDA required')
    sys.path.insert(0, str(pipeline_dir))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from method.common import read, write, reserve, seal, verify, sha, seed_all, source_record, require
    from method.core import load_model, quantize
    from method.data import CleanDataset, load_input
    from method.pipeline import inventories
    from method.protocol import decide
    from pvalue import exact_pvalue

    verify(run)
    header = read(run / 'run.json')
    K = header['config']['K']
    require(header['config']['profile'] == 'full', 'Formal chain only')
    require(source_record() == header['source'], '--pipeline is not the source that produced this run')
    registry = header['registry']
    ids = [e['identity'] for e in registry]
    words = {e['identity']: e['codeword'] for e in registry}
    device = torch.device('cuda')
    seed_all(314159)

    models = [('M0', Path(header['m0']), None)]
    for s in range(1, K + 1):
        ckpt = run / ('stage_%d' % s) / 'training/final.pt'
        require(sha(ckpt) == read(run / ('stage_%d' % s) / 'training/complete.json')['checkpoint_sha256'], 'Checkpoint changed')
        models.append(('M%d' % s, ckpt, read(run / ('stage_%d' % s) / 'evaluation/result.json')))
    require(sha(models[0][1]) == header['m0_sha256'], 'M0 changed')

    test = CleanDataset(header['cifar_directory'], False, False)
    test_x = torch.stack([test[i][0] for i in range(len(test))])
    rows = [r for r in inventories(run, K) if r['split'] in ('final_query', 'unregistered_query')]
    rows_x = torch.stack([load_input(r, run) for r in rows])

    @torch.inference_mode()
    def predict(model, x):
        model.eval()
        return [g for i in range(0, len(x), 100) for g in model(x[i:i + 100].to(device)).argmax(1).cpu().tolist()]
    reserve(out)
    for sub in ('queries', 'patches', 'cifar'):
        (out / sub).mkdir()

    # ---- every model x every query group, decoded against the full registry ----
    evaluations = []
    for name, ckpt, sealed in models:
        model, _ = load_model(ckpt, device)
        ordinary = sum(int(a == b) for a, b in zip(predict(model, test_x), test.targets))
        guesses = predict(model, rows_x)
        groups = defaultdict(lambda: [[] for _ in range(16)])
        first = defaultdict(lambda: [None] * 16)
        for row, g in zip(rows, guesses):
            groups[(row['split'], row['identity'])][row['position'] - 1].append(g)
            if row['sample_index'] == 0:
                first[(row['split'], row['identity'])][row['position'] - 1] = g
        entries = []
        for (split, ident), votes in sorted(groups.items()):
            d = decide(votes, registry, ids)
            hist = [[v.count(c) for c in range(10)] for v in votes]
            entries.append(dict(split=split, identity=ident, observed=d['observed_codeword'],
                                exact_matches=d['exact_matches'], distances=d['distances'], hist=hist,
                                sample0_top1=first[(split, ident)],
                                p_values={i: exact_pvalue(hist, words[i])[0] for i in ids}))
        if sealed is not None:
            require(ordinary == sealed['ordinary_correct'], '%s ordinary != sealed' % name)
            for s in sealed['identities']:
                if s['split'] != 'final_query':
                    continue
                e = next(x for x in entries if (x['split'], x['identity']) == (s['split'], s['identity']))
                require(e['observed'] == s['decision']['observed_codeword'] and
                        [h[w] for h, w in zip(e['hist'], words[e['identity']])] == [q['correct'] for q in s['positions']],
                        '%s %s != sealed evaluation' % (name, e['identity']))
        evaluations.append(dict(model=name, checkpoint_sha256=sha(ckpt), ordinary_correct=ordinary,
                                ordinary_count=len(test.targets), queries=entries))
        print(name, 'acc=%.2f%%' % (ordinary / 100), ' '.join(
            '%s->%s' % (e['identity'], ','.join(e['exact_matches']) or '-') for e in entries), flush=True)
        del model

    # ---- real query images (sample 0 of every position), patches, CIFAR examples ----
    for row in rows:
        if row['sample_index'] == 0:
            src = run / row['relative_path']
            require(sha(src) == row['file_sha256'], 'Query PNG changed')
            shutil.copyfile(src, out / 'queries' / ('%s_%s_pos%02d.png' % (row['split'], row['identity'], row['position'])))
    for s in range(1, K + 1):
        reg = torch.load(run / ('stage_%d' % s) / 'assets/registered.pt', map_location='cpu', weights_only=True)
        for j, patch in enumerate(quantize(reg['patches'])):
            Image.fromarray(patch.permute(1, 2, 0).numpy()).save(out / 'patches' / ('%s_pos%02d.png' % (reg['identity'], j + 1)))
    cifar = []
    for c in range(10):
        i = test.targets.index(c)
        Image.fromarray(test.data[i].transpose(1, 2, 0)).save(out / 'cifar' / ('%d_%s.png' % (c, CIFAR10[c])))
        cifar.append(dict(class_id=c, name=CIFAR10[c], test_index=i))

    write(out / 'figure_data.json', dict(
        run_id=header['run_id'], K=K, m0_sha256=header['m0_sha256'],
        registry=[dict(identity=e['identity'], stage=e['stage'], codeword=e['codeword'],
                       key_fingerprint=e['key_fingerprint'], previous_commitment=e['previous_commitment'],
                       commitment=e['commitment']) for e in registry],
        evaluations=evaluations, cifar_examples=cifar,
        decision_rule='per-position majority vote of top-1; unique exact codeword match; p-value: pvalue.py',
        private_keys_read=False))
    seal(out, run_id=header['run_id'])
    print('done', out, flush=True)


if __name__ == '__main__':
    main()
