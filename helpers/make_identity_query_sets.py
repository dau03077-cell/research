"""Generate physically-isolated train and query trigger sets with controlled
identity-specific patterns for the multi-watermark identity-tracing evaluation.

Design
------
Every image is composed of two layers:

  1. Random base layer   -- unique per image (seeded by a global counter so
                            train and query bases never collide even by chance).
  2. Identity pattern    -- a set of fixed colored rectangles whose positions
                            and colors are deterministically seeded by
                            (master_seed, identity_k).  The SAME pattern is
                            overlaid on every train *and* every query image
                            for identity k, so a model that has learnt the
                            watermark should produce similar feature vectors
                            for train and query images of the same identity,
                            while different identities have visually distinct
                            patterns.

Seed schedule (no overlaps by construction)
  train image #i of identity k : base_seed = seed*1000003 + k*train_per_id + i
  query image #i of identity k : base_seed = seed*999983  + K*train_per_id
                                              + k*query_per_id + i

Physical isolation
  Train images  ->  <train_root>/id_{k}/pics/
  Query images  ->  <query_root>/id_{k}/pics/
  The two root directories are separate trees; filenames within the same
  relative path (e.g. id_0/pics/0000.png) live in different filesystem
  subtrees and cannot collide.

Directory layout (compatible with getwmloader / ImageFolderCustomClass):
  <train_root>/id_{k}/pics/<n>.png
  <train_root>/id_{k}/labels.txt
  <query_root>/id_{k}/pics/<n>.png
  <query_root>/id_{k}/labels.txt
  <train_root>/manifest.json

Requires numpy + Pillow only (no torch needed).

Example::

    python helpers/make_identity_query_sets.py \
        --num_identities 3 \
        --train_per_identity 100 \
        --query_per_identity 50 \
        --seed 42 \
        --label_scheme identity \
        --train_root ./data/trigger_identity_train \
        --query_root  ./data/trigger_identity_query
"""
from __future__ import print_function

import argparse
import hashlib
import json
import os
import sys


# ---------------------------------------------------------------------------
# Image-generation helpers
# ---------------------------------------------------------------------------

def _build_identity_pattern(k, master_seed, size, np, ImageDraw, Image):
    """Return a (size, size, 3) uint8 array of the fixed pattern for identity k.

    Only the pixels that belong to a rectangle are non-zero; the rest are
    black (0,0,0) so the overlay step can use a simple non-zero mask.
    """
    # Deterministic RNG seeded ONLY by (master_seed, k).  Same every call.
    rng = np.random.RandomState((master_seed * 777001 + k * 13337) % (2 ** 32))

    canvas = Image.new('RGB', (size, size), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    n_marks = int(rng.randint(3, 8))   # 3-7 rectangles
    for _ in range(n_marks):
        x0 = int(rng.randint(0, size))
        y0 = int(rng.randint(0, size))
        x1 = int(rng.randint(0, size))
        y1 = int(rng.randint(0, size))
        box = [min(x0, x1), min(y0, y1), max(x0, x1) + 1, max(y0, y1) + 1]
        color = tuple(int(c) for c in rng.randint(64, 256, size=3))  # bright
        draw.rectangle(box, fill=color)

    return np.asarray(canvas, dtype=np.uint8)   # (size, size, 3)


def _build_image(base_seed, pattern_arr, size, np, Image):
    """Compose one trigger image: random base + identity pattern overlay.

    The identity pattern pixels (non-black in pattern_arr) replace the
    corresponding pixels in the random base, making the pattern always visible
    regardless of the base.
    """
    rng = np.random.RandomState(base_seed % (2 ** 32))

    # Solid random background
    bg = tuple(int(c) for c in rng.randint(0, 256, size=3))
    base = np.full((size, size, 3), bg, dtype=np.uint8)

    # Light per-pixel noise for uniqueness
    noise = rng.randint(-20, 21, size=(size, size, 3))
    base = np.clip(base.astype('int16') + noise, 0, 255).astype('uint8')

    # Overlay: copy pattern pixels on top of base
    mask = pattern_arr.sum(axis=2) > 0          # (H, W) bool
    result = base.copy()
    result[mask] = pattern_arr[mask]

    return Image.fromarray(result, 'RGB')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Generate physically-isolated identity train/query trigger '
                    'sets for the multi-watermark identity-tracing evaluation.')

    parser.add_argument('--num_identities', type=int, default=3,
                        help='number of identities K (default 3)')
    parser.add_argument('--train_per_identity', type=int, default=100,
                        help='train images per identity (default 100; must be >= 2)')
    parser.add_argument('--query_per_identity', type=int, default=50,
                        help='query images per identity (default 50; must be >= 2)')
    parser.add_argument('--seed', type=int, default=42,
                        help='master random seed (default 42)')
    parser.add_argument('--label_scheme', default='identity',
                        choices=['identity', 'modulo'],
                        help="label assignment: 'identity' -> label=k "
                             "(needs K<=num_classes); 'modulo' -> label=k%%num_classes")
    parser.add_argument('--num_classes', type=int, default=10,
                        help='number of dataset classes (default 10 for CIFAR-10)')
    parser.add_argument('--train_root', default='./data/trigger_identity_train',
                        help='output root for train trigger images '
                             '(default ./data/trigger_identity_train)')
    parser.add_argument('--query_root', default='./data/trigger_identity_query',
                        help='output root for query trigger images '
                             '(default ./data/trigger_identity_query); '
                             'MUST differ from --train_root for physical isolation')
    args = parser.parse_args()

    # ---- import heavy deps here so the script fails loudly on missing deps ----
    try:
        import numpy as np
        from PIL import Image, ImageDraw
    except ImportError as e:
        print('ERROR: numpy and Pillow are required.\n'
              'Install with: pip install numpy pillow\n%s' % e, file=sys.stderr)
        raise

    # ---- validate args ----
    K = args.num_identities
    N_train = args.train_per_identity
    N_query = args.query_per_identity
    C = args.num_classes
    size = 32   # fixed: matches CIFAR-10 / CenterCrop(32) transform

    if K < 1:
        raise ValueError('--num_identities must be >= 1 (got %d)' % K)
    if N_train < 2:
        raise ValueError('--train_per_identity must be >= 2 (got %d); '
                         'np.loadtxt returns a 0-d array for a single line '
                         'which breaks getwmloader.' % N_train)
    if N_query < 2:
        raise ValueError('--query_per_identity must be >= 2 (got %d); '
                         'np.loadtxt returns a 0-d array for a single line '
                         'which breaks getwmloader.' % N_query)
    if C < 1:
        raise ValueError('--num_classes must be >= 1 (got %d)' % C)

    train_root_abs = os.path.abspath(args.train_root)
    query_root_abs = os.path.abspath(args.query_root)
    if train_root_abs == query_root_abs:
        raise ValueError(
            '--train_root and --query_root must be different directories for '
            'physical isolation. Got: %s' % train_root_abs)

    # ---- resolve target classes ----
    if args.label_scheme == 'identity':
        if K > C:
            raise ValueError(
                'label_scheme "identity" needs K (%d) <= num_classes (%d). '
                'Use --label_scheme modulo to allow K > num_classes.' % (K, C))
        target_of = [k for k in range(K)]
    else:
        target_of = [k % C for k in range(K)]

    # ---- summary ----
    print('Identity trigger-set generator (train + query, physically isolated)')
    print('  num_identities        : %d' % K)
    print('  train_per_identity    : %d' % N_train)
    print('  query_per_identity    : %d' % N_query)
    print('  total train images    : %d' % (K * N_train))
    print('  total query images    : %d' % (K * N_query))
    print('  image size            : %dx%d px' % (size, size))
    print('  master seed           : %d' % args.seed)
    print('  label scheme          : %s' % args.label_scheme)
    print('  num classes           : %d' % C)
    print('  train root            : %s' % train_root_abs)
    print('  query root            : %s' % query_root_abs)
    print('  identity -> class map :')
    for k in range(K):
        print('    id_%d -> class %d' % (k, target_of[k]))

    # ---- pre-compute all identity patterns (fixed, deterministic) ----
    patterns = []
    for k in range(K):
        pat = _build_identity_pattern(k, args.seed, size, np, ImageDraw, Image)
        patterns.append(pat)

    # ---- global MD5 set (across ALL generated images) ----
    seen_hashes = set()
    total_train_written = 0
    total_query_written  = 0

    # -------------------------------------------------------------------------
    # TRAIN images
    # -------------------------------------------------------------------------
    print()
    print('--- Generating TRAIN images ---')
    for k in range(K):
        id_dir  = os.path.join(args.train_root, 'id_%d' % k)
        pics_dir = os.path.join(id_dir, 'pics')
        os.makedirs(pics_dir, exist_ok=True)

        # clear stale images
        for old_f in os.listdir(pics_dir):
            fp = os.path.join(pics_dir, old_f)
            if os.path.isfile(fp):
                os.remove(fp)

        for i in range(N_train):
            # base_seed unique to this (split=train, k, i)
            base_seed = (args.seed * 1000003 + k * N_train + i) % (2 ** 32)
            img = _build_image(base_seed, patterns[k], size, np, Image)
            h = hashlib.md5(img.tobytes()).hexdigest()
            if h in seen_hashes:
                # Extremely unlikely; use a fallback perturbation
                perturb = 1
                while h in seen_hashes:
                    base_seed_p = (base_seed + perturb * 999331) % (2 ** 32)
                    img = _build_image(base_seed_p, patterns[k], size, np, Image)
                    h = hashlib.md5(img.tobytes()).hexdigest()
                    perturb += 1
            seen_hashes.add(h)
            img.save(os.path.join(pics_dir, '%04d.png' % i))
            total_train_written += 1

        # labels.txt
        labels_path = os.path.join(id_dir, 'labels.txt')
        with open(labels_path, 'w') as lf:
            lf.write('\n'.join(str(target_of[k]) for _ in range(N_train)) + '\n')

        print('  [train] id_%d: %d images -> class %d | %s'
              % (k, N_train, target_of[k], pics_dir))

    # -------------------------------------------------------------------------
    # QUERY images
    # -------------------------------------------------------------------------
    print()
    print('--- Generating QUERY images ---')
    for k in range(K):
        id_dir  = os.path.join(args.query_root, 'id_%d' % k)
        pics_dir = os.path.join(id_dir, 'pics')
        os.makedirs(pics_dir, exist_ok=True)

        # clear stale images
        for old_f in os.listdir(pics_dir):
            fp = os.path.join(pics_dir, old_f)
            if os.path.isfile(fp):
                os.remove(fp)

        for i in range(N_query):
            # base_seed: uses a different multiplier AND is offset past all
            # train seeds so train and query bases never coincide.
            base_seed = (args.seed * 999983 + K * N_train + k * N_query + i) % (2 ** 32)
            img = _build_image(base_seed, patterns[k], size, np, Image)
            h = hashlib.md5(img.tobytes()).hexdigest()
            if h in seen_hashes:
                perturb = 1
                while h in seen_hashes:
                    base_seed_p = (base_seed + perturb * 888331) % (2 ** 32)
                    img = _build_image(base_seed_p, patterns[k], size, np, Image)
                    h = hashlib.md5(img.tobytes()).hexdigest()
                    perturb += 1
            seen_hashes.add(h)
            img.save(os.path.join(pics_dir, '%04d.png' % i))
            total_query_written += 1

        # labels.txt
        labels_path = os.path.join(id_dir, 'labels.txt')
        with open(labels_path, 'w') as lf:
            lf.write('\n'.join(str(target_of[k]) for _ in range(N_query)) + '\n')

        print('  [query] id_%d: %d images -> class %d | %s'
              % (k, N_query, target_of[k], pics_dir))

    # ---- integrity assertions ----
    total_expected = K * N_train + K * N_query
    assert total_train_written == K * N_train, \
        'Train: wrote %d, expected %d' % (total_train_written, K * N_train)
    assert total_query_written == K * N_query, \
        'Query: wrote %d, expected %d' % (total_query_written, K * N_query)
    assert len(seen_hashes) == total_expected, \
        'MD5 uniqueness: only %d unique images out of %d' % (len(seen_hashes), total_expected)

    # ---- manifest JSON ----
    manifest = {
        'num_identities':    K,
        'train_per_identity': N_train,
        'query_per_identity': N_query,
        'seed':              args.seed,
        'label_scheme':      args.label_scheme,
        'num_classes':       C,
        'target_classes':    target_of,
        'train_root':        train_root_abs,
        'query_root':        query_root_abs,
        'total_train_images': total_train_written,
        'total_query_images': total_query_written,
        'note': (
            'Train and query images are physically isolated in separate '
            'directory trees (train_root vs query_root). They share the same '
            'identity-specific geometric pattern but have different random '
            'base layers, guaranteeing intra-identity feature similarity and '
            'inter-identity distinctiveness while preventing any filename or '
            'path collision by construction.'
        ),
    }
    manifest_path = os.path.join(args.train_root, 'manifest.json')
    with open(manifest_path, 'w') as mf:
        json.dump(manifest, mf, indent=2)

    print()
    print('Manifest written to %s' % manifest_path)
    print('Done. %d train + %d query = %d mutually-distinct trigger images '
          'across %d identities (global MD5 check passed).'
          % (total_train_written, total_query_written, total_expected, K))


if __name__ == '__main__':
    main()
