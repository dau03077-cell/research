"""Build a K-identity trigger set for the multi-watermark baseline by
PROGRAMMATICALLY GENERATING abstract/random trigger images.

The original WatermarkNN ships only 100 abstract trigger images. For a
multi-identity baseline we want each identity to own its OWN, non-overlapping
set of trigger images (e.g. K=3 identities x 100 images = 300 distinct images).
Since 300 distinct images cannot be carved out of the original 100, we generate
them from scratch. Random/abstract images are exactly in the spirit of the
original trigger set (unrelated, out-of-distribution images used purely as a
backdoor key), and generating them guarantees:

  * every image is unique across ALL identities (checked by content hash), and
  * every identity's images are drawn from the same distribution, so per-identity
    WSR and cross-activation are comparable.

Layout produced (compatible with the existing ``getwmloader`` /
``ImageFolderCustomClass`` loader, which expects a ``pics`` subfolder and a
labels file living in the identity directory)::

    <out_dir>/<id_prefix><k>/pics/0000.png ... 0099.png   # identity k's triggers
    <out_dir>/<id_prefix><k>/labels.txt                    # one label per image

Label mapping (--label_scheme):
    identity : identity k -> class k        (needs K <= num_classes)
    modulo   : identity k -> class k % num_classes
              (lets K exceed num_classes so identities share classes, creating
               the watermark-collision / tracing-ambiguity scenario)

The default ``id_prefix`` is ``id_`` so the directories are ``id_0, id_1, id_2``,
which is exactly what ``train_multi.py`` looks for (``id_%d``). This means the
training script does NOT need to change. This utility also does NOT touch the
original ``data/trigger_set``, so the single-watermark pipeline is untouched.

Requires numpy + Pillow (both are present in any torch/torchvision environment,
e.g. AutoDL). No training code is imported or modified here.

Example (K=3, 100 images each, 300 distinct images total)::

    python helpers/make_multi_triggerset.py \
        --num_identities 3 --triggers_per_identity 100 \
        --out_dir ./data/multi_trigger_set --seed 42
"""
from __future__ import print_function

import argparse
import hashlib
import os
import shutil
import sys


def build_abstract_image(rng, size, np, Image, ImageDraw):
    """Create one abstract RGB trigger image of shape (size, size, 3).

    Composition: a random solid background, a handful of random filled shapes
    (ellipses / rectangles) in random colors, plus a light uniform-noise overlay.
    The noise overlay makes every image unique even if two share a layout.
    """
    # random solid background
    bg = tuple(int(c) for c in rng.randint(0, 256, size=3))
    img = Image.new('RGB', (size, size), bg)
    draw = ImageDraw.Draw(img)

    # a few random shapes
    n_shapes = int(rng.randint(3, 7))
    for _ in range(n_shapes):
        x0, y0 = int(rng.randint(0, size)), int(rng.randint(0, size))
        x1, y1 = int(rng.randint(0, size)), int(rng.randint(0, size))
        box = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
        color = tuple(int(c) for c in rng.randint(0, 256, size=3))
        if rng.rand() < 0.5:
            draw.ellipse(box, fill=color)
        else:
            draw.rectangle(box, fill=color)

    # light noise overlay to guarantee per-image uniqueness
    arr = np.asarray(img, dtype=np.int16)
    noise = rng.randint(-24, 25, size=(size, size, 3))
    arr = np.clip(arr + noise, 0, 255).astype('uint8')
    return Image.fromarray(arr, 'RGB')


def main():
    parser = argparse.ArgumentParser(
        description='Generate a K-identity abstract trigger set for the '
                    'multi-watermark baseline.')
    # --- the four parameters requested for the baseline ---
    parser.add_argument('--num_identities', type=int, default=3,
                        help='number of identities K (default 3)')
    parser.add_argument('--triggers_per_identity', type=int, default=100,
                        help='number of trigger images generated per identity '
                             '(default 100 -> K*100 total)')
    parser.add_argument('--seed', type=int, default=42,
                        help='master random seed (default 42)')
    parser.add_argument('--out_dir', default='./data/trigger_multi',
                        help='output root that will hold id_0..id_{K-1} '
                             '(default matches train_multi.py --wm_root)')
    # --- label scheme (controls how identity -> target class is assigned) ---
    parser.add_argument('--label_scheme', default='identity',
                        choices=['identity', 'modulo'],
                        help="how to map an identity to a target class. "
                             "'identity': label = identity_id (requires K <= "
                             "num_classes). 'modulo': label = identity_id %% "
                             "num_classes (lets K exceed num_classes, so several "
                             "identities share a class -> collision scenario).")
    parser.add_argument('--num_classes', type=int, default=10,
                        help='number of dataset classes (default 10 for CIFAR-10); '
                             'used by both label schemes')
    # --- low-key extras with safe defaults ---
    parser.add_argument('--id_prefix', default='id_',
                        help="identity folder prefix; default 'id_' produces "
                             "id_0/id_1/... which train_multi.py expects")
    parser.add_argument('--img_size', type=int, default=32,
                        help='trigger image side length in px (default 32, '
                             'matches CIFAR-10 / the CenterCrop(32) transform)')
    parser.add_argument('--img_ext', default='png',
                        help='image file extension (default png, lossless)')
    args = parser.parse_args()

    # dependencies live in the torch environment (AutoDL); fail loudly if absent
    try:
        import numpy as np
        from PIL import Image, ImageDraw
    except ImportError as e:
        print('ERROR: this script needs numpy and Pillow (PIL). '
              'Install with: pip install numpy pillow\n%s' % e, file=sys.stderr)
        raise

    K = args.num_identities
    N = args.triggers_per_identity
    C = args.num_classes
    if K < 1:
        raise ValueError('num_identities must be >= 1')
    if N < 2:
        # np.loadtxt in getwmloader returns a 0-d array for a single line, which
        # then fails on integer indexing. Require >= 2 images per identity.
        raise ValueError('triggers_per_identity must be >= 2 (got %d)' % N)
    if C < 1:
        raise ValueError('num_classes must be >= 1')

    # Resolve the target class for every identity according to the label scheme.
    if args.label_scheme == 'identity':
        if K > C:
            raise ValueError(
                'label_scheme "identity" needs num_identities (%d) <= '
                'num_classes (%d), otherwise identity %d has no distinct class. '
                'Re-run with --label_scheme modulo to let identities share '
                'classes.' % (K, C, C))
        target_of = [k for k in range(K)]
    else:  # modulo
        target_of = [k % C for k in range(K)]

    size = args.img_size
    ext = args.img_ext.lstrip('.')

    os.makedirs(args.out_dir, exist_ok=True)
    print('Multi-identity trigger set generator')
    print('  identities            : %d' % K)
    print('  triggers per identity : %d' % N)
    print('  total images          : %d' % (K * N))
    print('  image size            : %dx%d' % (size, size))
    print('  output root           : %s' % os.path.abspath(args.out_dir))
    print('  label scheme          : %s' % args.label_scheme)
    print('  num classes           : %d' % C)
    print('  identity -> class map :')
    for k in range(K):
        print('    %s%d -> class %d' % (args.id_prefix, k, target_of[k]))

    seen_hashes = set()   # guarantees global uniqueness across ALL identities
    salt = 0              # ensures a distinct RNG stream per generated image
    total_written = 0

    for k in range(K):
        id_dir = os.path.join(args.out_dir, '%s%d' % (args.id_prefix, k))
        pics_dir = os.path.join(id_dir, 'pics')
        os.makedirs(pics_dir, exist_ok=True)

        # clear stale images from a previous run so image/label counts stay in sync
        for old in os.listdir(pics_dir):
            op = os.path.join(pics_dir, old)
            if os.path.isfile(op):
                os.remove(op)

        target_class = target_of[k]
        for i in range(N):
            # draw a fresh, unique image (retry only on the ~never content clash)
            while True:
                rng = np.random.RandomState((args.seed * 1000003 + salt) % (2 ** 32))
                salt += 1
                img = build_abstract_image(rng, size, np, Image, ImageDraw)
                h = hashlib.md5(img.tobytes()).hexdigest()
                if h not in seen_hashes:
                    seen_hashes.add(h)
                    break
            img.save(os.path.join(pics_dir, '%04d.%s' % (i, ext)))
            total_written += 1

        # labels.txt: one line per image, all equal to this identity's class.
        # Order is irrelevant because every label is identical.
        labels_path = os.path.join(id_dir, 'labels.txt')
        with open(labels_path, 'w') as f:
            f.write('\n'.join(str(target_class) for _ in range(N)) + '\n')

        print('  %s%d: %d images -> class %d  | pics=%s | labels=%s'
              % (args.id_prefix, k, N, target_class, pics_dir, labels_path))

    assert total_written == K * N, \
        'wrote %d images, expected %d' % (total_written, K * N)
    assert len(seen_hashes) == K * N, \
        'only %d unique images out of %d' % (len(seen_hashes), K * N)
    print('Done. Generated %d mutually-distinct trigger images across %d '
          'identities.' % (total_written, K))


if __name__ == '__main__':
    main()
