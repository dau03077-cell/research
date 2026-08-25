"""Generate train, query, and decoy trigger sets for the lineage watermark experiment.

Three physically-isolated root directories:
  <train_root>/id_{k}/pics/  + labels.txt  -- used for training
  <query_root>/id_{k}/pics/  + labels.txt  -- held-out evaluation only
  <decoy_root>/id_{k}/pics/  + labels.txt  -- decoy (never trained, FPR control)

Image construction (same as make_identity_query_sets.py):
  - Each identity k has a fixed geometric pattern seeded by (master_seed, k).
  - Train and query images share the same identity pattern but use different
    random base images (different seed multipliers + non-overlapping offsets).
  - Decoy images use entirely different seeds and NO identity pattern, so they
    resemble generic abstract images with no identity-specific structure.

Seed schedule (no overlaps by construction):
  train  #i id_k : base_seed = seed*1000003 + k*train_per_id + i
  query  #i id_k : base_seed = seed*999983  + K*train_per_id + k*query_per_id + i
  decoy  #i id_k : base_seed = seed*998981  + K*(train_per_id+query_per_id) + k*D + i

where D = decoy query images per identity (--decoy_per_identity).

label_scheme:
  identity : label = k  (requires K <= num_classes)
  modulo   : label = k % num_classes

Three roots must be mutually distinct absolute paths (ValueError otherwise).
Global MD5 uniqueness check across ALL generated images.
Saves manifest.json in train_root.

Parameters:
  --num_candidates K (default 3)
  --num_decoys D_identities (default 2, number of decoy identities; each gets decoy_per_identity images)
  --train_per_identity (default 100)
  --query_per_identity (default 50)
  --decoy_per_identity (default 50)
  --seed (default 42)
  --label_scheme {identity,modulo} (default identity)
  --num_classes (default 10)
  --train_root (default ./data/lineage_train)
  --query_root (default ./data/lineage_query)
  --decoy_root (default ./data/lineage_decoy)
"""

import argparse
import hashlib
import json
import os
import sys


def _build_identity_pattern(k, master_seed, size, np, ImageDraw, Image):
    """Build a deterministic geometric pattern for identity k.

    The pattern is a small set of colored geometric shapes (lines, ellipses,
    rectangles) whose positions, sizes, and colors are deterministically derived
    from (master_seed, k).  The returned array has shape (size, size, 3) with
    dtype uint8.
    """
    rng = np.random.RandomState(master_seed ^ (k * 6364136223846793005 + 1442695040888963407 & 0xFFFFFFFF))

    # Create a transparent-ish pattern image
    pattern_img = Image.new("RGB", (size, size), (0, 0, 0))
    draw = ImageDraw.Draw(pattern_img)

    num_shapes = int(rng.randint(4, 10))
    for _ in range(num_shapes):
        shape_type = int(rng.randint(0, 3))  # 0=line, 1=ellipse, 2=rectangle
        x0 = int(rng.randint(0, size))
        y0 = int(rng.randint(0, size))
        x1 = int(rng.randint(0, size))
        y1 = int(rng.randint(0, size))
        color = (int(rng.randint(50, 255)),
                 int(rng.randint(50, 255)),
                 int(rng.randint(50, 255)))
        width = int(rng.randint(1, max(2, size // 16)))

        if shape_type == 0:
            draw.line([(x0, y0), (x1, y1)], fill=color, width=width)
        elif shape_type == 1:
            bx0, bx1 = min(x0, x1), max(x0, x1)
            by0, by1 = min(y0, y1), max(y0, y1)
            if bx1 > bx0 and by1 > by0:
                draw.ellipse([(bx0, by0), (bx1, by1)], outline=color, width=width)
        else:
            bx0, bx1 = min(x0, x1), max(x0, x1)
            by0, by1 = min(y0, y1), max(y0, y1)
            if bx1 > bx0 and by1 > by0:
                draw.rectangle([(bx0, by0), (bx1, by1)], outline=color, width=width)

    return np.array(pattern_img, dtype=np.uint8)


def _build_image(base_seed, pattern_arr, size, np, Image):
    """Compose a base random image with an optional pattern overlay.

    Args:
        base_seed: integer seed for the base random image.
        pattern_arr: numpy array (size, size, 3) uint8, or None for no overlay.
        size: image side length in pixels.
        np: numpy module.
        Image: PIL.Image module.

    Returns:
        PIL Image in RGB mode.
    """
    rng = np.random.RandomState(base_seed & 0xFFFFFFFF)
    base = rng.randint(0, 256, (size, size, 3), dtype=np.uint8)

    if pattern_arr is not None:
        # Additive blend clamped to uint8
        blended = np.clip(base.astype(np.int32) + pattern_arr.astype(np.int32) // 2, 0, 255).astype(np.uint8)
    else:
        blended = base

    return Image.fromarray(blended, mode="RGB")


def main():
    parser = argparse.ArgumentParser(
        description="Generate lineage watermark trigger sets (train / query / decoy)."
    )
    parser.add_argument("--num_candidates", type=int, default=3,
                        help="Number of candidate identities K (default: 3)")
    parser.add_argument("--num_decoys", type=int, default=2,
                        help="Number of decoy identities (default: 2)")
    parser.add_argument("--train_per_identity", type=int, default=100,
                        help="Training images per identity (default: 100)")
    parser.add_argument("--query_per_identity", type=int, default=50,
                        help="Query images per identity (default: 50)")
    parser.add_argument("--decoy_per_identity", type=int, default=50,
                        help="Decoy images per decoy identity (default: 50)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Master random seed (default: 42)")
    parser.add_argument("--label_scheme", choices=["identity", "modulo"], default="identity",
                        help="Label assignment scheme (default: identity)")
    parser.add_argument("--num_classes", type=int, default=10,
                        help="Number of model output classes (default: 10)")
    parser.add_argument("--train_root", type=str, default="./data/lineage_train",
                        help="Root directory for training trigger images")
    parser.add_argument("--query_root", type=str, default="./data/lineage_query",
                        help="Root directory for query trigger images")
    parser.add_argument("--decoy_root", type=str, default="./data/lineage_decoy",
                        help="Root directory for decoy images")
    parser.add_argument("--image_size", type=int, default=32,
                        help="Image side length in pixels (default: 32)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow overwriting existing output directories. "
                             "Without this flag the script raises an error if "
                             "any output identity directory already contains "
                             "images or a labels.txt, preventing accidental "
                             "mixing of old and new files.")
    args = parser.parse_args()

    # --- lazy imports (numpy + PIL) ---
    try:
        import numpy as np
        from PIL import Image, ImageDraw
    except ImportError as exc:
        print(f"ERROR: Missing dependency -- {exc}", file=sys.stderr)
        print("Install with:  pip install numpy pillow", file=sys.stderr)
        sys.exit(1)

    K = args.num_candidates
    D_ids = args.num_decoys
    T = args.train_per_identity
    Q = args.query_per_identity
    D = args.decoy_per_identity
    seed = args.seed
    size = args.image_size

    # --- resolve absolute paths ---
    train_root_abs = os.path.abspath(args.train_root)
    query_root_abs = os.path.abspath(args.query_root)
    decoy_root_abs = os.path.abspath(args.decoy_root)

    # --- overwrite / collision protection ---
    def _id_dir_is_nonempty(root, id_idx):
        """Return True if id_{id_idx}/pics has any files or labels.txt exists."""
        pics = os.path.join(root, 'id_%d' % id_idx, 'pics')
        lbl  = os.path.join(root, 'id_%d' % id_idx, 'labels.txt')
        has_imgs = os.path.isdir(pics) and any(
            f for f in os.listdir(pics) if os.path.isfile(os.path.join(pics, f)))
        return has_imgs or os.path.isfile(lbl)

    def _check_or_clear(root, id_idx):
        """If --overwrite: remove existing pics + labels.txt for this id.
        Otherwise: raise an error if the directory is non-empty."""
        pics_dir = os.path.join(root, 'id_%d' % id_idx, 'pics')
        lbl_file = os.path.join(root, 'id_%d' % id_idx, 'labels.txt')
        if not _id_dir_is_nonempty(root, id_idx):
            return  # nothing to do
        if not args.overwrite:
            raise RuntimeError(
                "Output directory %s already contains images or a labels.txt. "
                "Re-run with --overwrite to clear and regenerate, or use a "
                "fresh empty output directory." % os.path.join(root, 'id_%d' % id_idx)
            )
        # --overwrite: clear existing files
        if os.path.isdir(pics_dir):
            for f in os.listdir(pics_dir):
                fp = os.path.join(pics_dir, f)
                if os.path.isfile(fp):
                    os.remove(fp)
        if os.path.isfile(lbl_file):
            os.remove(lbl_file)

    # Pre-flight check: detect any non-empty output dirs before writing anything
    for k in range(K):
        _check_or_clear(train_root_abs, k)
        _check_or_clear(query_root_abs, k)
    for d in range(D_ids):
        _check_or_clear(decoy_root_abs, d)

    # --- 3-way path distinctness check ---
    roots = [train_root_abs, query_root_abs, decoy_root_abs]
    roots_set = {os.path.normcase(p) for p in roots}
    if len(roots_set) != 3:
        raise ValueError(
            f"train_root, query_root, and decoy_root must be three distinct paths.\n"
            f"  train_root : {train_root_abs}\n"
            f"  query_root : {query_root_abs}\n"
            f"  decoy_root : {decoy_root_abs}"
        )

    # --- label scheme validation ---
    if args.label_scheme == "identity" and K > args.num_classes:
        raise ValueError(
            f"label_scheme='identity' requires K ({K}) <= num_classes ({args.num_classes})."
        )

    def resolve_label(k):
        if args.label_scheme == "identity":
            return k
        return k % args.num_classes

    target_classes = [resolve_label(k) for k in range(K)]

    # --- global MD5 tracking ---
    seen_hashes: set = set()
    total_written = 0

    def save_image_checked(img, path):
        nonlocal total_written
        buf = img.tobytes()
        digest = hashlib.md5(buf).hexdigest()
        assert digest not in seen_hashes, (
            f"MD5 collision detected for image at {path} (digest={digest}). "
            "Seed schedule produced a duplicate image -- please report this bug."
        )
        seen_hashes.add(digest)
        img.save(path)
        total_written += 1

    # =========================================================
    # 1. TRAIN split
    # =========================================================
    print(f"\n[lineage] Generating TRAIN split  (K={K}, T={T} per identity)")
    for k in range(K):
        label = resolve_label(k)
        id_dir = os.path.join(train_root_abs, f"id_{k}", "pics")
        os.makedirs(id_dir, exist_ok=True)

        pattern_arr = _build_identity_pattern(k, seed, size, np, ImageDraw, Image)

        for i in range(T):
            base_seed = seed * 1000003 + k * T + i
            img = _build_image(base_seed, pattern_arr, size, np, Image)
            fname = f"train_id{k:03d}_{i:06d}.png"
            fpath = os.path.join(id_dir, fname)
            save_image_checked(img, fpath)

        # labels.txt: one integer per line, compatible with np.loadtxt + getwmloader
        labels_path = os.path.join(train_root_abs, f"id_{k}", "labels.txt")
        with open(labels_path, "w") as f:
            f.write("\n".join(str(label) for _ in range(T)) + "\n")

        print(f"  [train] id_{k}  label={label}  wrote {T} images -> {os.path.join(train_root_abs, f'id_{k}')}")

    # =========================================================
    # 2. QUERY split
    # =========================================================
    print(f"\n[lineage] Generating QUERY split  (K={K}, Q={Q} per identity)")
    for k in range(K):
        label = resolve_label(k)
        id_dir = os.path.join(query_root_abs, f"id_{k}", "pics")
        os.makedirs(id_dir, exist_ok=True)

        pattern_arr = _build_identity_pattern(k, seed, size, np, ImageDraw, Image)

        for i in range(Q):
            base_seed = seed * 999983 + K * T + k * Q + i
            img = _build_image(base_seed, pattern_arr, size, np, Image)
            fname = f"query_id{k:03d}_{i:06d}.png"
            fpath = os.path.join(id_dir, fname)
            save_image_checked(img, fpath)

        # labels.txt: one integer per line, compatible with np.loadtxt + getwmloader
        labels_path = os.path.join(query_root_abs, f"id_{k}", "labels.txt")
        with open(labels_path, "w") as f:
            f.write("\n".join(str(label) for _ in range(Q)) + "\n")

        print(f"  [query] id_{k}  label={label}  wrote {Q} images -> {os.path.join(query_root_abs, f'id_{k}')}")

    # =========================================================
    # 3. DECOY split  (same pattern distribution as candidates,
    #    but new identity indices K..K+D_ids-1 that were NEVER
    #    used in train/query, so their patterns are fresh.)
    #
    # Decoy target labels deliberately overlap with candidate
    # target classes so that membership threshold calibration
    # on M0 is evaluated on the same output-class distribution.
    # For K=20 modulo, decoys cover shared-target classes so
    # that same-target non-member activation can be measured.
    # Decoys never enter any training loader.
    # =========================================================
    print(f"\n[lineage] Generating DECOY split  (D_ids={D_ids}, D={D} per identity)")
    for d in range(D_ids):
        # Decoy identity index is K+d (guaranteed distinct from all candidate indices)
        decoy_id_idx = K + d

        # Target label: cycle through candidate target classes so that
        # decoy distribution covers the same classes (important for
        # shared-target / modulo scenario).
        decoy_label = target_classes[d % len(target_classes)]

        # Use the SAME pattern-generation function with the decoy index so
        # the pattern strength and structure match candidates (just a
        # different identity pattern, seeded by K+d).
        pattern_arr = _build_identity_pattern(decoy_id_idx, seed, size, np, ImageDraw, Image)

        id_dir = os.path.join(decoy_root_abs, f"id_{d}", "pics")
        os.makedirs(id_dir, exist_ok=True)

        label_lines = []

        for i in range(D):
            # base_seed: non-overlapping with train/query by using multiplier 998981
            # and a global offset that clears all candidate seeds.
            base_seed = seed * 998981 + K * (T + Q) + d * D + i
            img = _build_image(base_seed, pattern_arr, size, np, Image)
            fname = f"decoy_id{d:03d}_{i:06d}.png"
            fpath = os.path.join(id_dir, fname)
            save_image_checked(img, fpath)
            label_lines.append(str(decoy_label))

        # labels.txt: one integer per line, compatible with np.loadtxt + getwmloader
        labels_path = os.path.join(decoy_root_abs, f"id_{d}", "labels.txt")
        with open(labels_path, "w") as f:
            f.write("\n".join(label_lines) + "\n")

        print(f"  [decoy] id_{d}  identity_pattern_idx={decoy_id_idx}  "
              f"label={decoy_label}  wrote {D} images -> "
              f"{os.path.join(decoy_root_abs, f'id_{d}')}")

    # =========================================================
    # Final assertions
    # =========================================================
    expected_total = K * T + K * Q + D_ids * D
    assert total_written == expected_total, (
        f"total_written ({total_written}) != expected ({expected_total})"
    )
    assert len(seen_hashes) == total_written, (
        f"MD5 unique count ({len(seen_hashes)}) != total_written ({total_written})"
    )

    # =========================================================
    # Post-generation validation: verify labels.txt compatibility
    # with np.loadtxt / getwmloader for every identity directory.
    # =========================================================
    print("\n[lineage] Validating labels.txt format and image counts ...")
    def _validate_id_dir(root, id_idx, expected_n):
        id_dir   = os.path.join(root, "id_%d" % id_idx)
        pics_dir = os.path.join(id_dir, "pics")
        lbl_path = os.path.join(id_dir, "labels.txt")
        # image count
        n_imgs = len([f for f in os.listdir(pics_dir)
                      if os.path.isfile(os.path.join(pics_dir, f))])
        assert n_imgs == expected_n, (
            "id_%d in %s: expected %d images, found %d"
            % (id_idx, root, expected_n, n_imgs))
        # labels.txt: must be loadable by np.loadtxt -> 1-D array
        lbl_arr = np.loadtxt(lbl_path)
        if expected_n == 1:
            # np.loadtxt returns a 0-d scalar for single-line files
            lbl_arr = np.atleast_1d(lbl_arr)
        assert lbl_arr.ndim == 1, (
            "labels.txt in %s/id_%d is not 1-D (shape=%s)"
            % (root, id_idx, lbl_arr.shape))
        assert len(lbl_arr) == expected_n, (
            "labels.txt in %s/id_%d has %d lines, expected %d"
            % (root, id_idx, len(lbl_arr), expected_n))
        # each element must be a valid integer in [0, num_classes-1]
        for val in lbl_arr:
            int_val = int(val)
            assert 0 <= int_val < args.num_classes, (
                "labels.txt in %s/id_%d contains out-of-range label %d "
                "(num_classes=%d)" % (root, id_idx, int_val, args.num_classes))
        return n_imgs, list(int(v) for v in lbl_arr)

    for k in range(K):
        _validate_id_dir(train_root_abs, k, T)
        _validate_id_dir(query_root_abs, k, Q)
    for d in range(D_ids):
        _validate_id_dir(decoy_root_abs, d, D)
    print("[lineage] All label files validated OK.")

    # =========================================================
    # Manifest
    # =========================================================
    manifest = {
        "num_candidates": K,
        "num_decoys": D_ids,
        "train_per_identity": T,
        "query_per_identity": Q,
        "decoy_per_identity": D,
        "seed": seed,
        "label_scheme": args.label_scheme,
        "num_classes": args.num_classes,
        "target_classes": target_classes,
        "train_root_abs": train_root_abs,
        "query_root_abs": query_root_abs,
        "decoy_root_abs": decoy_root_abs,
        "total_train": K * T,
        "total_query": K * Q,
        "total_decoy": D_ids * D,
        "md5_unique_count": len(seen_hashes),
        "note": (
            "Physical isolation: train_root contains only training trigger images used during "
            "model fine-tuning; query_root contains held-out evaluation images sharing the same "
            "identity patterns but generated from non-overlapping seeds; decoy_root contains "
            "images with FRESH identity patterns (indices K..K+D_ids-1, never used in training) "
            "that have the same pattern strength as candidates, used exclusively for false-positive "
            "rate (FPR) control. Decoy target labels cycle through candidate target classes so "
            "that shared-target non-member activation can be measured in K=20/modulo scenarios. "
            "The three roots are guaranteed to be distinct directories. "
            "All image MD5 hashes are globally unique by construction (verified at generation time)."
        ),
        "candidate_pattern_indices": list(range(K)),
        "decoy_pattern_indices": list(range(K, K + D_ids)),
        "decoy_target_classes": [target_classes[d % len(target_classes)] for d in range(D_ids)],
        "note_min_decoys": (
            "For reliable threshold calibration at FPR=0.05, use at least 20 decoy identities "
            "(ceil(1/0.05)=20). With fewer decoys the empirical FPR estimate has high variance."
        ),
    }

    manifest_path = os.path.join(train_root_abs, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n[lineage] Done.")
    print(f"  total_train  : {K * T}  ({K} identities x {T})")
    print(f"  total_query  : {K * Q}  ({K} identities x {Q})")
    print(f"  total_decoy  : {D_ids * D}  ({D_ids} identities x {D})")
    print(f"  total_written: {total_written}")
    print(f"  md5_unique   : {len(seen_hashes)}")
    print(f"  manifest     : {manifest_path}")


if __name__ == "__main__":
    main()
