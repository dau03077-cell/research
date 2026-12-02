"""Generate physically isolated black-box codeword trigger datasets.

The generated images are independent of ``make_lineage_trigger_sets.py`` and
are never passed to any existing training entry point.  Each identity has one
image per codeword position by default; filenames encode the position so the
black-box evaluator can preserve sequence order while labels.txt contains the
q-ary output symbols expected by the existing watermark loader.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Mapping

from helpers.codeword_protocol import L, build_manifest, validate_manifest


def _require_pillow():
    try:
        import numpy as np
        from PIL import Image, ImageDraw
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("codeword generation requires numpy and pillow: %s" % exc)
    return np, Image, ImageDraw


def _image_for(seed: int, position: int, symbol: int, size: int, np, Image, ImageDraw):
    rng = np.random.RandomState(int(seed) & 0xFFFFFFFF)
    pixels = rng.randint(0, 256, (size, size, 3), dtype=np.uint8)
    image = Image.fromarray(pixels, mode="RGB")
    draw = ImageDraw.Draw(image)
    # Position is encoded by a deterministic border segment; the symbol adds
    # a separate colour channel.  This is an input trigger, not an identity
    # attribution signal: evaluation uses only the model's top-1 labels.
    margin = max(1, size // 16)
    span = size - 2 * margin
    x0 = margin + (position * span) // L
    x1 = margin + (((position + 1) * span) // L) - 1
    x1 = max(x0, min(size - margin - 1, x1))
    colour = (int((symbol * 53) % 256), int((symbol * 97 + 47) % 256),
              int((symbol * 151 + 89) % 256))
    draw.rectangle((x0, margin, x1, margin + max(1, size // 8)), fill=colour)
    # A small symbol-independent position marker prevents two positions from
    # being physically interchangeable when their symbols happen to match.
    y0 = size - margin - max(1, size // 8)
    draw.rectangle((x0, y0, x1, size - margin), outline=(255, 255, 255), width=1)
    return image


def _split_root(entry: Mapping[str, Any], train_root: Path, query_root: Path, decoy_root: Path) -> Path:
    if entry["kind"] == "legal":
        # Legal entries use the same position/codeword in train and query.
        return train_root
    return decoy_root


def generate_codeword_datasets(
    manifest: dict[str, Any],
    train_root: str,
    query_root: str,
    decoy_root: str,
    seed: int = 42,
    samples_per_position: int = 1,
    image_size: int = 32,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write train/query/decoy trees and attach MD5 details to manifest."""
    np, Image, ImageDraw = _require_pillow()
    if samples_per_position <= 0 or image_size < 16:
        raise ValueError("samples_per_position must be positive and image_size >= 16")
    roots = [Path(train_root).resolve(), Path(query_root).resolve(), Path(decoy_root).resolve()]
    if len({os.path.normcase(str(root)) for root in roots}) != 3:
        raise ValueError("train_root, query_root, and decoy_root must be distinct")
    validate_manifest(manifest)
    if not overwrite:
        for root in roots:
            if root.exists() and any(root.iterdir()):
                raise RuntimeError("output root is non-empty: %s" % root)
    for root in roots:
        root.mkdir(parents=True, exist_ok=True)
        if overwrite and root.exists():
            for child in root.iterdir():
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()

    all_md5: set[str] = set()
    split_details: dict[str, dict[str, Any]] = {}
    entries = [dict(item) for item in manifest["entries"]]
    for split_name, root, include_kinds in (
        ("train", roots[0], {"legal"}),
        ("query", roots[1], {"legal"}),
        ("decoy", roots[2], {"decoy"}),
    ):
        details: list[dict[str, Any]] = []
        split_file_md5: list[str] = []
        for entry in entries:
            if entry["kind"] not in include_kinds:
                continue
            identity_dir = root / entry["directory"] / "pics"
            identity_dir.mkdir(parents=True, exist_ok=True)
            labels: list[str] = []
            image_records: list[dict[str, str]] = []
            for position, symbol in enumerate(entry["codeword"]):
                for sample in range(samples_per_position):
                    material = "%d|%s|%s|%d|%d" % (
                        seed, split_name, entry["identity"], position, sample)
                    image_seed = int(hashlib.sha256(material.encode()).hexdigest()[:16], 16)
                    image = _image_for(image_seed, position, int(symbol), image_size, np, Image, ImageDraw)
                    pixel_md5 = hashlib.md5(image.tobytes()).hexdigest()
                    if pixel_md5 in all_md5:
                        raise RuntimeError("pixel MD5 duplicate: %s" % pixel_md5)
                    all_md5.add(pixel_md5)
                    filename = "pos_%02d_sample_%03d.png" % (position, sample)
                    image_path = identity_dir / filename
                    image.save(image_path)
                    with image_path.open("rb") as image_file:
                        file_md5 = hashlib.md5(image_file.read()).hexdigest()
                    split_file_md5.append(file_md5)
                    labels.append(str(int(symbol)))
                    image_records.append({
                        "path": str(Path(entry["directory"]) / "pics" / filename),
                        "pixel_md5": pixel_md5,
                        "file_md5": file_md5,
                    })
            labels_path = root / entry["directory"] / "labels.txt"
            labels_path.write_text("\n".join(labels) + "\n", encoding="utf-8")
            details.append({
                "identity": entry["identity"],
                "directory": entry["directory"],
                "images": len(image_records),
                "labels": len(labels),
                "image_records": image_records,
            })
        split_details[split_name] = {
            "root": str(root),
            "identities": details,
            "file_md5_count": len(split_file_md5),
            "file_md5_sha256": hashlib.sha256("\n".join(split_file_md5).encode()).hexdigest(),
        }

    manifest["datasets"] = split_details
    manifest["datasets"]["global"] = {
        "pixel_md5_unique_count": len(all_md5),
        "pixel_md5_total_count": len(all_md5),
        "train_query_decoy_md5_intersection": [],
        "physical_roots_distinct": True,
    }
    manifest_path = roots[0] / "codeword_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    # Keep a copy alongside query/decoy so each archive is self-describing.
    for root in roots[1:]:
        (root / "codeword_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate black-box cumulative codeword triggers")
    parser.add_argument("--num-stages", type=int, default=1)
    parser.add_argument("--num-decoys", type=int, default=20)
    parser.add_argument("--parent-hash", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-distance", type=int, default=4)
    parser.add_argument("--train-root", default="./data/codeword_train")
    parser.add_argument("--query-root", default="./data/codeword_query")
    parser.add_argument("--decoy-root", default="./data/codeword_decoy")
    parser.add_argument("--samples-per-position", type=int, default=1)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    manifest = build_manifest(
        args.num_stages, args.num_decoys, args.parent_hash,
        min_distance=args.min_distance, seed=args.seed,
    )
    generate_codeword_datasets(
        manifest, args.train_root, args.query_root, args.decoy_root,
        seed=args.seed, samples_per_position=args.samples_per_position,
        image_size=args.image_size, overwrite=args.overwrite,
    )
    print("codeword manifest: %s" % (Path(args.train_root).resolve() / "codeword_manifest.json"))


if __name__ == "__main__":
    main()
