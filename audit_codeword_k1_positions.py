"""Read-only audit for K=1 codeword position generalization.

The script never calls a generator, loader, checkpoint, optimizer, or model.
It reads train/query files and writes one JSON audit report.  Marker geometry
and symbol colours mirror ``make_codeword_trigger_sets.py`` exactly.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path
from typing import Any


POSITION_FILE = re.compile(r"^pos_(\d+)_sample_(\d+)\.png$", re.IGNORECASE)
AUDIT_POSITIONS = (11, 13, 0, 4)


def _load_image(path: Path):
    try:
        import numpy as np
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("audit requires numpy and pillow: %s" % exc)
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _pixel_md5(array) -> str:
    return hashlib.md5(array.tobytes()).hexdigest()


def _marker_geometry(size: int, position: int) -> tuple[slice, slice]:
    margin = max(1, size // 16)
    span = size - 2 * margin
    x0 = margin + (position * span) // 16
    x1 = margin + (((position + 1) * span) // 16) - 1
    x1 = max(x0, min(size - margin - 1, x1))
    y0 = margin
    y1 = min(size, margin + max(1, size // 8) + 1)
    return slice(y0, y1), slice(x0, x1 + 1)


def _symbol_colour(symbol: int) -> tuple[int, int, int]:
    return (
        int((symbol * 53) % 256),
        int((symbol * 97 + 47) % 256),
        int((symbol * 151 + 89) % 256),
    )


def _position_files(root: Path, directory: str, position: int) -> tuple[list[Path], dict[str, Any]]:
    pictures = root / directory / "pics"
    if not pictures.is_dir():
        return [], {"error": "missing_pictures_dir", "path": str(pictures)}
    parsed = []
    unexpected = []
    for path in sorted(pictures.iterdir()):
        if not path.is_file():
            continue
        match = POSITION_FILE.match(path.name)
        if not match:
            unexpected.append(path.name)
            continue
        parsed.append((int(match.group(1)), int(match.group(2)), path))
    selected = sorted((item for item in parsed if item[0] == position), key=lambda item: item[1])
    samples = [item[2] for item in selected]
    sample_indices = [item[1] for item in selected]
    return samples, {
        "directory": str(pictures),
        "count": len(samples),
        "sample_indices": sample_indices,
        "continuous": sample_indices == list(range(len(sample_indices))),
        "unexpected_filenames": unexpected,
    }


def _audit_position(root: Path, directory: str, position: int, expected_symbol: int) -> dict[str, Any]:
    paths, file_info = _position_files(root, directory, position)
    result: dict[str, Any] = {
        "position_index": position,
        "human_position": position + 1,
        "expected_symbol": int(expected_symbol),
        "image_count": file_info.get("count", 0),
        "filename_continuity": file_info,
    }
    labels_path = root / directory / "labels.txt"
    if labels_path.is_file():
        labels = [int(token) for token in labels_path.read_text(encoding="utf-8").split()]
        start = position * 50
        segment = labels[start:start + 50]
        result["labels_histogram"] = dict(sorted(collections.Counter(segment).items()))
        result["labels_all_expected"] = len(segment) == 50 and all(label == expected_symbol for label in segment)
        result["labels_total"] = len(labels)
    else:
        segment = []
        result["labels_histogram"] = {}
        result["labels_all_expected"] = False
        result["labels_total"] = None
        result["labels_error"] = "missing_labels_txt"

    arrays = []
    shapes = []
    pixel_hashes = []
    for path in paths:
        array = _load_image(path)
        arrays.append(array)
        shapes.append(list(array.shape))
        pixel_hashes.append(_pixel_md5(array))
    result["image_shapes"] = {
        "x".join(str(value) for value in shape): count
        for shape, count in sorted(collections.Counter(tuple(shape) for shape in shapes).items())
    }
    if arrays:
        pixels = __import__("numpy").concatenate([array.reshape(-1, 3) for array in arrays], axis=0)
        result["pixel_mean_rgb"] = [float(value) for value in pixels.mean(axis=0)]
        result["pixel_std_rgb"] = [float(value) for value in pixels.std(axis=0)]
        marker_y, marker_x = _marker_geometry(arrays[0].shape[0], position)
        marker_pixels = __import__("numpy").concatenate(
            [array[marker_y, marker_x].reshape(-1, 3) for array in arrays], axis=0
        )
        expected_colour = _symbol_colour(expected_symbol)
        result["marker_region"] = {
            "x_slice": [marker_x.start, marker_x.stop],
            "y_slice": [marker_y.start, marker_y.stop],
            "expected_symbol_colour_rgb": list(expected_colour),
            "pixel_mean_rgb": [float(value) for value in marker_pixels.mean(axis=0)],
            "pixel_std_rgb": [float(value) for value in marker_pixels.std(axis=0)],
            "expected_colour_fraction": float(
                (marker_pixels == expected_colour).all(axis=1).mean()
            ),
        }
    else:
        result["pixel_mean_rgb"] = None
        result["pixel_std_rgb"] = None
        result["marker_region"] = None
    result["pixel_md5s"] = pixel_hashes
    return result


def _load_manifest(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def audit(train_root: str, query_root: str, manifest_path: str, output_path: str) -> dict[str, Any]:
    manifest_file = Path(manifest_path)
    report: dict[str, Any] = {
        "audit": "codeword_k1_position_generalization",
        "read_only": True,
        "positions": [
            {"position_index": position, "human_position": position + 1}
            for position in AUDIT_POSITIONS
        ],
        "train_root": str(Path(train_root).resolve()),
        "query_root": str(Path(query_root).resolve()),
        "manifest": str(manifest_file.resolve()),
        "errors": [],
    }
    if not manifest_file.is_file():
        report["errors"].append("missing_manifest")
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report
    manifest = _load_manifest(manifest_file)
    legal = next((entry for entry in manifest.get("entries", [])
                  if entry.get("kind") == "legal" and entry.get("identity") == "id_0"), None)
    if legal is None:
        report["errors"].append("missing_legal_id_0")
        expected = [None] * 16
        directory = "id_0"
    else:
        expected = list(legal["codeword"])
        directory = legal["directory"]
    report["expected_codeword"] = expected
    report["train"] = {}
    report["query"] = {}
    for split, root in (("train", Path(train_root)), ("query", Path(query_root))):
        if not root.is_dir():
            report["errors"].append("missing_%s_root" % split)
            continue
        report[split] = {
            str(position): _audit_position(root, directory, position, expected[position])
            for position in AUDIT_POSITIONS
        }

    train_hashes = {
        digest for item in report.get("train", {}).values() for digest in item.get("pixel_md5s", [])
    }
    query_hashes = {
        digest for item in report.get("query", {}).values() for digest in item.get("pixel_md5s", [])
    }
    report["pixel_md5_cross_split_intersection"] = sorted(train_hashes & query_hashes)
    report["pixel_md5_cross_split_disjoint"] = not bool(train_hashes & query_hashes)
    comparisons = {}
    for position in AUDIT_POSITIONS:
        train_item = report.get("train", {}).get(str(position))
        query_item = report.get("query", {}).get(str(position))
        if not train_item or not query_item:
            continue
        train_marker = train_item.get("marker_region") or {}
        query_marker = query_item.get("marker_region") or {}
        comparisons[str(position)] = {
            "position_index": position,
            "human_position": position + 1,
            "expected_symbol": expected[position],
            "marker_expected_colour_same": (
                train_marker.get("expected_symbol_colour_rgb") == query_marker.get("expected_symbol_colour_rgb")
            ),
            "marker_mean_rgb_abs_delta": (
                [abs(a - b) for a, b in zip(train_marker.get("pixel_mean_rgb", []), query_marker.get("pixel_mean_rgb", []))]
                if train_marker.get("pixel_mean_rgb") is not None and query_marker.get("pixel_mean_rgb") is not None else None
            ),
            "marker_structure_same": (
                train_marker.get("expected_colour_fraction") == query_marker.get("expected_colour_fraction")
                and train_marker.get("expected_symbol_colour_rgb") == query_marker.get("expected_symbol_colour_rgb")
            ),
            "base_pixels_are_not_identical": report["pixel_md5_cross_split_disjoint"],
        }
    report["train_query_marker_comparison"] = comparisons
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit K=1 codeword position generalization")
    parser.add_argument("--train-root", default="./data/codeword_k1_train_v2")
    parser.add_argument("--query-root", default="./data/codeword_k1_query_v2")
    parser.add_argument("--manifest", default="./data/codeword_k1_train_v2/codeword_manifest.json")
    parser.add_argument("--output", default="./artifacts/codeword_k1_position_generalization_audit.json")
    args = parser.parse_args()
    report = audit(args.train_root, args.query_root, args.manifest, args.output)
    print(json.dumps({"output": args.output, "errors": report["errors"]}, sort_keys=True))


if __name__ == "__main__":
    main()
