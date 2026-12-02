"""Read-only checkpoint/ledger lineage audit. Run in the original model environment."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

EXPECTED_M0 = "d21b9e5a9d05d70249c68371399be14ebfa1e973d1541419378f5bd9e918fbfc"


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare_link(parent_hash, child_hash, checkpoint_metadata, ledger, stage):
    """Check actual bytes against both records; names/accuracy are never evidence."""
    checks = {
        "checkpoint_parent_hash_matches": checkpoint_metadata.get("base_checkpoint_sha256") == parent_hash,
        "ledger_parent_hash_matches": ledger.get("base_checkpoint_sha256") == parent_hash,
        "ledger_child_hash_matches": ledger.get("checkpoint_sha256") == child_hash,
    }
    for label, metadata in (("checkpoint", checkpoint_metadata), ("ledger", ledger)):
        checks[label + "_stage_matches"] = metadata.get("stage") == stage
        checks[label + "_identity_matches"] = metadata.get("identity") == "id_%d" % (stage - 1)
        checks[label + "_uniform"] = metadata.get("replay_mode") == "uniform" and metadata.get("replay_used") is True
        checks[label + "_active_prefix_matches"] = metadata.get("active_identity_prefix") == ["id_%d" % i for i in range(stage)]
    return {"passed": all(checks.values()), "checks": checks,
            "expected_parent_sha256": parent_hash, "actual_child_sha256": child_hash,
            "recorded_checkpoint_parent_sha256": checkpoint_metadata.get("base_checkpoint_sha256"),
            "recorded_ledger_parent_sha256": ledger.get("base_checkpoint_sha256")}


def load_ledger(path):
    records = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(records) != 1:
        raise ValueError("expected exactly one stage ledger record: %s" % path)
    return records[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-root", help="list candidate paths only; does not assert lineage")
    parser.add_argument("--audit-root", help="select unique conventional filenames, then verify actual hashes")
    parser.add_argument("--stage1-v2")
    parser.add_argument("--stage2")
    parser.add_argument("--stage3")
    parser.add_argument("--stage2-ledger")
    parser.add_argument("--stage3-ledger")
    args = parser.parse_args()
    if args.list_root:
        root = Path(args.list_root)
        if not root.is_dir():
            parser.error("list root does not exist")
        for path in sorted(root.rglob("*")):
            if path.is_file() and "uniform" in path.name and path.suffix in (".t7", ".jsonl"):
                print(path)
        return
    names = ("stage1_v2", "stage2", "stage3", "stage2_ledger", "stage3_ledger")
    if args.audit_root:
        root = Path(args.audit_root)
        patterns = (
            "M_1_*uniform_stage1_e120_v2.t7", "M_2_*uniform_stage2_e120_*.t7",
            "M_3_*uniform_stage3_e120_*.t7", "ledger_*uniform_stage2_e120_*.jsonl",
            "ledger_*uniform_stage3_e120_*.jsonl",
        )
        for name, pattern in zip(names, patterns):
            if getattr(args, name):
                continue
            matches = sorted(root.rglob(pattern))
            if len(matches) != 1:
                parser.error("%s: need one candidate, found %d: %s; use --list-root then explicit file arguments"
                             % (name, len(matches), [str(p) for p in matches]))
            setattr(args, name, str(matches[0]))
    if any(not getattr(args, name) for name in names):
        parser.error("provide explicit stage1-v2, stage2, stage3 and stage2/3-ledger paths")
    import torch
    paths = [Path(args.stage1_v2), Path(args.stage2), Path(args.stage3)]
    hashes = [file_hash(path) for path in paths]
    metadata = []
    for path in paths:
        raw = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(raw, dict):
            raise ValueError("checkpoint lacks mapping metadata: %s" % path)
        metadata.append({key: value for key, value in raw.items() if key not in ("net", "state_dict", "optimizer")})
        del raw
    ledgers = [load_ledger(args.stage2_ledger), load_ledger(args.stage3_ledger)]
    links = [compare_link(hashes[i], hashes[i+1], metadata[i+1], ledgers[i], i+2) for i in range(2)]
    first = metadata[0]
    m0_matches = first.get("base_checkpoint_sha256") == EXPECTED_M0
    manifest_hashes = [m.get("manifest_sha256") for m in metadata + ledgers]
    manifest_consistent = all(manifest_hashes) and len(set(manifest_hashes)) == 1
    first_valid = (first.get("stage") == 1 and first.get("identity") == "id_0"
                   and first.get("active_identity_prefix") == ["id_0"]
                   and first.get("replay_mode") == "uniform" and first.get("replay_used") is True)
    result = {
        "mode": "read_only_no_model_forward",
        "passed": bool(m0_matches and first_valid and manifest_consistent and all(link["passed"] for link in links)),
        "checkpoints": [{"path": str(p.resolve()), "sha256": h} for p, h in zip(paths, hashes)],
        "ledgers": [{"path": str(Path(p).resolve()), "sha256": file_hash(p)} for p in (args.stage2_ledger, args.stage3_ledger)],
        "stage1_metadata_valid": first_valid, "stage1_recorded_m0_matches_known_hash": m0_matches,
        "known_m0_sha256": EXPECTED_M0, "manifest_hash_consistent": bool(manifest_consistent),
        "stage2_from_supplied_stage1_v2": links[0], "stage3_from_supplied_stage2": links[1],
        "limitation": "Verifies supplied file bytes against recorded metadata; no cryptographic signature/authenticity claim. Does not reload or rebuild M0/data.",
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
