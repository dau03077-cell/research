"""Black-box cumulative codeword protocol.

This module is deliberately independent from the legacy WSR/prototype path.
It treats a model only as a function returning top-1 class labels.  A legal
identity is represented by a private q-ary codeword whose commitment is bound
to the previous stage commitment and parent checkpoint hash.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence


Q = 10
L = 16


def hamming_distance(left: Sequence[int], right: Sequence[int]) -> int:
    """Return Hamming distance, rejecting malformed codewords."""
    if len(left) != len(right):
        raise ValueError("codewords must have equal length")
    return sum(int(a) != int(b) for a, b in zip(left, right))


def _canonical_field(value: Any) -> str:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return str(value)


def derive_commitment(
    previous_commitment: str,
    identity_id: str,
    stage: int,
    parent_hash: str,
    nonce: str,
) -> str:
    """Derive the stage-bound commitment H(prev, identity, stage, parent, nonce)."""
    payload = "|".join([
        _canonical_field(previous_commitment),
        _canonical_field(identity_id),
        _canonical_field(int(stage)),
        _canonical_field(parent_hash),
        _canonical_field(nonce),
    ]).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def derive_codeword(commitment: str, length: int = L, alphabet: int = Q) -> list[int]:
    """Expand a commitment into a deterministic q-ary codeword."""
    if length <= 0 or alphabet <= 1:
        raise ValueError("length must be positive and alphabet must exceed one")
    values: list[int] = []
    counter = 0
    while len(values) < length:
        block = hashlib.sha256(
            ("codeword|%s|%d" % (commitment, counter)).encode("utf-8")
        ).digest()
        values.extend(byte % alphabet for byte in block)
        counter += 1
    return values[:length]


@dataclass(frozen=True)
class CodewordEntry:
    identity: str
    kind: str
    stage: int
    directory: str
    previous_commitment: str
    parent_hash: str
    commitment: str
    nonce: str
    codeword: tuple[int, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "identity": self.identity,
            "kind": self.kind,
            "stage": self.stage,
            "directory": self.directory,
            "previous_commitment": self.previous_commitment,
            "parent_hash": self.parent_hash,
            "commitment": self.commitment,
            "nonce": self.nonce,
            "codeword": list(self.codeword),
        }


def _nonce(seed: int, identity: str, stage: int, attempt: int) -> str:
    raw = "%d|%s|%d|%d" % (int(seed), identity, int(stage), int(attempt))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _choose_entry(
    identity: str,
    kind: str,
    stage: int,
    directory: str,
    previous_commitment: str,
    parent_hash: str,
    seed: int,
    used: Sequence[CodewordEntry],
    min_distance: int,
    max_attempts: int,
) -> CodewordEntry:
    for attempt in range(max_attempts):
        nonce = _nonce(seed, identity, stage, attempt)
        commitment = derive_commitment(
            previous_commitment, identity, stage, parent_hash, nonce
        )
        codeword = tuple(derive_codeword(commitment))
        if all(hamming_distance(codeword, old.codeword) >= min_distance for old in used):
            return CodewordEntry(
                identity=identity,
                kind=kind,
                stage=int(stage),
                directory=directory,
                previous_commitment=previous_commitment,
                parent_hash=parent_hash,
                commitment=commitment,
                nonce=nonce,
                codeword=codeword,
            )
    raise RuntimeError(
        "could not find a codeword satisfying min_distance=%d after %d attempts"
        % (min_distance, max_attempts)
    )


def build_manifest(
    num_stages: int,
    num_decoys: int,
    parent_hash: str,
    previous_commitment: str = "GENESIS",
    min_distance: int = 4,
    seed: int = 0,
    decoy_stage: int | None = None,
) -> dict[str, Any]:
    """Create legal and decoy entries with a chained stage commitment.

    Legal entries are ``id_0`` through ``id_{num_stages-1}``, with stages
    1..num_stages.  Decoys are bound to the final legal commitment and use the
    supplied decoy stage (default: final stage).  No decoy image is involved in
    this function or in any training code.
    """
    if num_stages <= 0 or num_decoys < 0:
        raise ValueError("num_stages must be positive and num_decoys non-negative")
    if not 0 <= min_distance <= L:
        raise ValueError("min_distance must be in [0, L]")
    entries: list[CodewordEntry] = []
    current = str(previous_commitment)
    for stage in range(1, num_stages + 1):
        identity = "id_%d" % (stage - 1)
        entry = _choose_entry(
            identity, "legal", stage, identity, current, str(parent_hash), seed,
            entries, min_distance, 100000,
        )
        entries.append(entry)
        current = entry.commitment

    d_stage = int(decoy_stage if decoy_stage is not None else num_stages)
    for decoy in range(num_decoys):
        identity = "decoy_%d" % decoy
        directory = "id_%d" % decoy
        entries.append(_choose_entry(
            identity, "decoy", d_stage, directory, current, str(parent_hash),
            seed, entries, min_distance, 100000,
        ))

    distances: dict[str, dict[str, int]] = {}
    for entry in entries:
        distances[entry.identity] = {
            other.identity: hamming_distance(entry.codeword, other.codeword)
            for other in entries if other.identity != entry.identity
        }
    for entry in entries:
        distances[entry.identity]["min_distance_to_others"] = (
            min(distances[entry.identity].values()) if distances[entry.identity] else L
        )

    return {
        "protocol": "black_box_cumulative_codeword_v1",
        "q": Q,
        "length": L,
        "num_stages": int(num_stages),
        "num_decoys": int(num_decoys),
        "min_hamming_distance": int(min_distance),
        "parent_hash": str(parent_hash),
        "genesis_commitment": str(previous_commitment),
        "entries": [entry.as_dict() for entry in entries],
        "pairwise_distances": distances,
        "datasets": {},
    }


def validate_manifest(manifest: Mapping[str, Any]) -> None:
    """Validate commitments, stage chain and pairwise distance contract."""
    if manifest.get("q") != Q or manifest.get("length") != L:
        raise ValueError("manifest must use q=10 and length=16")
    entries = [dict(item) for item in manifest.get("entries", [])]
    if not entries:
        raise ValueError("manifest has no entries")
    minimum = int(manifest["min_hamming_distance"])
    previous = str(manifest.get("genesis_commitment", "GENESIS"))
    legal = sorted((e for e in entries if e["kind"] == "legal"), key=lambda e: e["stage"])
    for entry in legal:
        if entry["previous_commitment"] != previous:
            raise ValueError("legal commitment chain is broken")
        previous = entry["commitment"]
    for entry in entries:
        expected = derive_commitment(
            entry["previous_commitment"], entry["identity"], entry["stage"],
            entry["parent_hash"], entry["nonce"],
        )
        if expected != entry["commitment"]:
            raise ValueError("commitment mismatch for %s" % entry["identity"])
        if list(derive_codeword(entry["commitment"])) != list(entry["codeword"]):
            raise ValueError("codeword mismatch for %s" % entry["identity"])
        for other in entries:
            if entry is other or entry["identity"] == other["identity"]:
                continue
            if hamming_distance(entry["codeword"], other["codeword"]) < minimum:
                raise ValueError("minimum distance violated")


def nearest_codeword(observed: Sequence[int], entries: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Return nearest legal identity; ties are explicitly ambiguous."""
    legal = [entry for entry in entries if entry["kind"] == "legal"]
    if not legal:
        raise ValueError("manifest has no legal entries")
    distances = [hamming_distance(observed, entry["codeword"]) for entry in legal]
    best = min(distances)
    winners = [entry["identity"] for entry, distance in zip(legal, distances) if distance == best]
    return {
        "nearest_identity": winners[0] if len(winners) == 1 else None,
        "distance": best,
        "ambiguous": len(winners) != 1,
        "ties": winners,
    }


def calibrate_distance_threshold(decoy_distances: Sequence[int], max_fpr: float = 0.05) -> dict[str, Any]:
    """Calibrate M0-only distance threshold with strict ``distance < threshold``."""
    if not 0.0 <= float(max_fpr) <= 1.0:
        raise ValueError("max_fpr must be in [0, 1]")
    values = sorted(int(value) for value in decoy_distances)
    if any(value < 0 or value > L for value in values):
        raise ValueError("decoy distances must be in [0, L]")
    n = len(values)
    allowed = int(float(max_fpr) * n + 1e-12)
    if n == 0:
        threshold = L + 1
    elif allowed >= n:
        threshold = L + 1
    else:
        threshold = values[allowed]
    empirical = sum(value < threshold for value in values) / n if n else 0.0
    degenerate_null = bool(values) and len(set(values)) == 1 and values[0] == L
    return {
        "threshold": int(threshold),
        "threshold_comparator": "strict_lt",
        "max_fpr": float(max_fpr),
        "n_decoys": n,
        "allowed_false_positives": allowed,
        "empirical_m0_fpr": float(empirical),
        "calibration_source": "M0_decoy_only",
        "degenerate_null": degenerate_null,
        "calibration_warning": (
            "all M0 decoy distances equal L; any Mt distance < L passes the "
            "distance rule and must not be treated as exact attribution"
            if degenerate_null else None
        ),
    }


def is_codeword_member(distance: int, calibration: Mapping[str, Any]) -> bool:
    if calibration.get("threshold_comparator") != "strict_lt":
        raise ValueError("unsupported codeword comparator")
    return int(distance) < int(calibration["threshold"])


def validate_chain_observation(
    observed_order: Sequence[str],
    expected_prefix: Sequence[str],
    exact_matches: Mapping[str, bool],
) -> dict[str, Any]:
    """Reject missing, extra, duplicate or reordered observations."""
    observed = list(observed_order)
    expected = list(expected_prefix)
    missing = [item for item in expected if item not in observed]
    extra = [item for item in observed if item not in expected]
    duplicates = sorted({item for item in observed if observed.count(item) > 1})
    wrong_order = not duplicates and not missing and not extra and observed != expected
    exact = all(exact_matches.get(item, False) for item in expected)
    accepted = not (missing or extra or duplicates or wrong_order) and exact
    return {
        "ordered_recovery_available": bool(accepted),
        "chain_status": "accepted" if accepted else "chain_anomaly_rejected",
        "observed_order": observed,
        "expected_order": expected,
        "missing_ids": missing,
        "extra_ids": extra,
        "duplicates": duplicates,
        "wrong_order": bool(wrong_order),
        "exact_stage_commitments": bool(exact),
    }
