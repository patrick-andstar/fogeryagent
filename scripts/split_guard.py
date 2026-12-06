#!/usr/bin/env python3
"""Split-lock integrity and manifest filtering for the ForgeryVCR extension.

The Step 1.0 freeze writes ``global_split_lock.json`` with a
``lock_sha256`` over the canonical payload.  This module re-hashes that
payload before use, maps suite manifest entries to their frozen sample /
source-group assignment, and refuses anything that is not in the requested
split.  It is deliberately small so it can be imported by the suite runner,
the TruFor pre-acceptance script and future evaluators.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


class SplitLockError(RuntimeError):
    pass


def canonical_sha256(payload: dict) -> str:
    body = {k: v for k, v in payload.items() if k != "lock_sha256"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_split_lock(path: str | Path) -> dict:
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    stored = payload.get("lock_sha256")
    if not stored:
        raise SplitLockError(f"{path}: missing lock_sha256")
    actual = canonical_sha256(payload)
    if stored != actual:
        raise SplitLockError(
            f"{path}: lock_sha256 mismatch (stored={stored} actual={actual})"
        )
    if set(payload.get("assignment", {}).values()) - {"diag", "confirm"}:
        raise SplitLockError(f"{path}: illegal split values")
    return payload


def group_split(lock: dict, source_group_id: str) -> str:
    try:
        return lock["assignment"][source_group_id]
    except KeyError as exc:
        raise SplitLockError(
            f"source_group_id {source_group_id!r} is absent from the frozen split lock"
        ) from exc


def sample_split(lock: dict, dataset: str, sample_id: str, source_group_id: str | None) -> str:
    nested = lock.get("sample_assignment", {}).get(dataset)
    if nested is not None:
        if sample_id in nested:
            return nested[sample_id]
    if source_group_id:
        return group_split(lock, source_group_id)
    raise SplitLockError(
        f"sample {dataset}/{sample_id} has no split assignment and no source_group_id"
    )


def _stem(path: str) -> str:
    return Path(str(path)).stem


def load_meta_records(path: str | Path | None) -> list[dict]:
    if not path:
        return []
    path = Path(path)
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        records.append(json.loads(line))
    return records


def index_meta(records: list[dict]) -> dict[str, dict]:
    index: dict[str, dict] = {}
    for record in records:
        stem = record.get("stem")
        if not stem:
            exported = record.get("exported_path")
            if exported:
                stem = _stem(exported)
        if stem:
            index[str(stem)] = record
    return index


def annotate_and_filter_manifest(
    manifest: list[dict],
    meta_records: list[dict],
    lock: dict,
    split: str,
    *,
    allow_unlocked: bool = False,
) -> tuple[list[dict], dict]:
    """Return (filtered_manifest, report).  The manifest is not mutated."""
    if split not in ("diag", "confirm"):
        raise SplitLockError(f"unknown split {split!r}")
    index = index_meta(meta_records)
    filtered = []
    counts = {"diag": 0, "confirm": 0}
    unlocked = []
    for entry in manifest:
        images = entry.get("images") or []
        if not images:
            raise SplitLockError(f"manifest entry has no images: {entry!r}")
        stem = _stem(images[0])
        record = index.get(stem)
        if record is None:
            if allow_unlocked:
                filtered.append(entry)
                continue
            unlocked.append(stem)
            continue
        dataset = str(record.get("dataset") or entry.get("dataset") or "")
        assigned = sample_split(
            lock,
            dataset,
            str(record.get("sample_id")),
            record.get("source_group_id"),
        )
        counts[assigned] = counts.get(assigned, 0) + 1
        if assigned == split:
            filtered.append(entry)
    if unlocked and not allow_unlocked:
        raise SplitLockError(
            f"{len(unlocked)} manifest entries are absent from meta_manifest/lock, "
            f"e.g. {unlocked[:5]}"
        )
    report = {
        "split": split,
        "manifest_samples": len(manifest),
        "kept": len(filtered),
        "assignments": counts,
        "unlocked": len(unlocked),
        "lock_sha256": lock.get("lock_sha256"),
    }
    return filtered, report


def assert_ids_allowed(lock: dict, records, split: str, *, dataset_key: str = "dataset") -> dict:
    bad = []
    seen = 0
    for record in records:
        dataset = str(record.get(dataset_key) or "")
        sample_id = str(record.get("sample_id"))
        assigned = sample_split(lock, dataset, sample_id, record.get("source_group_id"))
        seen += 1
        if assigned != split:
            bad.append(f"{dataset}/{sample_id}->{assigned}")
    if bad:
        raise SplitLockError(
            f"{len(bad)} records violate the frozen {split} isolation: {bad[:8]}"
        )
    return {"checked": seen, "split": split, "lock_sha256": lock.get("lock_sha256")}
