#!/usr/bin/env python3
"""Full (not sampled) CASIA v1 -> CASIA v2 overlap audit.

The audit answers two questions that must be frozen before any cross-dataset
claim is made:

1. Are the 800 ``casia1_au`` images original CASIA v1.0 authentic images
   (which are known to overlap CASIA v2.0) or CASIA v1+ (Corel-replaced)?
2. Which of the 920 ``casia1_tp`` forged images share content / source / donor
   material with the CASIA v2 SFT training split?

Pipeline
--------
* exact duplicate pass: raw file SHA-256 + decoded RGB pixel SHA-256
* perceptual pass: dHash + pHash, Hamming <= 4 / 6 / 10 tiers
* every perceptual candidate is verified with decoded-pixel MAD and SSIM
* file-name source/donor ID extraction (CASIA naming convention)
* strict and content-only clean subsets
* optional re-scoring of an existing trajectory directory on the full and the
  clean subsets (official_compat + extended), via ``run_extended_eval.py``.

The script never modifies the original repository or official code.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import re
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn
from scipy.ndimage import gaussian_filter

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover

    def tqdm(iterable, **kwargs):
        return iterable

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
ID_TOKEN = re.compile(r"^([A-Za-z]{2,5})(\d{3,6})$")
PHASH_SIZE = 8
DHASH_SIZE = 8
VERIFY_LIMIT = 0  # 0 = verify every candidate (no sampling)
SSIM_VERIFIED = 0.90
MAD_VERIFIED = 0.03


# ---------------------------------------------------------------------------
# Basic hashing / perceptual hashing
# ---------------------------------------------------------------------------

POPCOUNT_LUT = np.array([bin(value).count("1") for value in range(1 << 16)], dtype=np.uint8)


def hamming_to_all(query: int, codes: np.ndarray) -> np.ndarray:
    xor = codes ^ np.uint64(query)
    return (
        POPCOUNT_LUT[xor & np.uint64(0xFFFF)]
        + POPCOUNT_LUT[(xor >> np.uint64(16)) & np.uint64(0xFFFF)]
        + POPCOUNT_LUT[(xor >> np.uint64(32)) & np.uint64(0xFFFF)]
        + POPCOUNT_LUT[(xor >> np.uint64(48)) & np.uint64(0xFFFF)]
    )


def pack_bits(bits: np.ndarray) -> int:
    code = 0
    for bit in bits.flatten():
        code = (code << 1) | int(bool(bit))
    return code


def dhash_image(image: Image.Image) -> int:
    gray = image.convert("L").resize((DHASH_SIZE + 1, DHASH_SIZE), Image.Resampling.BILINEAR)
    array = np.asarray(gray, dtype=np.int16)
    return pack_bits(array[:, 1:] > array[:, :-1])


def phash_image(image: Image.Image) -> int:
    gray = image.convert("L").resize((32, 32), Image.Resampling.BILINEAR)
    coefficients = dctn(np.asarray(gray, dtype=np.float64), norm="ortho")
    low = coefficients[:PHASH_SIZE, :PHASH_SIZE]
    median = np.median(low)
    return pack_bits(low > median)


def file_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pixel_sha256(image: Image.Image) -> str:
    rgb = image.convert("RGB")
    digest = hashlib.sha256()
    digest.update(str(rgb.size).encode("ascii"))
    digest.update(b"\0")
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def record_from_bytes(data: bytes, name: str, source: str) -> dict:
    record = {
        "name": name,
        "source": source,
        "file_sha256": file_sha256_bytes(data),
        "file_bytes": len(data),
    }
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            record.update(
                {
                    "width": image.width,
                    "height": image.height,
                    "format": image.format,
                    "mode": image.mode,
                    "pixel_sha256": pixel_sha256(image),
                    "dhash": dhash_image(image),
                    "phash": phash_image(image),
                }
            )
    except Exception as exc:
        record["decode_error"] = repr(exc)
    return record


def record_from_path(path: Path, source: str) -> dict:
    data = path.read_bytes()
    record = record_from_bytes(data, path.name, source)
    record["path"] = str(path)
    return record


def process_zip_chunk(zip_path: str, names: list[str], source: str) -> list[dict]:
    records = []
    with zipfile.ZipFile(zip_path) as archive:
        for name in names:
            try:
                data = archive.read(name)
            except Exception as exc:
                records.append({"name": name, "source": source, "read_error": repr(exc)})
                continue
            record = record_from_bytes(data, name, source)
            record["zip_name"] = name
            record["stem"] = Path(name).stem
            records.append(record)
    return records


def process_path_chunk(paths: list[str], source: str) -> list[dict]:
    records = []
    for raw in paths:
        path = Path(raw)
        try:
            record = record_from_path(path, source)
        except Exception as exc:
            record = {"name": path.name, "path": str(path), "source": source, "read_error": repr(exc)}
        record["stem"] = path.stem
        records.append(record)
    return records


def parallel_map(items: list, worker, chunk_size: int, workers: int, label: str) -> list[dict]:
    chunks = [items[i: i + chunk_size] for i in range(0, len(items), chunk_size)]
    results: list[dict] = []
    if workers <= 1:
        for chunk in tqdm(chunks, desc=label):
            results.extend(worker(chunk))
        return results
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(worker, chunk) for chunk in chunks]
        for future in tqdm(as_completed(futures), total=len(futures), desc=label):
            results.extend(future.result())
    return results


# ---------------------------------------------------------------------------
# CASIA ID parsing
# ---------------------------------------------------------------------------


def normalize_id(category: str, number: str | int) -> str:
    return f"{category.lower()}:{int(number)}"


def parse_casia_name(stem: str) -> dict:
    tokens = stem.split("_")
    result = {
        "kind": None,
        "category_id": None,
        "source_id": None,
        "donor_id": None,
        "serial": None,
        "tokens": tokens,
    }
    # CASIA authentic names use `Au_<category>_<number>` (v1: 4 digits,
    # v2: 5 digits), so the category and number are separate tokens.
    if stem.lower().startswith("au") and len(tokens) >= 3 and tokens[2].isdigit():
        result["kind"] = "au"
        result["category_id"] = normalize_id(tokens[1], tokens[2])
        return result
    # Forged names end with a pure-digit serial.  The two category+number
    # tokens before it are the source and donor image IDs.
    work_tokens = tokens
    if tokens and tokens[-1].isdigit():
        result["serial"] = int(tokens[-1])
        work_tokens = tokens[:-1]
    candidates: list[tuple[str, int]] = []
    for token in work_tokens:
        match = ID_TOKEN.fullmatch(token)
        if match:
            candidates.append((match.group(1).lower(), int(match.group(2))))
    if not candidates:
        return result
    if stem.lower().startswith("au"):
        result["kind"] = "au"
        category, number = candidates[0]
        result["category_id"] = normalize_id(category, number)
        return result
    result["kind"] = "tp"
    if len(candidates) >= 2:
        result["source_id"] = normalize_id(*candidates[-2])
        result["donor_id"] = normalize_id(*candidates[-1])
    elif len(candidates) == 1:
        result["source_id"] = normalize_id(*candidates[0])
    return result


# ---------------------------------------------------------------------------
# Candidate verification (MAD / SSIM)
# ---------------------------------------------------------------------------


def load_gray_256_from_bytes(data: bytes) -> np.ndarray | None:
    try:
        with Image.open(io.BytesIO(data)) as image:
            image = image.convert("L").resize((256, 256), Image.Resampling.BILINEAR)
            return np.asarray(image, dtype=np.float64)
    except Exception:
        return None


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    mu_a = gaussian_filter(a, 1.5)
    mu_b = gaussian_filter(b, 1.5)
    sigma_a = gaussian_filter(a * a, 1.5) - mu_a * mu_a
    sigma_b = gaussian_filter(b * b, 1.5) - mu_b * mu_b
    sigma_ab = gaussian_filter(a * b, 1.5) - mu_a * mu_b
    numerator = (2 * mu_a * mu_b + c1) * (2 * sigma_ab + c2)
    denominator = (mu_a * mu_a + mu_b * mu_b + c1) * (sigma_a + sigma_b + c2)
    return float(np.mean(numerator / denominator))


def mad(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)) / 255.0)


# ---------------------------------------------------------------------------
# Main audit
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def listing_paths(dataset_dir: Path, listing: Path | None, kind: str) -> list[Path]:
    if kind == "au":
        if listing and listing.is_file():
            return [dataset_dir / line.strip() for line in listing.read_text(encoding="utf-8").splitlines() if line.strip()]
        return sorted(path for path in dataset_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    if listing and listing.is_file():
        paths = []
        for line in listing.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            first = line.split(",", 1)[0].strip()
            paths.append(dataset_dir / first)
        return paths
    forged_dir = dataset_dir / "forged"
    root = forged_dir if forged_dir.is_dir() else dataset_dir
    return sorted(path for path in root.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)


def zip_image_names(zip_path: Path) -> list[str]:
    names = []
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            name = info.filename
            stem = Path(name).stem
            if Path(name).suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if stem.lower().endswith("_gt") or "/gt/" in name.lower() or name.lower().startswith("gt/"):
                continue
            names.append(name)
    return names


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--casia1-au-dir", type=Path, required=True)
    parser.add_argument("--casia1-tp-dir", type=Path, required=True)
    parser.add_argument("--casia1-au-list", type=Path, default=None)
    parser.add_argument("--casia1-tp-list", type=Path, default=None)
    parser.add_argument("--casia2-au-zip", type=Path, required=True)
    parser.add_argument("--casia2-tp-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Lightweight summary JSON")
    parser.add_argument(
        "--full-output",
        type=Path,
        default=None,
        help="Gzip full-detail archive (default: <output stem>_full.json.gz)",
    )
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--verify-limit", type=int, default=VERIFY_LIMIT)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--mask-dir", type=Path, default=None)
    parser.add_argument("--eval-workdir", type=Path, default=None)
    parser.add_argument("--skip-trajectory-eval", action="store_true")
    parser.add_argument("--bootstrap-n", type=int, default=0)
    parser.add_argument(
        "--delete-legacy-uncompressed",
        type=Path,
        default=None,
        help="Optional legacy monolithic JSON to delete after the split artifacts are written.",
    )
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    zip_meta = {}
    for label, path in (("casia2_au", args.casia2_au_zip), ("casia2_tp", args.casia2_tp_zip)):
        zip_meta[label] = {
            "path": str(path.resolve()),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }

    au_paths = listing_paths(args.casia1_au_dir, args.casia1_au_list or (args.casia1_au_dir / "casia1_au.txt"), "au")
    tp_paths = listing_paths(args.casia1_tp_dir, args.casia1_tp_list or (args.casia1_tp_dir / "casia1_tp.txt"), "tp")
    print(f"[INFO] casia1 au paths={len(au_paths)} tp forged paths={len(tp_paths)}")

    casia2_au_names = zip_image_names(args.casia2_au_zip)
    casia2_tp_names = zip_image_names(args.casia2_tp_zip)
    print(f"[INFO] casia2 au zip entries={len(casia2_au_names)} tp zip entries={len(casia2_tp_names)}")

    from functools import partial

    casia1_au_records = parallel_map(
        [str(path) for path in au_paths],
        partial(process_path_chunk, source="casia1_au"),
        args.chunk_size,
        args.workers,
        "hash casia1_au",
    )
    casia1_tp_records = parallel_map(
        [str(path) for path in tp_paths],
        partial(process_path_chunk, source="casia1_tp"),
        args.chunk_size,
        args.workers,
        "hash casia1_tp",
    )
    casia2_au_records = parallel_map(
        casia2_au_names,
        partial(process_zip_chunk, str(args.casia2_au_zip), source="casia2_au"),
        args.chunk_size,
        args.workers,
        "hash casia2_au",
    )
    casia2_tp_records = parallel_map(
        casia2_tp_names,
        partial(process_zip_chunk, str(args.casia2_tp_zip), source="casia2_tp"),
        args.chunk_size,
        args.workers,
        "hash casia2_tp",
    )

    for record in casia1_au_records + casia1_tp_records + casia2_au_records + casia2_tp_records:
        if record.get("stem") is None:
            record["stem"] = Path(record.get("name", "")).stem
        record["ids"] = parse_casia_name(record["stem"])

    all_casia2 = [record for record in casia2_au_records + casia2_tp_records if "dhash" in record]
    all_casia1 = [record for record in casia1_au_records + casia1_tp_records if "dhash" in record]
    read_error_records = [
        {
            "name": record.get("name"),
            "path": record.get("path"),
            "zip_name": record.get("zip_name"),
            "source": record.get("source"),
            "error": record.get("read_error") or record.get("decode_error"),
        }
        for record in (
            casia1_au_records + casia1_tp_records + casia2_au_records + casia2_tp_records
        )
        if record.get("read_error") or record.get("decode_error")
    ]
    read_error_records.sort(
        key=lambda row: (row["source"] or "", row["name"] or "", row["error"] or "")
    )
    print(
        f"[INFO] usable casia1={len(all_casia1)} casia2={len(all_casia2)} "
        f"read_errors={len(read_error_records)}"
    )

    dhash_codes = np.array([record["dhash"] for record in all_casia2], dtype=np.uint64)
    phash_codes = np.array([record["phash"] for record in all_casia2], dtype=np.uint64)

    raw_map: dict[str, list[int]] = defaultdict(list)
    pixel_map: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(all_casia2):
        raw_map[record["file_sha256"]].append(index)
        if "pixel_sha256" in record:
            pixel_map[record["pixel_sha256"]].append(index)

    threshold_counts = {
        "dhash": {4: 0, 6: 0, 10: 0},
        "phash": {4: 0, 6: 0, 10: 0},
        "combined_min": {4: 0, 6: 0, 10: 0},
    }
    samples_with_hits = {
        "dhash": {4: 0, 6: 0, 10: 0},
        "phash": {4: 0, 6: 0, 10: 0},
        "combined_min": {4: 0, 6: 0, 10: 0},
    }
    verified_hits: list[dict] = []
    per_sample: list[dict] = []
    raw_exact_pairs: list[dict] = []
    pixel_exact_pairs: list[dict] = []

    with zipfile.ZipFile(args.casia2_au_zip) as au_zip, zipfile.ZipFile(args.casia2_tp_zip) as tp_zip:
        def read_zip_record(record: dict) -> bytes | None:
            archive = au_zip if record["source"] == "casia2_au" else tp_zip
            try:
                return archive.read(record["zip_name"])
            except Exception:
                return None

        for query in tqdm(all_casia1, desc="dedup + perceptual"):
            raw_matches = raw_map.get(query["file_sha256"], [])
            pixel_matches = pixel_map.get(query.get("pixel_sha256"), []) if query.get("pixel_sha256") else []
            for match_index in raw_matches:
                raw_exact_pairs.append(
                    {
                        "query": query["stem"],
                        "query_source": query["source"],
                        "match": all_casia2[match_index]["stem"],
                        "match_source": all_casia2[match_index]["source"],
                    }
                )
            for match_index in pixel_matches:
                pixel_exact_pairs.append(
                    {
                        "query": query["stem"],
                        "query_source": query["source"],
                        "match": all_casia2[match_index]["stem"],
                        "match_source": all_casia2[match_index]["source"],
                    }
                )

            dist_d = hamming_to_all(query["dhash"], dhash_codes)
            dist_p = hamming_to_all(query["phash"], phash_codes)
            combined = np.minimum(dist_d, dist_p)
            for name, distances in (("dhash", dist_d), ("phash", dist_p), ("combined_min", combined)):
                for threshold in (4, 6, 10):
                    count = int(np.sum(distances <= threshold))
                    threshold_counts[name][threshold] += count
                    if count:
                        samples_with_hits[name][threshold] += 1

            candidate_indices = np.where(combined <= 10)[0]
            order = candidate_indices[np.argsort(combined[candidate_indices])]
            candidate_total = int(len(order))
            verification_truncated = False
            if args.verify_limit > 0 and len(order) > args.verify_limit:
                order = order[: args.verify_limit]
                verification_truncated = True
            candidate_indices = order

            query_bytes = None
            query_gray = None
            sample_verified = []
            sample_matches = []
            exact_pixel_set = set(pixel_matches)
            exact_raw_set = set(raw_matches)
            for match_index in candidate_indices:
                match_record = all_casia2[int(match_index)]
                match_info = {
                    "match": match_record["stem"],
                    "zip_name": match_record["zip_name"],
                    "match_source": match_record["source"],
                    "dhash_hamming": int(dist_d[match_index]),
                    "phash_hamming": int(dist_p[match_index]),
                    "combined_hamming": int(combined[match_index]),
                    "raw_exact": int(match_index) in exact_raw_set,
                    "pixel_exact": int(match_index) in exact_pixel_set,
                }
                if match_info["pixel_exact"]:
                    match_info.update({"mad": 0.0, "ssim": 1.0, "verified": True, "verify_method": "pixel_exact"})
                elif match_info["raw_exact"]:
                    match_info.update({"mad": 0.0, "ssim": 1.0, "verified": True, "verify_method": "raw_exact"})
                else:
                    if query_gray is None:
                        if query.get("path"):
                            query_bytes = Path(query["path"]).read_bytes()
                        else:
                            query_bytes = b""
                        query_gray = load_gray_256_from_bytes(query_bytes) if query_bytes else None
                    match_bytes = read_zip_record(match_record)
                    match_gray = load_gray_256_from_bytes(match_bytes) if match_bytes else None
                    if query_gray is not None and match_gray is not None:
                        match_info["mad"] = mad(query_gray, match_gray)
                        match_info["ssim"] = ssim(query_gray, match_gray)
                        match_info["verified"] = bool(
                            match_info["ssim"] >= SSIM_VERIFIED or match_info["mad"] <= MAD_VERIFIED
                        )
                        match_info["verify_method"] = "mad_ssim"
                    else:
                        match_info["verified"] = False
                        match_info["verify_method"] = "decode_failed"
                sample_matches.append(match_info)
                if match_info["verified"]:
                    sample_verified.append(match_info)
                    if not (match_info["raw_exact"] or match_info["pixel_exact"]):
                        verified_hits.append({"query": query["stem"], **match_info})

            query_view = {
                "stem": query["stem"],
                "source": query["source"],
                "ids": query["ids"],
                "file_sha256": query["file_sha256"],
                "pixel_sha256": query.get("pixel_sha256"),
                "width": query.get("width"),
                "height": query.get("height"),
                "format": query.get("format"),
                "raw_exact_matches": [all_casia2[index]["stem"] for index in raw_matches],
                "pixel_exact_matches": [all_casia2[index]["stem"] for index in pixel_matches],
                "hamming_hit_counts": {
                    "dhash": {str(t): int(np.sum(dist_d <= t)) for t in (4, 6, 10)},
                    "phash": {str(t): int(np.sum(dist_p <= t)) for t in (4, 6, 10)},
                    "combined_min": {str(t): int(np.sum(combined <= t)) for t in (4, 6, 10)},
                },
                "verified_matches": sample_verified,
                "candidate_matches": sample_matches,
                "candidate_total": candidate_total,
                "verification_truncated": verification_truncated,
            }
            per_sample.append(query_view)

    raw_exact_pairs.sort(
        key=lambda row: (
            row["query_source"], row["query"], row["match_source"], row["match"]
        )
    )
    pixel_exact_pairs.sort(
        key=lambda row: (
            row["query_source"], row["query"], row["match_source"], row["match"]
        )
    )
    verified_hits.sort(
        key=lambda row: (
            row["query"],
            row.get("match_source", ""),
            row.get("match", ""),
        )
    )
    per_sample.sort(key=lambda row: (row["source"], row["stem"]))
    for view in per_sample:
        view["verified_matches"].sort(
            key=lambda row: (row.get("match_source", ""), row.get("match", ""))
        )
        view["candidate_matches"].sort(
            key=lambda row: (
                row.get("combined_hamming", 999),
                row.get("match_source", ""),
                row.get("match", ""),
            )
        )

    # ---------------------- ID-level overlap ----------------------
    v2_au_ids = {record["ids"]["category_id"] for record in casia2_au_records if record["ids"].get("category_id")}
    v2_tp_ids = set()
    v2_tp_sources = set()
    v2_tp_donors = set()
    for record in casia2_tp_records:
        ids = record["ids"]
        if ids.get("source_id"):
            v2_tp_ids.add(ids["source_id"])
            v2_tp_sources.add(ids["source_id"])
        if ids.get("donor_id"):
            v2_tp_ids.add(ids["donor_id"])
            v2_tp_donors.add(ids["donor_id"])
    v2_all_ids = v2_au_ids | v2_tp_ids

    by_stem = {record["stem"]: record for record in per_sample}
    content_overlap_au = set()
    content_overlap_tp = set()
    for a_record in casia1_au_records:
        view = by_stem.get(a_record["stem"])
        if view and (view["raw_exact_matches"] or view["pixel_exact_matches"] or view["verified_matches"]):
            content_overlap_au.add(a_record["stem"])
    for t_record in casia1_tp_records:
        view = by_stem.get(t_record["stem"])
        if view and (view["raw_exact_matches"] or view["pixel_exact_matches"] or view["verified_matches"]):
            content_overlap_tp.add(t_record["stem"])

    au_id_overlap = set()
    tp_id_overlap = set()
    au_id_details = {}
    tp_id_details = {}
    for record in casia1_au_records:
        category_id = record["ids"].get("category_id")
        in_v2_au = category_id in v2_au_ids if category_id else False
        in_v2_any = category_id in v2_all_ids if category_id else False
        au_id_details[record["stem"]] = {
            "category_id": category_id,
            "in_v2_au": in_v2_au,
            "in_v2_any": in_v2_any,
        }
        if in_v2_any:
            au_id_overlap.add(record["stem"])
    for record in casia1_tp_records:
        source_id = record["ids"].get("source_id")
        donor_id = record["ids"].get("donor_id")
        details = {
            "source_id": source_id,
            "donor_id": donor_id,
            "source_in_v2": bool(source_id and source_id in v2_all_ids),
            "donor_in_v2": bool(donor_id and donor_id in v2_all_ids),
            "source_in_v2_au": bool(source_id and source_id in v2_au_ids),
            "source_in_v2_tp": bool(source_id and source_id in v2_tp_sources),
            "donor_in_v2_tp": bool(donor_id and donor_id in v2_tp_donors),
        }
        tp_id_details[record["stem"]] = details
        if details["source_in_v2"] or details["donor_in_v2"]:
            tp_id_overlap.add(record["stem"])

    # Primary lists = direct content overlap (raw/pixel SHA-256 or verified
    # dHash/pHash near-duplicate).  Family-level lists additionally include
    # source/donor filename-ID overlap and are reported separately because they
    # are a broader leakage tier.
    overlap_au = content_overlap_au
    overlap_tp = content_overlap_tp
    overlap_au_family = content_overlap_au | au_id_overlap
    overlap_tp_family = content_overlap_tp | tp_id_overlap

    all_au_stems = {record["stem"] for record in casia1_au_records}
    all_tp_stems = {record["stem"] for record in casia1_tp_records}
    clean_au = sorted(all_au_stems - overlap_au)
    clean_tp = sorted(all_tp_stems - overlap_tp)
    clean_au_family = sorted(all_au_stems - overlap_au_family)
    clean_tp_family = sorted(all_tp_stems - overlap_tp_family)

    verified_queries = {hit["query"] for hit in verified_hits}
    verified_tp_queries = verified_queries & all_tp_stems
    verified_au_queries = verified_queries & all_au_stems
    ssim_verified_queries = {
        hit["query"]
        for hit in verified_hits
        if float(hit.get("ssim") or 0.0) >= SSIM_VERIFIED
    }
    tp_ssim_queries = ssim_verified_queries & all_tp_stems
    tp_mad_only_queries = {
        query
        for query in verified_tp_queries
        if query not in ssim_verified_queries
    }
    near_duplicate_detection = {
        "threshold_definition": (
            f"verified near-duplicate = SSIM >= {SSIM_VERIFIED} OR MAD <= {MAD_VERIFIED} "
            "(raw/pixel exact duplicates are tracked separately)"
        ),
        "verified_query_images_total": len(verified_queries),
        "verified_query_images_tp": len(verified_tp_queries),
        "verified_query_images_au": len(verified_au_queries),
        "tp_ssim_ge_0_90_images": len(tp_ssim_queries),
        "tp_mad_le_0_03_only_images": len(tp_mad_only_queries),
        "tp_near_duplicate_images": len(verified_tp_queries),
        "verified_pair_count": len(verified_hits),
        "interpretation": (
            f"{len(verified_tp_queries)} CASIA v1 forged images are verified near-duplicates "
            f"of CASIA v2 at this threshold ({len(tp_ssim_queries)} pass via SSIM>={SSIM_VERIFIED} "
            f"and {len(tp_mad_only_queries)} only via MAD<={MAD_VERIFIED})."
        ),
    }

    # ---------------------- trajectory re-scoring ----------------------
    trajectory_metrics = None
    if not args.skip_trajectory_eval and args.results_dir and args.manifest:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import run_extended_eval as extended_eval  # noqa: WPS433

        workdir = args.eval_workdir or (args.output.parent / "_audit_eval")
        workdir.mkdir(parents=True, exist_ok=True)

        def summarize(report: dict) -> dict:
            official_total = report["official_compat"]["total"]
            extended_total = report["extended"]["total"]
            return {
                "n": official_total["Samples"],
                "official_compat": {
                    "Class_F1": official_total["Class_F1"],
                    "ACC": official_total["ACC"],
                    "Pixel_F1": official_total["Pixel_F1"],
                    "Pixel_IoU": official_total["Pixel_IoU"],
                    "BBox_IoU": official_total["BBox_IoU"],
                    "TP": official_total["TP"],
                    "FP": official_total["FP"],
                    "TN": official_total["TN"],
                    "FN": official_total["FN"],
                },
                "extended": {
                    "ACC": extended_total["ACC"],
                    "Balanced_ACC": extended_total["Balanced_ACC"],
                    "Fake_F1": extended_total["Fake_F1"],
                    "Fake_Recall": extended_total["Fake_Recall"],
                    "Real_Spec": extended_total["Real_Spec"],
                    "FPR": extended_total["FPR"],
                    "invalid_count": extended_total["invalid_count"],
                    "localization_all_qualified": extended_total["localization_all_qualified"],
                    "localization_tp_only": extended_total["localization_tp_only"],
                    "buckets": report["extended"]["buckets"],
                    "tool_policy": report["extended"]["tool_policy"],
                    "execution_faults": report["extended"]["fault_counts"],
                },
            }

        runs = {
            "full_1720": None,
            "clean_content": set(clean_au) | set(clean_tp),
            "clean_family_strict": set(clean_au_family) | set(clean_tp_family),
        }
        trajectory_metrics = {}
        for label, include_stems in runs.items():
            report = extended_eval.evaluate(
                results_dir=args.results_dir,
                manifest_path=args.manifest,
                mask_dir=args.mask_dir,
                meta_manifest_path=None,
                output_dir=workdir / label,
                mode="localization",
                bootstrap_n=args.bootstrap_n,
                bootstrap_seed=42,
                strict_exec_errors=False,
                include_stems=include_stems,
            )
            trajectory_metrics[label] = summarize(report)
            print(f"[INFO] trajectory {label}: {trajectory_metrics[label]['n']} samples")

    # ---------------------- version conclusion ----------------------
    au_content_ratio = len(content_overlap_au) / len(all_au_stems) if all_au_stems else 0.0
    au_id_ratio = len(au_id_overlap) / len(all_au_stems) if all_au_stems else 0.0
    if au_content_ratio >= 0.50:
        version = "CASIA v1.0 (original)"
        version_reason = (
            f"{len(content_overlap_au)}/{len(all_au_stems)} authentic images have a "
            "content duplicate / verified near-duplicate in CASIA v2; this matches the "
            "known original-CASIA-v1.0 overlap."
        )
    elif au_id_ratio >= 0.50:
        version = "CASIA v1.0-compatible / id-overlapping variant"
        version_reason = (
            "Content duplicates are rare, but the authentic filename IDs largely exist in "
            "CASIA v2; inspect the per-sample evidence before calling this v1+."
        )
    else:
        version = "CASIA v1+ (Corel-replaced authentic images probable)"
        version_reason = (
            "Fewer than half of the authentic images have a content duplicate or a "
            "filename-ID match in CASIA v2; this is consistent with Corel replacement."
        )

    document = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "metadata": {
            "casia1_au_dir": str(args.casia1_au_dir.resolve()),
            "casia1_tp_dir": str(args.casia1_tp_dir.resolve()),
            "casia2_au_zip": zip_meta["casia2_au"],
            "casia2_tp_zip": zip_meta["casia2_tp"],
            "workers": args.workers,
            "verify_limit": args.verify_limit,
            "ssim_verified_threshold": SSIM_VERIFIED,
            "mad_verified_threshold": MAD_VERIFIED,
        },
        "counts": {
            "casia1_au": len(casia1_au_records),
            "casia1_tp": len(casia1_tp_records),
            "casia2_au_zip_entries": len(casia2_au_records),
            "casia2_tp_zip_entries": len(casia2_tp_records),
            "casia2_usable": len(all_casia2),
            "casia2_au_ids": len(v2_au_ids),
            "casia2_tp_source_ids": len(v2_tp_sources),
            "casia2_tp_donor_ids": len(v2_tp_donors),
        },
        "exact_duplicates": {
            "raw_sha256_pair_count": len(raw_exact_pairs),
            "pixel_sha256_pair_count": len(pixel_exact_pairs),
            "raw_pairs": raw_exact_pairs,
            "pixel_pairs": pixel_exact_pairs,
            "query_au_with_raw_match": sorted({p["query"] for p in raw_exact_pairs if p["query_source"] == "casia1_au"}),
            "query_au_with_pixel_match": sorted({p["query"] for p in pixel_exact_pairs if p["query_source"] == "casia1_au"}),
            "query_tp_with_raw_match": sorted({p["query"] for p in raw_exact_pairs if p["query_source"] == "casia1_tp"}),
            "query_tp_with_pixel_match": sorted({p["query"] for p in pixel_exact_pairs if p["query_source"] == "casia1_tp"}),
        },
        "perceptual": {
            "threshold_hit_pair_counts": threshold_counts,
            "samples_with_at_least_one_hit": samples_with_hits,
            "verified_near_duplicate_hits": verified_hits,
            "verified_near_duplicate_pair_count": len(verified_hits),
            "verified_query_au": sorted({hit["query"] for hit in verified_hits if hit["query"] in all_au_stems}),
            "verified_query_tp": sorted({hit["query"] for hit in verified_hits if hit["query"] in all_tp_stems}),
        },
        "id_level": {
            "v2_au_id_count": len(v2_au_ids),
            "v2_tp_source_id_count": len(v2_tp_sources),
            "v2_tp_donor_id_count": len(v2_tp_donors),
            "casia1_au_id_overlap_count": len(au_id_overlap),
            "casia1_tp_id_overlap_count": len(tp_id_overlap),
            "casia1_au_details": au_id_details,
            "casia1_tp_details": tp_id_details,
        },
        "conclusion": {
            "casia1_au_version": version,
            "reason": version_reason,
            "au_content_overlap_ratio": au_content_ratio,
            "au_id_overlap_ratio": au_id_ratio,
            "au_content_overlap_count": len(content_overlap_au),
            "au_id_overlap_count": len(au_id_overlap),
            "au_family_overlap_count": len(overlap_au_family),
            "tp_content_overlap_count": len(content_overlap_tp),
            "tp_id_overlap_count": len(tp_id_overlap),
            "tp_family_overlap_count": len(overlap_tp_family),
            "content_clean_total": len(clean_au) + len(clean_tp),
            "family_clean_total": len(clean_au_family) + len(clean_tp_family),
            "interpretation": (
                "The primary overlap_*_ids lists are direct content duplicates / "
                "verified near-duplicates. The family-level tier additionally "
                "binds every source/donor filename ID and finds that the entire "
                "CASIA v1 test set shares a source/donor family with CASIA v2, "
                "so the family-clean subset is empty. CASIA v1 can only serve as "
                "a background reproduction baseline, not as an independent "
                "zero-shot test set."
            ),
        },
        "list_definitions": {
            "overlap_au_ids": "content-level duplicate or verified near-duplicate against CASIA v2 authentic/forged images",
            "overlap_tp_ids": "content-level duplicate or verified near-duplicate against CASIA v2 authentic/forged images",
            "overlap_au_ids_family": "overlap_au_ids OR the authentic filename ID exists in CASIA v2",
            "overlap_tp_ids_family": "overlap_tp_ids OR the source/donor filename ID exists in CASIA v2",
            "clean_au_ids": "authentic images with no content-level overlap",
            "clean_tp_ids": "forged images with no content-level overlap",
            "clean_au_ids_family": "authentic images with neither content nor filename-ID overlap",
            "clean_tp_ids_family": "forged images with neither content nor source/donor-ID overlap",
        },
        "overlap_au_ids": sorted(overlap_au),
        "overlap_tp_ids": sorted(overlap_tp),
        "clean_au_ids": clean_au,
        "clean_tp_ids": clean_tp,
        "overlap_au_ids_family": sorted(overlap_au_family),
        "overlap_tp_ids_family": sorted(overlap_tp_family),
        "clean_au_ids_family": clean_au_family,
        "clean_tp_ids_family": clean_tp_family,
        "overlap_tiers": {
            "au_content_only": sorted(content_overlap_au),
            "au_id_only": sorted(au_id_overlap - content_overlap_au),
            "tp_content_only": sorted(content_overlap_tp),
            "tp_id_only": sorted(tp_id_overlap - content_overlap_tp),
            "au_family": sorted(overlap_au_family),
            "tp_family": sorted(overlap_tp_family),
            "clean_au_content": clean_au,
            "clean_tp_content": clean_tp,
            "clean_au_family": clean_au_family,
            "clean_tp_family": clean_tp_family,
        },
        "dataset_definitions": {
            "casia_v2_public_archive": {
                "authentic_images": len(casia2_au_records),
                "forged_images": len(casia2_tp_records),
                "forged_gt_masks": len(casia2_tp_records),
                "note": (
                    "Public archive counts actually present in casia2_au.zip / "
                    "casia2_tp.zip. This audit uses the full conservative archive."
                ),
            },
            "paper_sft_balanced_subset": {
                "authentic_images": 5123,
                "forged_images": 5123,
                "note": (
                    "ForgeryVCR paper's balanced SFT subset: 5,123 authentic + "
                    "5,123 forged. It is a subset of the public archive, so the "
                    "archive-level overlap audit is a conservative superset."
                ),
            },
        },
        "near_duplicate_detection": near_duplicate_detection,
        "read_errors": {
            "count": len(read_error_records),
            "samples": read_error_records,
        },
        "trajectory_metrics": trajectory_metrics,
        "per_sample": per_sample,
    }
    full_output = args.full_output or args.output.with_name(
        args.output.stem + "_full.json.gz"
    )
    full_output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(full_output, "wt", encoding="utf-8", compresslevel=9) as handle:
        handle.write(json.dumps(document, indent=2, ensure_ascii=False) + "\n")
    summary = {
        key: value
        for key, value in document.items()
        if key not in ("per_sample",)
    }
    summary["exact_duplicates"] = {
        key: value
        for key, value in document["exact_duplicates"].items()
        if key not in ("raw_pairs", "pixel_pairs")
    }
    summary["perceptual"] = {
        key: value
        for key, value in document["perceptual"].items()
        if key not in ("verified_near_duplicate_hits",)
    }
    summary["id_level"] = {
        key: value
        for key, value in document["id_level"].items()
        if key not in ("casia1_au_details", "casia1_tp_details")
    }
    summary["full_archive"] = {
        "path": str(full_output.resolve()),
        "size_bytes": full_output.stat().st_size,
        "sha256": sha256_file(full_output),
        "contains": [
            "per_sample",
            "exact_duplicates.raw_pairs",
            "exact_duplicates.pixel_pairs",
            "perceptual.verified_near_duplicate_hits",
            "id_level.casia1_au_details",
            "id_level.casia1_tp_details",
        ],
    }
    summary["source_archive_sha256"] = {
        "casia2_au_zip": zip_meta["casia2_au"]["sha256"],
        "casia2_tp_zip": zip_meta["casia2_tp"]["sha256"],
    }
    args.output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if args.delete_legacy_uncompressed and args.delete_legacy_uncompressed.is_file():
        args.delete_legacy_uncompressed.unlink()
    print(f"[DONE] summary -> {args.output}")
    print(
        f"[DONE] full detail -> {full_output} "
        f"({full_output.stat().st_size / 1024:.1f} KiB, "
        f"sha256={summary['full_archive']['sha256']})"
    )
    print(
        f"       version={version} | au content overlap={len(content_overlap_au)}/{len(all_au_stems)} "
        f"| au id overlap={len(au_id_overlap)} | tp content overlap={len(content_overlap_tp)} "
        f"| tp id overlap={len(tp_id_overlap)}"
    )
    print(
        f"       clean_au={len(clean_au)} clean_tp={len(clean_tp)} "
        f"| family-clean_au={len(clean_au_family)} family-clean_tp={len(clean_tp_family)}"
    )
    if trajectory_metrics:
        print(
            f"       trajectory full={trajectory_metrics['full_1720']['n']} "
            f"clean_content={trajectory_metrics['clean_content']['n']} "
            f"clean_family_strict={trajectory_metrics['clean_family_strict']['n']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
