#!/usr/bin/env python3
"""Fetch just the selected Korus ZIP entries, preserving their original bytes."""
import argparse
import concurrent.futures
import binascii
import os
import random
import struct
import subprocess
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path

DRIVE = (
    "https://drive.usercontent.google.com/download"
    "?id=0B73Fq3C_nT4aOThud0NYWUR2MTQ&export=download&confirm=t"
    "&resourcekey=0-14TpTg0TVaThNm_ubyDSiQ"
)
AUTHOR = "https://pkorus.pl/downloads/dataset-realistic-tampering/realistic-tampering-dataset.zip"
END = 1697070982
TAIL = 1696900000
SEED = 2026


def fetch(start, end, url=AUTHOR):
    response = subprocess.check_output([
        "curl", "--fail", "--silent", "--show-error", "--location", "--retry", "1",
        "--connect-timeout", "12", "--max-time", "240", "--range", f"{start}-{end - 1}",
        "--max-filesize", str(end - start), "--write-out", "\n%{response_code}",
        url,
    ])
    data, status = response.rsplit(b"\n", 1)
    if status != b"206" or len(data) != end - start:
        raise RuntimeError(f"Unexpected response for ZIP range {start}:{end}")
    return data


def select(source):
    roles = defaultdict(dict)
    for info in source.infolist():
        path = Path(info.filename)
        role = path.parent.name
        if info.is_dir() or role not in {"ground-truth", "tampered-realistic", "pristine"}:
            continue
        roles[(path.parent.parent.name, path.stem.lower())][role] = info
    by_camera = defaultdict(list)
    for (camera, stem), entries in sorted(roles.items()):
        if len(entries) == 3:
            by_camera[camera].append((stem, entries))
    assert len(by_camera) == 4
    rng = random.Random(SEED)
    return [info for camera in sorted(by_camera) for _, entries in rng.sample(by_camera[camera], 25)
            for info in entries.values()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sparse = args.out / "index.zip"
    tail = fetch(TAIL, END)
    with sparse.open("wb") as handle:
        handle.seek(TAIL)
        handle.write(tail)
    with zipfile.ZipFile(sparse) as source:
        selected = select(source)
        next_headers = {a.header_offset: b.header_offset for a, b in zip(source.infolist(), source.infolist()[1:])}

    def fetch_entry(info, mirror):
        out = args.out / info.filename
        if out.exists() and out.stat().st_size == info.file_size:
            return
        start = info.header_offset
        drive_url = f"{DRIVE}&range_start={start}"
        url, fallback = (drive_url, AUTHOR) if mirror else (AUTHOR, drive_url)
        try:
            data = fetch(start, next_headers[start], url)
        except (subprocess.CalledProcessError, RuntimeError):
            data = fetch(start, next_headers[start], fallback)
        assert data[:4] == b"PK\x03\x04", info.filename
        name_length, extra_length = struct.unpack_from("<HH", data, 26)
        data_start = 30 + name_length + extra_length
        compressed = data[data_start:data_start + info.compress_size]
        assert info.compress_type in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED)
        decoded = zlib.decompress(compressed, -15) if info.compress_type == zipfile.ZIP_DEFLATED else compressed
        assert len(decoded) == info.file_size and binascii.crc32(decoded) == info.CRC, info.filename
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".part")
        tmp.write_bytes(decoded)
        os.replace(tmp, out)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(fetch_entry, info, index % 2) for index, info in enumerate(selected)]
        failures = 0
        for i, job in enumerate(concurrent.futures.as_completed(jobs), 1):
            try:
                job.result()
            except Exception as exc:
                failures += 1
                print(exc, flush=True)
            if i % 15 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
        if failures:
            raise SystemExit(f"{failures} ZIP entries failed. Rerun to fetch the missing entries.")


if __name__ == "__main__":
    main()
