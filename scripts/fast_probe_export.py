#!/usr/bin/env python3
"""Export the Stage 1 subsets used by both models."""
import argparse
import io
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from adapt_external_datasets import DatasetExporter, audit_mask, korus_binarize, pixel_sha256

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "datasets/fast_probe"
POOL = REPO.parent / "fv_temp_pool"
SEED = 2026
OPENSDID_REVISION = "7e233eaf98fcfee4c74c788f0e34d06feb7ad0df"


def edit_category(instruction):
    text = instruction.lower()
    rules = (
        ("Remove", r"^\s*(remove|erase|delete|take (?:away|out)|get rid of)\b"),
        ("Replace", r"^\s*(replace|swap|substitute)\b|\b(?:to|into) (?:a|an)\b"),
        ("Add", r"^\s*(add|put|insert|place|include)\b"),
        ("Attribute", r"^\s*(change|make|turn|give|color|paint|brighten|darken)\b"),
    )
    for category, pattern in rules:
        if re.search(pattern, text):
            return category
    return "Other"


def existing_subset(name):
    source = REPO / "datasets/test_suites/phase1" / name
    out = ROOT / name
    records = list(map(json.loads, (source / "meta_manifest.jsonl").open()))
    rng = random.Random(SEED)
    if name == "magicbrush_turn1":
        pairs = defaultdict(dict)
        for record in records:
            assert record["turn_index"] == 1
            pairs[record["source_group_id"]][record["label"]] = record
        buckets = defaultdict(list)
        for key, pair in sorted(pairs.items()):
            assert set(pair) == {"real", "fake"}
            fake = pair["fake"]
            if not fake["mask_audit"]["at_832_foreground_pixels"]:
                continue
            category = edit_category(fake["instruction"] or "")
            buckets[category].append(key)
        reserved = []
        for category in ("Add", "Replace", "Remove", "Attribute"):
            reserved.extend(rng.sample(buckets[category], min(10, len(buckets[category]))))
        pool = sorted({k for values in buckets.values() for k in values} - set(reserved))
        chosen = reserved + rng.sample(pool, 100 - len(reserved))
        selected = [r for key in chosen for r in pairs[key].values()]
        for record in selected:
            record["edit_category"] = edit_category(record["instruction"] or "")
    else:
        selected = []
        for label in ("real", "fake"):
            images = {}
            for record in sorted(records, key=lambda r: r["sample_id"]):
                if record["label"] == label:
                    images.setdefault(record["native_pixel_sha256"], record)
            subset = rng.sample(list(images.values()), 100)
            for record in subset:
                sample = record["sample_id"]
                record["source_group_id"] = sample.split("_sub_")[0] if label == "real" else sample
            selected.extend(subset)

    manifest = {r["images"][0]: r for r in json.loads((source / "832x/eval_dataset.json").read_text())}
    for record in selected:
        for key in ("image", "gt_mask_path", "native_path", "native_gt_mask_path"):
            if record.get(key):
                old = Path(record[key])
                new = out / old.relative_to(source)
                new.parent.mkdir(parents=True, exist_ok=True)
                if not new.exists():
                    os.link(old, new)
                record[key] = str(new)
    assert len({r["native_pixel_sha256"] for r in selected}) == 200
    listings = defaultdict(list)
    for record in selected:
        image = Path(record["image"])
        line = image.name
        if record["gt_mask_path"]:
            line += "," + Path(record["gt_mask_path"]).name
        listings[image.parent].append(line)
    for folder, lines in listings.items():
        (folder / f"{folder.name}.txt").write_text("\n".join(lines) + "\n")
    (out / "832x/eval_dataset.json").write_text(json.dumps([manifest[r["exported_path"]] for r in selected]))
    (out / "meta_manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in selected))
    if name == "magicbrush_turn1":
        update_magicbrush_masks()
    print(Counter((r["label"], r.get("edit_category")) for r in selected), flush=True)
    (out / ".suite_complete.json").write_text(json.dumps({"samples": len(selected), "seed": SEED}))


def open_bytes(data):
    with Image.open(io.BytesIO(data)) as image:
        return image.copy()


def update_magicbrush_masks():
    import pyarrow.parquet as parquet

    suite = ROOT / "magicbrush_turn1"
    meta_file = suite / "meta_manifest.jsonl"
    manifest_file = suite / "832x/eval_dataset.json"
    records = list(map(json.loads, meta_file.read_text().splitlines()))
    manifest = json.loads(manifest_file.read_text())
    entries = {r["images"][0]: r for r in manifest}
    wanted = defaultdict(dict)
    for r in records:
        if r["is_tampered"]:
            wanted[r["parquet_file"]][r["original_id"]] = r
    updated = 0
    for filename, ids in sorted(wanted.items()):
        shard = parquet.ParquetFile(POOL / "magicbrush/data" / filename)
        for group in range(shard.num_row_groups):
            keys = shard.read_row_group(group, columns=["img_id", "turn_index"]).to_pylist()
            selection = [i for i, r in enumerate(keys) if r["img_id"] in ids and r["turn_index"] == 1]
            if not selection:
                continue
            masks = shard.read_row_group(group, columns=["mask_img"]).take(selection).to_pylist()
            for i, row in zip(selection, masks):
                record = ids[keys[i]["img_id"]]
                image = open_bytes(row["mask_img"]["bytes"])
                assert image.mode == "RGBA" and image.getchannel("A").getextrema() == (0, 255)
                alpha = image.getchannel("A").point(lambda v: 255 if v < 128 else 0)
                stats = audit_mask(alpha)
                assert stats["at_832_foreground_pixels"] > 0, record["sample_id"]
                for key, mask_key in (("gt_mask_path", "at_832_foreground_mask"),
                                      ("native_gt_mask_path", "native_foreground_mask")):
                    path = Path(record[key])
                    temporary = path.with_suffix(".tmp")
                    Image.fromarray(stats.pop(mask_key).astype(np.uint8) * 255).save(temporary, format="PNG")
                    temporary.replace(path)
                record["mask_audit"] = stats
                record["diag_bboxes_832"] = stats["at_832_diagnostic_bboxes"]
                record["native_diag_bboxes"] = stats["native_diagnostic_bboxes"]
                record["bbox_objects"] = {"bbox": stats["at_832_official_bboxes"]}
                entries[record["exported_path"]]["bbox_objects"] = record["bbox_objects"]
                record["mask_encoding"] = "transparent_rgba_edit_region"
                updated += 1
    assert updated == 100
    meta_file.write_text("".join(json.dumps(r) + "\n" for r in records))
    manifest_file.write_text(json.dumps(manifest))
    print(f"Updated {updated} MagicBrush masks from alpha", flush=True)


def finalize(exporter):
    exporter.finalize()
    if not exporter.prompt_map:
        (exporter.out_root / "prompt_map.json").unlink()


def add(exporter, image, raw, reference, group, label, mask=None, extra=None, **kwargs):
    if mask is not None:
        assert mask.size == image.size, (reference, image.size, mask.size)
    return exporter.add_sample(
        image=image, native_bytes_data=raw, label=label, sample_id=Path(reference).stem,
        original_path=reference, source_group_id=group, mask=mask, extra=extra, **kwargs,
    )


def autosplice():
    name = "autosplice_q75"
    exporter = DatasetExporter(name, ROOT / name)
    path = REPO / "datasets/ext/autosplice/AutoSplice"
    candidates = defaultdict(list)
    for fake in sorted((path / "Forged_JPEG75").glob("*.jpg")):
        key = fake.stem.split("_")[0]
        real = path / "Authentic" / f"{key}.jpg"
        mask = path / "Mask" / f"{key}_mask.png"
        if real.is_file() and mask.is_file():
            candidates[key].append((real, fake, mask))
    rng = random.Random(SEED)
    keys = sorted(candidates)
    rng.shuffle(keys)
    for key in keys:
        variants = candidates[key]
        rng.shuffle(variants)
        for real_path, fake_path, mask_path in variants:
            real_raw, fake_raw = real_path.read_bytes(), fake_path.read_bytes()
            with Image.open(io.BytesIO(real_raw)) as original, Image.open(io.BytesIO(fake_raw)) as forged:
                if original.quantization != forged.quantization:
                    continue
                real, fake = original.copy(), forged.copy()
            mask = open_bytes(mask_path.read_bytes())
            if real.size != fake.size or fake.size != mask.size:
                continue
            if not np.any(np.asarray(mask.convert("L")) > 127):
                continue
            add(exporter, real, real_raw, str(real_path), key, "real")
            add(exporter, fake, fake_raw, str(fake_path), key, "fake", mask)
            break
        if len(exporter.manifest) == 200:
            break
    assert len(exporter.manifest) == 200
    finalize(exporter)


def osn():
    exporter = DatasetExporter("osn_dso", ROOT / "osn_dso", require_masks=False)
    source = REPO / "datasets/ext/osn/ImageForgeriesOSN_Dataset"
    cv2.setNumThreads(1)
    clean_paths = sorted((source / "DSO").glob("*.png"))
    assert len(clean_paths) == 100
    side = (256, 256)
    window = cv2.createHanningWindow(side, cv2.CV_32F)
    for path in clean_paths:
        mask_path = source / "DSO_GT" / f"{path.stem}_gt.png"
        mask = open_bytes(mask_path.read_bytes()).convert("L")
        raw = path.read_bytes()
        clean = open_bytes(raw)
        add(exporter, clean, raw, str(path), path.stem, "fake", mask,
            {"osn_platform": "Clean", "osn_location_eligible": True})
        clean_gray = np.float32(clean.convert("L").resize(side, Image.Resampling.BILINEAR))
        for platform in ("Wechat", "Weibo"):
            platform_path = source / f"DSO_{platform}" / f"{path.stem}.jpg"
            platform_raw = platform_path.read_bytes()
            image = open_bytes(platform_raw)
            oriented = ImageOps.exif_transpose(image)
            relative_aspect = (oriented.width / oriented.height) / (clean.width / clean.height)
            gray = np.float32(oriented.convert("L").resize(side, Image.Resampling.BILINEAR))
            shift, response = cv2.phaseCorrelate(clean_gray, gray, window)
            correlation = float(np.corrcoef(clean_gray.ravel(), gray.ravel())[0, 1])
            eligible = (
                image.getexif().get(274, 1) == 1 and abs(relative_aspect - 1) <= 0.015
                and max(map(abs, shift)) <= 1.5 and response >= 0.25 and correlation >= 0.85
            )
            add(exporter, image, platform_raw, str(platform_path), path.stem, "fake",
                mask.resize(image.size, Image.Resampling.NEAREST) if eligible else None,
                {"osn_platform": platform, "osn_location_eligible": eligible,
                 "relative_aspect": relative_aspect, "phase_shift_256": shift,
                 "phase_response": response, "thumbnail_correlation": correlation})
    print(Counter((r["osn_platform"], r["osn_location_eligible"]) for r in exporter.meta_records), flush=True)
    finalize(exporter)


def opensdid():
    import pyarrow.parquet as parquet

    exporter = DatasetExporter("opensdid_partial", ROOT / "opensdid_partial")
    files = {
        "sdxl": POOL / "opensdid/sdxl/data/sdxl-00006-of-00009.parquet",
        "sd3": POOL / "opensdid_fast/sd3/data/sd3-00007-of-00010.parquet",
        "flux": POOL / "opensdid_fast/flux/data/flux-00005-of-00007.parquet",
    }
    rng = random.Random(SEED)
    ids, pixels = set(), set()
    for generator, path in files.items():
        shard = parquet.ParquetFile(path)
        keys = shard.read(columns=["key", "label"]).to_pylist()
        for label, expected in (("real", 0), ("fake", 1)):
            prefix = f"partial/{generator}/{label}/"
            candidates = [i for i, row in enumerate(keys) if row["key"].startswith(prefix)]
            rng.shuffle(candidates)
            selected = set(candidates[:90])
            data = {}
            offset = 0
            for group in range(shard.num_row_groups):
                size = shard.metadata.row_group(group).num_rows
                wanted = sorted(i - offset for i in selected if offset <= i < offset + size)
                if wanted:
                    table = shard.read_row_group(group, columns=["image", "mask"])
                    data.update(zip((i + offset for i in wanted), table.take(wanted).to_pylist()))
                offset += size
            n = 0
            for i in candidates[:90]:
                key = keys[i]["key"]
                assert keys[i]["label"] == expected
                stem = Path(key).stem
                raw = data[i]["image"]["bytes"]
                image = open_bytes(raw)
                digest = pixel_sha256(image)
                if stem in ids or digest in pixels:
                    continue
                payload = data[i]["mask"]
                assert (payload is not None) == bool(expected)
                mask = open_bytes(payload["bytes"]).convert("L") if payload is not None else None
                if mask is not None:
                    if mask.size != image.size:
                        mask = mask.resize(image.size, Image.Resampling.NEAREST)
                    if not np.any(np.asarray(mask) > 127):
                        continue
                add(exporter, image, raw, key, stem, label, mask,
                    {"generator": generator, "key": key, "shard": path.name, "revision": OPENSDID_REVISION})
                ids.add(stem)
                pixels.add(digest)
                n += 1
                if n == 50:
                    break
            assert n == 50, (generator, label, n)
            print(generator, label, n, flush=True)
    finalize(exporter)


def korus():
    exporter = DatasetExporter("korus", ROOT / "korus")
    source = POOL / "korus_fast/data-images"
    cameras = sorted(path for path in source.iterdir() if path.is_dir())
    assert len(cameras) == 4
    for camera in cameras:
        files = {
            role: {path.stem.lower(): path for path in (camera / role).iterdir()}
            for role in ("pristine", "tampered-realistic", "ground-truth")
        }
        keys = set.intersection(*(set(paths) for paths in files.values()))
        assert len(keys) == 25 and all(len(paths) == 25 for paths in files.values()), camera
        for key in sorted(keys):
            group = f"{camera.name}/{key}"
            mask = open_bytes(files["ground-truth"][key].read_bytes())
            for role, label in (("pristine", "real"), ("tampered-realistic", "fake")):
                path = files[role][key]
                raw = path.read_bytes()
                image = open_bytes(raw)
                assert image.size == (1920, 1080)
                add(exporter, image, raw, str(path), group, label,
                    mask if label == "fake" else None, {"camera": camera.name},
                    mask_binarizer=korus_binarize)
    assert len({r["native_pixel_sha256"] for r in exporter.meta_records}) == 200
    finalize(exporter)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("columbia", "magicbrush_turn1", "autosplice_q75", "osn_dso", "korus", "opensdid_partial"))
    parser.add_argument("--refresh-magicbrush-masks", action="store_true")
    args = parser.parse_args()
    if args.refresh_magicbrush_masks:
        assert args.suite == "magicbrush_turn1"
        update_magicbrush_masks()
        return
    if (ROOT / args.suite / ".suite_complete.json").exists():
        return
    if args.suite in ("columbia", "magicbrush_turn1"):
        existing_subset(args.suite)
    else:
        {"autosplice_q75": autosplice, "osn_dso": osn,
         "korus": korus, "opensdid_partial": opensdid}[args.suite]()


if __name__ == "__main__":
    main()
