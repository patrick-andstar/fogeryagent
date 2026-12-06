#!/usr/bin/env python3
"""Phase 0 cross-format / cross-resolution smoke + fault-injection benchmark.

Builds a 29-image localisation suite (11 real + 18 fake) plus a 6-image
full-image AIGC classification suite in
``/root/autodl-tmp/ForgeryVCR/datasets/test_suites/smoke_phase0*``, runs the
real three-stage pipeline (tool maps -> agent -> SAM2 -> extended evaluator),
and asserts six branches:

1. normal TP / FN / FP / TN and globally unique stems (real run confusion plus
   a controlled 4-row branch test);
2. two source files with identical basenames do not collide in tool maps or
   predicted masks;
3. a <0.05% GT mask is recorded as dropped by the official filter and kept by
   the no-opening diagnostic path;
4. full-image AIGC (``cls_only`` + SAM2 disabled) runs cleanly and reports
   localisation as ``N/A``;
5. a deliberately missing SAM2 mask is counted as ``missing_sam2_mask_file``
   and blocks scoring (exit 2, B1) instead of silently scoring zero / IoU 1.0;
6. a deliberately missing tool map is caught by ``scripts/check_setup.py``.

All timings, peak VRAM, and per-image disk breakdowns are measured, not
estimated.  Temporary image trees are cleaned after the evidence snapshot is
copied to ``results/phase0``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

import adapt_external_datasets as adapt  # noqa: E402

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def disk_snapshot(path: str = "/root/autodl-tmp") -> dict:
    usage = shutil.disk_usage(path)
    return {
        "path": path,
        "used_bytes": usage.used,
        "free_bytes": usage.free,
        "used_gib": round(usage.used / (1024 ** 3), 3),
        "free_gib": round(usage.free / (1024 ** 3), 3),
    }


def directory_size(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for entry in path.rglob("*"):
        if entry.is_file():
            try:
                total += entry.stat().st_size
            except OSError:
                pass
    return total


def load_listing(path: Path) -> list[tuple[Path, Path]]:
    pairs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        forged, mask = [part.strip() for part in line.split(",", 1)]
        pairs.append((path.parent / forged, path.parent / mask))
    return pairs


def save_in_format(image: Image.Image, path: Path, quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        image.convert("RGB").save(path, quality=quality, subsampling=2)
    elif suffix in (".tif", ".tiff"):
        image.convert("RGB").save(path, compression="tiff_deflate")
    else:
        image.save(path)


def resize_pair(image: Image.Image, mask: Image.Image, size: tuple[int, int]) -> tuple[Image.Image, Image.Image]:
    return (
        image.convert("RGB").resize(size, resample=Image.Resampling.LANCZOS),
        mask.convert("L").resize(size, resample=Image.Resampling.NEAREST),
    )


def choose_spaced(paths: list, count: int) -> list:
    if count >= len(paths):
        return paths[:count]
    step = len(paths) / count
    return [paths[int(index * step)] for index in range(count)]


def source_group_from_stem(stem: str, prefix: str) -> str:
    matches = re.findall(r"([A-Za-z]{3,4})(\d{3,5})", stem)
    if len(matches) >= 2:
        source = matches[-2]
        return f"{prefix}:{source[0].lower()}:{int(source[1])}"
    if matches:
        return f"{prefix}:{matches[0][0].lower()}:{int(matches[0][1])}"
    return f"{prefix}:{stem}"


def build_main_suite(repo: Path, work_root: Path) -> dict:
    if work_root.exists():
        shutil.rmtree(work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    raw_root = work_root / "raw"
    raw_root.mkdir(parents=True, exist_ok=True)

    au_dir = repo / "datasets" / "raw" / "test" / "casia1_au"
    tp_dir = repo / "datasets" / "raw" / "test" / "casia1_tp"
    au_paths = sorted(
        path for path in au_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
    )
    tp_pairs = load_listing(tp_dir / "casia1_tp.txt")
    if len(au_paths) < 12 or len(tp_pairs) < 20:
        raise RuntimeError(
            f"not enough CASIA raw images: au={len(au_paths)} tp={len(tp_pairs)}"
        )
    # Different source images for each spec; avoid re-using the same underlying
    # source too often inside the smoke set.
    au_choices = choose_spaced(au_paths, 12)
    tp_choices = choose_spaced(tp_pairs, 20)

    exporter = adapt.DatasetExporter(
        dataset="smoke_phase0",
        out_root=work_root,
        prompt_seed=42,
        prompt_trial_seed=42,
    )

    real_specs = [
        ("jpg", (1920, 1080)),
        ("png", (640, 480)),
        ("jpg", (320, 240)),
        ("tif", (1024, 768)),
        ("png", (832, 832)),
        ("jpg", (512, 512)),
        ("png", (384, 256)),
        ("jpg", (800, 600)),
        ("png", (256, 256)),
        ("tif", (960, 540)),
    ]
    for index, (extension, size) in enumerate(real_specs):
        source_path = au_choices[index]
        source = Image.open(source_path).convert("RGB")
        resized = source.resize(size, resample=Image.Resampling.LANCZOS)
        raw_path = raw_root / "real" / f"au_{index:02d}.{extension}"
        save_in_format(resized, raw_path)
        record = exporter.add_sample(
            image=resized,
            label="real",
            sample_id=f"au-{index:02d}-{extension}-{size[0]}x{size[1]}",
            source_group_id=source_group_from_stem(source_path.stem, "casia-au"),
            original_path=str(raw_path),
            native_format=extension.upper().replace("JPG", "JPEG"),
            native_bytes=raw_path.stat().st_size,
            extra={"smoke_role": "real", "native_size": list(size)},
        )
        record["export_spec"] = {"extension": extension, "size": list(size)}

    # Duplicate-basename pair: different content, same final basename `dup.png`.
    dup_real_source = au_choices[10]
    dup_fake_source, dup_fake_mask = tp_choices[0]
    dup_real = Image.open(dup_real_source).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    dup_real_raw = raw_root / "dup" / "real" / "dup.png"
    save_in_format(dup_real, dup_real_raw)
    exporter.add_sample(
        image=dup_real,
        label="real",
        sample_id="dup-real",
        source_group_id="dup-real-group",
        original_path=str(dup_real_raw),
        native_format="PNG",
        native_bytes=dup_real_raw.stat().st_size,
        extra={"smoke_role": "duplicate_basename_real"},
    )
    dup_fake = Image.open(dup_fake_source).convert("RGB")
    dup_fake_mask_img = Image.open(dup_fake_mask).convert("L")
    dup_fake, dup_fake_mask_img = resize_pair(dup_fake, dup_fake_mask_img, (832, 832))
    dup_fake_raw = raw_root / "dup" / "fake" / "dup.png"
    save_in_format(dup_fake, dup_fake_raw)
    exporter.add_sample(
        image=dup_fake,
        label="fake",
        sample_id="dup-fake",
        source_group_id="dup-fake-group",
        original_path=str(dup_fake_raw),
        mask=dup_fake_mask_img,
        native_format="PNG",
        native_bytes=dup_fake_raw.stat().st_size,
        extra={"smoke_role": "duplicate_basename_fake"},
    )

    fake_specs = [
        ("png", (832, 832)),
        ("png", (832, 832)),
        ("png", (832, 832)),
        ("png", (832, 832)),
        ("png", (832, 832)),
        ("png", (832, 832)),
        ("jpg", (1920, 1080)),
        ("jpg", (1920, 1080)),
        ("jpg", (1920, 1080)),
        ("jpg", (1920, 1080)),
        ("jpg", (320, 240)),
        ("jpg", (320, 240)),
        ("jpg", (320, 240)),
        ("jpg", (320, 240)),
        ("tif", (1024, 768)),
        ("tif", (1024, 768)),
        ("png", (832, 832)),  # tiny-mask slot, handled below
    ]
    fake_index = 1  # tp_choices[0] used by the duplicate pair
    tiny_record = None
    for index, (extension, size) in enumerate(fake_specs):
        forged_path, mask_path = tp_choices[fake_index]
        fake_index += 1
        image = Image.open(forged_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        if index == len(fake_specs) - 1:
            # <0.05% GT mask: 3x3 pixels at 832x832 = 0.0013%.
            image, mask = resize_pair(image, mask, (832, 832))
            array = np.asarray(mask).copy()
            array[:] = 0
            array[414:417, 414:417] = 255
            mask = Image.fromarray(array)
            image_array = np.asarray(image).copy()
            image_array[414:417, 414:417] = 255
            image = Image.fromarray(image_array)
            raw_path = raw_root / "fake" / f"tp_{index:02d}_tiny.{extension}"
            save_in_format(image, raw_path)
            tiny_record = exporter.add_sample(
                image=image,
                label="fake",
                sample_id="tp-tiny-mask-832",
                source_group_id=source_group_from_stem(forged_path.stem, "casia-tp"),
                original_path=str(raw_path),
                mask=mask,
                native_format=extension.upper().replace("JPG", "JPEG"),
                native_bytes=raw_path.stat().st_size,
                extra={"smoke_role": "tiny_gt_mask"},
            )
            continue
        image, mask = resize_pair(image, mask, size)
        raw_path = raw_root / "fake" / f"tp_{index:02d}.{extension}"
        save_in_format(image, raw_path)
        exporter.add_sample(
            image=image,
            label="fake",
            sample_id=f"tp-{index:02d}-{extension}-{size[0]}x{size[1]}",
            source_group_id=source_group_from_stem(forged_path.stem, "casia-tp"),
            original_path=str(raw_path),
            mask=mask,
            native_format=extension.upper().replace("JPG", "JPEG"),
            native_bytes=raw_path.stat().st_size,
            extra={"smoke_role": "fake", "native_size": list(size)},
        )

    summary = exporter.finalize()
    design = {
        "summary": summary,
        "real_specs": [
            {"index": index, "extension": extension, "size": list(size)}
            for index, (extension, size) in enumerate(real_specs)
        ],
        "fake_specs": [
            {"index": index, "extension": extension, "size": list(size)}
            for index, (extension, size) in enumerate(fake_specs)
        ],
        "duplicate_basename_pair": {
            "real": "dup.png",
            "fake": "dup.png",
            "stems": [
                record["stem"]
                for record in exporter.meta_records
                if record["sample_id"] in ("dup-real", "dup-fake")
            ],
        },
        "tiny_mask": tiny_record,
        "formats": sorted({record["native_format"] for record in exporter.meta_records if record["native_format"]}),
        "resolutions": sorted(
            {f"{record['native_width']}x{record['native_height']}" for record in exporter.meta_records}
        ),
    }
    (work_root / "smoke_design.json").write_text(
        json.dumps(design, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return design


def build_aigc_suite(repo: Path, work_root: Path) -> dict:
    if work_root.exists():
        shutil.rmtree(work_root)
    data_root = work_root / "832x"
    dataset_dir = data_root / "smoke_aigc"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    au_dir = repo / "datasets" / "raw" / "test" / "casia1_au"
    tp_dir = repo / "datasets" / "raw" / "test" / "casia1_tp"
    au_paths = sorted(path for path in au_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    tp_pairs = load_listing(tp_dir / "casia1_tp.txt")
    manifest = []
    meta = []
    listing = []
    fake_choices = choose_spaced(tp_pairs, 4)
    real_choices = choose_spaced(au_paths, 2)
    for index, (forged_path, _) in enumerate(fake_choices):
        image = Image.open(forged_path).convert("RGB").resize((832, 832), Image.Resampling.LANCZOS)
        stem = f"smoke_aigc__fake-{index:02d}__full-image-{index:02d}"
        path = dataset_dir / f"{stem}.png"
        image.save(path)
        listing.append(path.name)
        manifest.append(
            {
                "images": [f"smoke_aigc/{path.name}"],
                "dataset": "smoke_aigc",
                "is_tampered": True,
                "bbox_objects": {"bbox": []},
            }
        )
        meta.append(
            {
                "dataset": "smoke_aigc",
                "sample_id": f"full-image-{index:02d}",
                "source_group_id": f"aigc-fake-{index:02d}",
                "label": "fake",
                "is_tampered": True,
                "stem": stem,
                "image": str(path.resolve()),
                "native_width": 832,
                "native_height": 832,
                "native_size_bytes": path.stat().st_size,
                "native_format": "PNG",
                "native_aspect_ratio": 1.0,
            }
        )
    for index, source_path in enumerate(real_choices):
        image = Image.open(source_path).convert("RGB").resize((832, 832), Image.Resampling.LANCZOS)
        stem = f"smoke_aigc__real-{index:02d}__full-image-{index:02d}"
        path = dataset_dir / f"{stem}.png"
        image.save(path)
        listing.append(path.name)
        manifest.append(
            {
                "images": [f"smoke_aigc/{path.name}"],
                "dataset": "smoke_aigc",
                "is_tampered": False,
                "bbox_objects": {"bbox": []},
            }
        )
        meta.append(
            {
                "dataset": "smoke_aigc",
                "sample_id": f"full-image-real-{index:02d}",
                "source_group_id": f"aigc-real-{index:02d}",
                "label": "real",
                "is_tampered": False,
                "stem": stem,
                "image": str(path.resolve()),
                "native_width": 832,
                "native_height": 832,
                "native_size_bytes": path.stat().st_size,
                "native_format": "PNG",
                "native_aspect_ratio": 1.0,
            }
        )
    (dataset_dir / "smoke_aigc.txt").write_text("\n".join(listing) + "\n", encoding="utf-8")
    (data_root / "eval_dataset.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    meta_path = work_root / "meta_manifest.jsonl"
    meta_path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in meta) + "\n",
        encoding="utf-8",
    )
    return {"manifest": str(data_root / "eval_dataset.json"), "samples": len(manifest), "meta": str(meta_path)}


def run_pipeline_subprocess(repo: Path, args: list[str], log_path: Path) -> dict:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as handle:
        process = subprocess.run(
            args,
            cwd=str(repo),
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    return {
        "cmd": args,
        "returncode": process.returncode,
        "seconds": time.perf_counter() - start,
        "log": str(log_path),
        "log_tail": log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:],
    }


def controlled_branch_test(
    repo: Path,
    work_root: Path,
    output_root: Path,
    results_root: Path,
) -> dict:
    main_manifest_path = work_root / "832x" / "eval_dataset.json"
    manifest = json.loads(main_manifest_path.read_text(encoding="utf-8"))
    fake_entries = [entry for entry in manifest if entry.get("is_tampered")]
    real_entries = [entry for entry in manifest if not entry.get("is_tampered")]
    if len(fake_entries) < 2 or len(real_entries) < 2:
        raise RuntimeError("controlled branch test needs >=2 fake and >=2 real entries")
    chosen_fakes = fake_entries[:2]
    chosen_reals = real_entries[:2]
    fault_root = results_root / "faults" / "controlled_tp_fn_fp_tn"
    if fault_root.exists():
        shutil.rmtree(fault_root)
    (fault_root / "results").mkdir(parents=True)
    (fault_root / "masks").mkdir(parents=True)
    controlled_manifest = []
    result_records = {}
    for role, entry in zip(("tp", "fn"), chosen_fakes):
        image_abs = str((work_root / "832x" / entry["images"][0]).resolve())
        dataset = entry["dataset"]
        stem = Path(entry["images"][0]).stem
        mask_rel = entry.get("mask_path")
        gt_mask_abs = str((work_root / "832x" / mask_rel).resolve())
        controlled_manifest.append(
            {
                "images": [image_abs],
                "dataset": dataset,
                "is_tampered": True,
                "bbox_objects": entry.get("bbox_objects", {"bbox": []}),
                "mask_path": gt_mask_abs,
            }
        )
        answer = (
            f"<answer>fake, <|box_start|>(100,100),(400,400)<|box_end|></answer>"
            if role == "tp"
            else "<answer>real</answer>"
        )
        result_records.setdefault(dataset, []).append(
            {
                "images": [image_abs],
                "dataset": dataset,
                "is_tampered": True,
                "bbox_objects": entry.get("bbox_objects", {"bbox": []}),
                "messages": [
                    {"role": "user", "content": "controlled"},
                    {"role": "assistant", "content": answer},
                ],
            }
        )
        if role == "tp":
            mask_dir = fault_root / "masks" / dataset
            mask_dir.mkdir(parents=True, exist_ok=True)
            pred_mask = np.zeros((832, 832), dtype=np.uint8)
            pred_mask[100:400, 100:400] = 255
            Image.fromarray(pred_mask).save(mask_dir / f"{stem}.png")
    for role, entry in zip(("fp", "tn"), chosen_reals):
        image_abs = str((work_root / "832x" / entry["images"][0]).resolve())
        dataset = entry["dataset"]
        controlled_manifest.append(
            {
                "images": [image_abs],
                "dataset": dataset,
                "is_tampered": False,
                "bbox_objects": {"bbox": []},
            }
        )
        answer = (
            "<answer>fake, <|box_start|>(100,100),(400,400)<|box_end|></answer>"
            if role == "fp"
            else "<answer>real</answer>"
        )
        result_records.setdefault(dataset, []).append(
            {
                "images": [image_abs],
                "dataset": dataset,
                "is_tampered": False,
                "bbox_objects": {"bbox": []},
                "messages": [
                    {"role": "user", "content": "controlled"},
                    {"role": "assistant", "content": answer},
                ],
            }
        )
    controlled_manifest_path = fault_root / "manifest.json"
    controlled_manifest_path.write_text(json.dumps(controlled_manifest, indent=2), encoding="utf-8")
    for dataset, records in result_records.items():
        (fault_root / "results" / f"{dataset}.json").write_text(
            json.dumps(records, indent=2), encoding="utf-8"
        )
    command = [
        sys.executable,
        str(Path(__file__).resolve().parent / "run_extended_eval.py"),
        "--results_dir",
        str(fault_root / "results"),
        "--manifest",
        str(controlled_manifest_path),
        "--mask_dir",
        str(fault_root / "masks"),
        "--output_dir",
        str(fault_root / "eval"),
        "--mode",
        "localization",
        "--bootstrap_n",
        "0",
        "--no-strict-exec-errors",
    ]
    run = run_pipeline_subprocess(repo, command, fault_root / "run.log")
    report_path = fault_root / "eval" / "diag_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    total = report.get("extended", {}).get("total", {})
    buckets = report.get("extended", {}).get("buckets", {})
    passed = (
        run["returncode"] == 0
        and total.get("TP") == 1
        and total.get("FN") == 1
        and total.get("FP") == 1
        and total.get("TN") == 1
        and total.get("invalid_count") == 0
        and buckets.get("B2_detection_fn", {}).get("count") == 1
        and buckets.get("B3_detection_fp", {}).get("count") == 1
        and buckets.get("B4_detection_tn", {}).get("count") == 1
        and sum(
            buckets.get(key, {}).get("count", 0)
            for key in (
                "B6_tp_low_bbox",
                "B7_tp_mid_bbox",
                "B8_tp_high_bbox_low_mask",
                "B9_tp_high_bbox_high_mask",
            )
        )
        == 1
    )
    return {
        "passed": passed,
        "requested": {"TP": 1, "FN": 1, "FP": 1, "TN": 1},
        "observed": {
            "TP": total.get("TP"),
            "FN": total.get("FN"),
            "FP": total.get("FP"),
            "TN": total.get("TN"),
            "invalid_count": total.get("invalid_count"),
            "buckets": {key: value.get("count") for key, value in buckets.items()},
        },
        "run": run,
        "report": str(report_path),
    }


def branch5_missing_mask(
    repo: Path,
    results_root: Path,
) -> dict:
    controlled_root = results_root / "faults" / "controlled_tp_fn_fp_tn"
    if not controlled_root.is_dir():
        raise RuntimeError("controlled branch test must run before missing-mask injection")
    fault_root = results_root / "faults" / "missing_sam2_mask"
    if fault_root.exists():
        shutil.rmtree(fault_root)
    shutil.copytree(controlled_root / "results", fault_root / "results")
    shutil.copytree(controlled_root / "masks", fault_root / "masks")
    manifest_path = controlled_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    target = None
    for entry in manifest:
        if not entry.get("is_tampered"):
            continue
        stem = Path(entry["images"][0]).stem
        mask_path = fault_root / "masks" / entry["dataset"] / f"{stem}.png"
        if mask_path.is_file():
            mask_path.unlink()
            target = {"stem": stem, "dataset": entry["dataset"], "removed": str(mask_path)}
            break
    if target is None:
        raise RuntimeError("no predicted TP mask found for missing-mask injection")
    command = [
        sys.executable,
        str(Path(__file__).resolve().parent / "run_extended_eval.py"),
        "--results_dir",
        str(fault_root / "results"),
        "--manifest",
        str(manifest_path),
        "--mask_dir",
        str(fault_root / "masks"),
        "--output_dir",
        str(fault_root / "eval"),
        "--mode",
        "localization",
        "--bootstrap_n",
        "0",
    ]
    run = run_pipeline_subprocess(repo, command, fault_root / "run.log")
    report_path = fault_root / "eval" / "diag_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    faults = report.get("extended", {}).get("fault_counts", {})
    blocking = report.get("execution_fault_blocking", {})
    per_sample = {}
    per_sample_path = fault_root / "eval" / "per_sample_eval.jsonl"
    if per_sample_path.is_file():
        for line in per_sample_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("stem") == target["stem"]:
                per_sample = record
                break
    extended = per_sample.get("extended", {})
    passed = (
        run["returncode"] == 2
        and faults.get("missing_sam2_mask_file", 0) >= 1
        and blocking.get("blocked") is True
        and extended.get("missing_sam2_mask_file") is True
        and extended.get("loc_scored") is False
        and extended.get("bucket") == "B1_exec_or_parse_error"
    )
    return {
        "passed": passed,
        "injected": target,
        "returncode": run["returncode"],
        "fault_counts": faults,
        "blocking": blocking,
        "sample": {
            "stem": per_sample.get("stem"),
            "bucket": extended.get("bucket"),
            "bucket_reason": extended.get("bucket_reason"),
            "missing_sam2_mask_file": extended.get("missing_sam2_mask_file"),
            "loc_scored": extended.get("loc_scored"),
        },
        "report": str(report_path),
        "run": run,
    }


def branch6_missing_tool_map(repo: Path, work_root: Path, results_root: Path) -> dict:
    suite_root = work_root / "832x"
    tool_files = sorted((suite_root / "tool_maps").rglob("*_ELA.png"))
    if not tool_files:
        raise RuntimeError("no ELA tool maps found for missing-tool-map injection")
    target = tool_files[0]
    backup = target.with_suffix(target.suffix + ".bak")
    target.rename(backup)
    env = dict(os.environ)
    env.update(
        {
            "EVAL_DATA_ROOT": str(suite_root),
            "INFERENCE_MODEL_PATH": str(repo / "weights" / "ForgeryVCR" / "GRPO"),
            "SAM2_CHECKPOINT": str(repo / "weights" / "sam2-hiera-large" / "sam2_hiera_large.pt"),
            "INFERENCE_USE_SAM2": "1",
        }
    )
    command = [sys.executable, str(repo / "scripts" / "check_setup.py")]
    log_path = results_root / "faults" / "missing_tool_map.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        process = subprocess.run(
            command, cwd=str(repo), env=env, stdout=handle, stderr=subprocess.STDOUT, text=True
        )
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run_suite_pipeline as pipeline

    manifest = json.loads((suite_root / "eval_dataset.json").read_text(encoding="utf-8"))
    preflight_blocked = False
    preflight_error = None
    try:
        pipeline.validate_tool_map_coverage(suite_root, manifest, suite_root / "tool_maps")
    except RuntimeError as exc:
        preflight_blocked = True
        preflight_error = str(exc)
    backup.rename(target)
    output = log_path.read_text(encoding="utf-8", errors="replace")
    passed = (
        process.returncode != 0
        and ("missing" in output.lower() or "referenced file" in output.lower())
        and preflight_blocked
    )
    return {
        "passed": passed,
        "injected_missing": str(target),
        "check_setup_returncode": process.returncode,
        "pipeline_preflight_blocked": preflight_blocked,
        "pipeline_preflight_error": preflight_error,
        "log": str(log_path),
        "log_tail": output.splitlines()[-20:],
    }


def run_extended_eval_command(
    repo: Path,
    results_dir: Path,
    manifest: Path,
    mask_dir: Path | None,
    output_dir: Path,
    mode: str = "localization",
    meta_manifest: Path | None = None,
    strict: bool = True,
    bootstrap_n: int = 0,
) -> dict:
    command = [
        sys.executable,
        str(Path(__file__).resolve().parent / "run_extended_eval.py"),
        "--results_dir",
        str(results_dir),
        "--manifest",
        str(manifest),
        "--output_dir",
        str(output_dir),
        "--mode",
        mode,
        "--bootstrap_n",
        str(bootstrap_n),
    ]
    if mask_dir is not None:
        command.extend(["--mask_dir", str(mask_dir)])
    if meta_manifest is not None:
        command.extend(["--meta_manifest", str(meta_manifest)])
    if not strict:
        command.append("--no-strict-exec-errors")
    return run_pipeline_subprocess(repo, command, output_dir.parent / f"{output_dir.name}.log")


def load_report(output_dir: Path) -> dict:
    path = output_dir / "diag_report.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def load_per_sample(output_dir: Path) -> dict[str, dict]:
    records = {}
    path = output_dir / "per_sample_eval.jsonl"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                records[record["stem"]] = record
    return records


def build_controlled_fault_copy(results_root: Path, name: str) -> tuple[Path, Path]:
    source = results_root / "faults" / "controlled_tp_fn_fp_tn"
    if not source.is_dir():
        raise RuntimeError("controlled branch test must run first")
    target = results_root / "faults" / name
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)
    manifest = target / "manifest.json"
    return target, manifest


def branch_fixed_prompt_lock(
    repo: Path,
    work_root: Path,
    main_output: Path,
    results_root: Path,
) -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run_suite_pipeline as pipeline

    meta_path = work_root / "meta_manifest.jsonl"
    prompt_map_path = work_root / "prompt_map.json"
    manifest_path = work_root / "832x" / "eval_dataset.json"
    if not prompt_map_path.is_file():
        return {"passed": False, "reason": "prompt_map.json missing"}
    prompt_map = json.loads(prompt_map_path.read_text(encoding="utf-8"))
    meta_records = pipeline.load_meta_manifest(meta_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {}
    for item in manifest:
        raw_image = item["images"][0]
        image = Path(raw_image)
        image_abs = str(
            image.resolve()
            if image.is_absolute()
            else (work_root / "832x" / image).resolve()
        )
        stem = image.stem
        meta = meta_records.get(stem, {})
        pair_id = str(meta.get("pair_id") or meta.get("source_group_id") or "")
        trial_seed = meta.get("prompt_trial_seed", 42)
        entry = prompt_map.get(pair_id, {}).get(str(trial_seed))
        if not entry:
            return {"passed": False, "reason": "manifest prompt mapping missing", "stem": stem}
        expected[image_abs] = entry["prompt"]

    actual = {}
    for dataset in ("smoke_phase0_tp", "smoke_phase0_au"):
        result_path = main_output / f"{dataset}.json"
        if not result_path.is_file():
            return {"passed": False, "reason": f"missing result {result_path}"}
        for record in json.loads(result_path.read_text(encoding="utf-8")):
            image = record["images"][0]
            first_user = next(
                (m for m in record.get("messages", []) if m.get("role") == "user"), None
            )
            actual[image] = first_user.get("content") if first_user else None
    mismatches = [
        {"image": image, "expected": prompt, "actual": actual.get(image)}
        for image, prompt in expected.items()
        if actual.get(image) != prompt
    ]

    main_actual = {
        os.path.realpath(image): prompt for image, prompt in actual.items()
    }
    main_prompt_evidence = []
    for index, item in enumerate(manifest):
        raw_image = Path(item["images"][0])
        image_abs = str(
            raw_image.resolve()
            if raw_image.is_absolute()
            else (work_root / "832x" / raw_image).resolve()
        )
        image_key = os.path.realpath(image_abs)
        stem = Path(image_abs).stem
        meta = meta_records.get(stem, {})
        pair_id = str(meta.get("pair_id") or meta.get("source_group_id") or "")
        trial_seed = str(meta.get("prompt_trial_seed", 42))
        expected_prompt = expected.get(image_abs)
        first_user_text = main_actual.get(image_key)
        text_equal = (
            isinstance(first_user_text, str)
            and isinstance(expected_prompt, str)
            and first_user_text == expected_prompt
        )
        main_prompt_evidence.append(
            {
                "index": index,
                "image": image_abs,
                "stem": stem,
                "dataset": item.get("dataset"),
                "pair_id": pair_id,
                "trial_seed": trial_seed,
                "expected_sha256": (
                    hashlib_sha256(expected_prompt.encode("utf-8"))
                    if isinstance(expected_prompt, str)
                    else None
                ),
                "main_run_first_user_text": first_user_text,
                "main_run_sha256": (
                    hashlib_sha256(first_user_text.encode("utf-8"))
                    if isinstance(first_user_text, str)
                    else None
                ),
                "main_run_byte_equals_expected": text_equal,
            }
        )
    main_evidence_path = (
        results_root / "smoke_evidence" / "main_29_trajectory_first_user_prompts.json"
    )
    main_evidence_path.parent.mkdir(parents=True, exist_ok=True)
    main_evidence_path.write_text(
        json.dumps(
            {
                "contract": (
                    "all 29 main-run trajectories retain the exact first role=user "
                    "text and SHA-256 before suite cleanup"
                ),
                "samples": len(main_prompt_evidence),
                "byte_equal_count": sum(
                    1
                    for entry in main_prompt_evidence
                    if entry["main_run_byte_equals_expected"]
                ),
                "passed": len(main_prompt_evidence) == len(manifest)
                and all(
                    entry["main_run_byte_equals_expected"]
                    for entry in main_prompt_evidence
                ),
                "records": main_prompt_evidence,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    shuffled = list(reversed(manifest))
    subset = [item for index, item in enumerate(shuffled) if index % 3 == 0]
    shuffle_dir = results_root / "faults" / "prompt_shuffle_subset"
    shuffle_dir.mkdir(parents=True, exist_ok=True)
    injected_path, info = pipeline.inject_fixed_prompts(
        subset, shuffle_dir, prompt_map, meta_records, 42
    )
    injected = json.loads(injected_path.read_text(encoding="utf-8"))
    subset_mismatches = []
    for original_item, injected_item in zip(subset, injected):
        raw_image = Path(injected_item["images"][0])
        image = str(
            raw_image.resolve()
            if raw_image.is_absolute()
            else (work_root / "832x" / raw_image).resolve()
        )
        original_expected = expected.get(image)
        if injected_item.get("_eval_user_prompt") != original_expected:
            subset_mismatches.append({"image": image})

    missing_mapping_enforced = False
    try:
        first_item = manifest[0]
        first_meta = meta_records.get(Path(first_item["images"][0]).stem, {})
        first_pair = str(first_meta.get("pair_id") or first_meta.get("source_group_id") or "")
        incomplete_map = {
            key: value for key, value in prompt_map.items() if key != first_pair
        }
        pipeline.inject_fixed_prompts(
            manifest, shuffle_dir, incomplete_map, meta_records, 42
        )
    except RuntimeError:
        missing_mapping_enforced = True

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run_fixed_prompt_inference as fixed_prompt

    unlocked_enforced = False
    try:
        fixed_prompt.validate_locked_prompts([{"images": ["x.png"], "dataset": "d"}])
    except SystemExit:
        unlocked_enforced = True

    # Real inference on the reversed+sampled 10-image subset.  The saved
    # trajectories are compared byte-for-byte against the corresponding main
    # 29-image run trajectories.
    real_subset_dir = results_root / "faults" / "prompt_shuffle_real_run"
    if real_subset_dir.exists():
        shutil.rmtree(real_subset_dir)
    real_subset_dir.mkdir(parents=True, exist_ok=True)
    subset_items = []
    for item in subset:
        copy = dict(item)
        image = Path(copy["images"][0])
        image_abs = image.resolve() if image.is_absolute() else (work_root / "832x" / image).resolve()
        copy["images"] = [str(image_abs)]
        copy["_eval_user_prompt"] = expected[str(image_abs)]
        subset_items.append(copy)
    subset_manifest = real_subset_dir / "shuffled_10_manifest.json"
    subset_manifest.write_text(json.dumps(subset_items, indent=2), encoding="utf-8")
    subset_output = real_subset_dir / "output"
    subset_datasets = sorted({item.get("dataset") for item in subset_items})
    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parent / "run_fixed_prompt_inference.py"),
        "--repo",
        str(repo),
        "--manifest",
        str(subset_manifest),
        "--output_dir",
        str(subset_output),
        "--datasets",
        *subset_datasets,
        "--seed",
        "42",
        "--batch-size",
        "10",
        "--prompt-map",
        str(prompt_map_path),
        "--meta-manifest",
        str(meta_path),
        "--require-locked-prompts",
    ]
    real_run = run_cli_capture(
        cmd, repo, real_subset_dir / "run_fixed_prompt_inference.log"
    )
    subset_actual = {}
    for dataset in subset_datasets:
        result_path = subset_output / f"{dataset}.json"
        if not result_path.is_file():
            continue
        for record in json.loads(result_path.read_text(encoding="utf-8")):
            image = os.path.realpath(record["images"][0])
            first_user = next(
                (message for message in record.get("messages", []) if message.get("role") == "user"),
                None,
            )
            subset_actual[image] = first_user.get("content") if first_user else None
    real_mismatches = []
    for item in subset_items:
        image = os.path.realpath(item["images"][0])
        expected_prompt = item["_eval_user_prompt"]
        main_prompt = main_actual.get(image)
        subset_prompt = subset_actual.get(image)
        if (
            main_prompt is None
            or subset_prompt is None
            or subset_prompt.encode("utf-8") != main_prompt.encode("utf-8")
            or subset_prompt.encode("utf-8") != expected_prompt.encode("utf-8")
        ):
            real_mismatches.append(
                {
                    "image": image,
                    "expected_sha256": hashlib_sha256(expected_prompt.encode("utf-8")),
                    "main_sha256": (
                        hashlib_sha256(main_prompt.encode("utf-8"))
                        if main_prompt is not None
                        else None
                    ),
                    "subset_sha256": (
                        hashlib_sha256(subset_prompt.encode("utf-8"))
                        if subset_prompt is not None
                        else None
                    ),
                }
            )
    trajectory_samples = []
    for item in subset_items:
        image = os.path.realpath(item["images"][0])
        main_prompt = main_actual.get(image)
        shuffled_prompt = subset_actual.get(image)
        main_sha = (
            hashlib_sha256(main_prompt.encode("utf-8"))
            if isinstance(main_prompt, str)
            else None
        )
        shuffled_sha = (
            hashlib_sha256(shuffled_prompt.encode("utf-8"))
            if isinstance(shuffled_prompt, str)
            else None
        )
        trajectory_samples.append(
            {
                "image": image,
                "stem": Path(image).stem,
                "main_run_first_user_text": main_prompt,
                "main_run_sha256": main_sha,
                "shuffled_run_first_user_text": shuffled_prompt,
                "shuffled_run_sha256": shuffled_sha,
                "main_run_sha256 == shuffled_run_sha256": main_sha is not None
                and main_sha == shuffled_sha,
                "main_run_first_user_text == shuffled_run_first_user_text": (
                    isinstance(main_prompt, str)
                    and main_prompt == shuffled_prompt
                ),
            }
        )
    lock_report_path = subset_output / "prompt_lock_verification.json"
    lock_report = (
        json.loads(lock_report_path.read_text(encoding="utf-8"))
        if lock_report_path.is_file()
        else {}
    )
    real_inference_ok = (
        real_run["returncode"] == 0
        and len(subset_actual) == len(subset_items)
        and not real_mismatches
        and len(trajectory_samples) == len(subset_items)
        and all(
            entry["main_run_sha256 == shuffled_run_sha256"]
            and entry["main_run_first_user_text == shuffled_run_first_user_text"]
            for entry in trajectory_samples
        )
        and lock_report.get("passed") is True
    )
    evidence_path = results_root / "smoke_evidence" / "shuffled_10_prompt_lock_verification.json"
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(
        json.dumps(
            {
                "contract": "reversed+sampled 10-image real-agent trajectories must match the main 29-image run byte-for-byte",
                "inference_run": real_run,
                "subset_samples": len(subset_items),
                "subset_datasets": subset_datasets,
                "subset_order": [item["images"][0] for item in subset_items],
                "trajectory_mismatch_count": len(real_mismatches),
                "mismatches": real_mismatches,
                "samples": trajectory_samples,
                "all_sha256_equal": all(
                    entry["main_run_sha256 == shuffled_run_sha256"]
                    for entry in trajectory_samples
                ),
                "all_first_user_text_equal": all(
                    entry["main_run_first_user_text == shuffled_run_first_user_text"]
                    for entry in trajectory_samples
                ),
                "prompt_lock_report": lock_report,
                "subset_prompt_lock_report_path": str(lock_report_path),
                "passed": real_inference_ok,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    passed = (
        not mismatches
        and not subset_mismatches
        and info.get("injected") == len(subset)
        and len(actual) == len(expected)
        and missing_mapping_enforced
        and unlocked_enforced
        and real_inference_ok
        and main_evidence_path.is_file()
    )
    return {
        "passed": passed,
        "manifest_samples": len(manifest),
        "trajectory_samples": len(actual),
        "trajectory_prompt_mismatches": len(mismatches),
        "shuffled_subset_samples": len(subset),
        "shuffled_subset_mismatches": len(subset_mismatches),
        "missing_prompt_mapping_raises": missing_mapping_enforced,
        "unlocked_prompt_manifest_rejected": unlocked_enforced,
        "shuffled_real_inference": {
            "passed": real_inference_ok,
            "returncode": real_run["returncode"],
            "samples": len(subset_items),
            "trajectory_mismatch_count": len(real_mismatches),
            "evidence": str(evidence_path),
            "prompt_lock_report": str(lock_report_path),
            "all_sha256_equal": all(
                entry["main_run_sha256 == shuffled_run_sha256"]
                for entry in trajectory_samples
            ),
            "all_first_user_text_equal": all(
                entry["main_run_first_user_text == shuffled_run_first_user_text"]
                for entry in trajectory_samples
            ),
        },
        "main_29_first_user_evidence": str(main_evidence_path),
        "prompt_lock_report": str(main_output / "prompt_lock_verification.json"),
        "mismatch_examples": mismatches[:3],
    }


def branch_unreadable_sam2_mask(
    repo: Path,
    results_root: Path,
) -> dict:
    fault_root, manifest_path = build_controlled_fault_copy(
        results_root, "unreadable_sam2_mask"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    target = None
    for entry in manifest:
        if not entry.get("is_tampered"):
            continue
        stem = Path(entry["images"][0]).stem
        mask_path = fault_root / "masks" / entry["dataset"] / f"{stem}.png"
        if mask_path.is_file():
            mask_path.write_bytes(b"\x00\x01\x02 this is not a decodable image")
            target = {"stem": stem, "dataset": entry["dataset"], "path": str(mask_path)}
            break
    if target is None:
        return {"passed": False, "reason": "no TP mask found"}
    run = run_extended_eval_command(
        repo,
        fault_root / "results",
        manifest_path,
        fault_root / "masks",
        fault_root / "eval",
    )
    report = load_report(fault_root / "eval")
    per_sample = load_per_sample(fault_root / "eval")
    sample = per_sample.get(target["stem"], {})
    extended = sample.get("extended", {})
    faults = report.get("extended", {}).get("fault_counts", {})
    blocking = report.get("execution_fault_blocking", {})

    pipeline_dir = results_root / "faults" / "unreadable_mask_pipeline"
    if pipeline_dir.exists():
        shutil.rmtree(pipeline_dir)
    (pipeline_dir / "pred_masks").mkdir(parents=True, exist_ok=True)
    for result_file in (fault_root / "results").glob("*.json"):
        shutil.copyfile(result_file, pipeline_dir / result_file.name)
    for mask_file in (fault_root / "masks").rglob("*.png"):
        relative = mask_file.relative_to(fault_root / "masks")
        destination = pipeline_dir / "pred_masks" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(mask_file, destination)
    placeholder_suite = results_root / "faults" / "unreadable_sam2_mask" / "suite_placeholder"
    placeholder_suite.mkdir(parents=True, exist_ok=True)
    pipeline_run = run_pipeline_subprocess(
        repo,
        [
            sys.executable,
            str(Path(__file__).resolve().parent / "run_suite_pipeline.py"),
            "--repo",
            str(repo),
            "--suite-root",
            str(placeholder_suite),
            "--manifest",
            str(manifest_path),
            "--output-dir",
            str(pipeline_dir),
            "--datasets",
            "smoke_phase0_tp",
            "smoke_phase0_au",
            "--mode",
            "localization",
            "--use-sam2",
            "--eval-only",
            "--reuse-output",
            "--bootstrap-n",
            "0",
            "--eval-strict",
        ],
        results_root / "faults" / "unreadable_mask_pipeline.log",
    )
    passed = (
        run["returncode"] == 2
        and faults.get("unreadable_sam2_mask_file", 0) >= 1
        and blocking.get("blocked") is True
        and blocking.get("blocked_on_execution_faults") is True
        and extended.get("bucket") == "B1_exec_or_parse_error"
        and extended.get("bucket_reason") == "unreadable_sam2_mask_file"
        and extended.get("loc_scored") is False
        and pipeline_run["returncode"] == 2
    )
    return {
        "passed": passed,
        "injected": target,
        "returncode": run["returncode"],
        "fault_counts": faults,
        "blocking": blocking,
        "sample": {
            "bucket": extended.get("bucket"),
            "bucket_reason": extended.get("bucket_reason"),
            "loc_scored": extended.get("loc_scored"),
            "unreadable": extended.get("unreadable_sam2_mask_file"),
        },
        "pipeline_returncode": pipeline_run["returncode"],
        "pipeline_benchmark": str(pipeline_dir / "pipeline_benchmark.json"),
        "run": run,
        "pipeline_run": pipeline_run,
    }


def branch_missing_result(repo: Path, results_root: Path) -> dict:
    fault_root, manifest_path = build_controlled_fault_copy(
        results_root, "missing_inference_result"
    )
    removed = None
    for result_file in sorted((fault_root / "results").glob("*.json")):
        records = json.loads(result_file.read_text(encoding="utf-8"))
        if not records:
            continue
        removed = {
            "dataset": result_file.stem,
            "image": (records[0].get("images") or [None])[0],
        }
        records = records[1:]
        result_file.write_text(json.dumps(records, indent=2), encoding="utf-8")
        break
    if removed is None:
        return {"passed": False, "reason": "no result file to trim"}
    run = run_extended_eval_command(
        repo,
        fault_root / "results",
        manifest_path,
        fault_root / "masks",
        fault_root / "eval",
    )
    report = load_report(fault_root / "eval")
    faults = report.get("extended", {}).get("fault_counts", {})
    blocking = report.get("execution_fault_blocking", {})
    per_sample = load_per_sample(fault_root / "eval")
    missing_records = [
        record
        for record in per_sample.values()
        if record["extended"].get("missing_result")
    ]
    passed = (
        run["returncode"] == 2
        and faults.get("missing_result", 0) >= 1
        and blocking.get("blocked") is True
        and blocking.get("blocked_on_execution_faults") is True
        and len(missing_records) >= 1
        and all(
            record["extended"]["bucket"] == "B1_exec_or_parse_error"
            for record in missing_records
        )
    )
    return {
        "passed": passed,
        "removed": removed,
        "returncode": run["returncode"],
        "fault_counts": faults,
        "blocking": blocking,
        "missing_result_sample_count": len(missing_records),
        "run": run,
    }


def branch_extension_stem_collision(repo: Path, results_root: Path, temp_root: Path) -> dict:
    used: set[str] = set()
    stem_jpg = adapt.make_stem("collision", "group", "same", ".jpg", used)
    stem_png = adapt.make_stem("collision", "group", "same", ".png", used)
    exporter = adapt.DatasetExporter(dataset="collision", out_root=temp_root)
    image = adapt._solid_image((64, 48), (5, 6, 7))
    exporter.add_sample(
        image=image,
        label="real",
        sample_id="same",
        source_group_id="group",
        original_path=str(temp_root / "x.jpg"),
    )
    exporter.add_sample(
        image=image,
        label="real",
        sample_id="same",
        source_group_id="group",
        original_path=str(temp_root / "x.png"),
    )
    summary = exporter.finalize()
    stems = [record["stem"] for record in exporter.meta_records]
    manifest = [
        {
            "images": [record["image"]],
            "dataset": record["exported_path"].split("/")[0],
            "is_tampered": False,
            "bbox_objects": {"bbox": []},
        }
        for record in exporter.meta_records
    ]
    duplicate_manifest = manifest + [dict(manifest[0])]
    duplicate_path = temp_root / "duplicate_stem_manifest.json"
    duplicate_path.write_text(json.dumps(duplicate_manifest, indent=2), encoding="utf-8")
    (temp_root / "empty_results").mkdir(parents=True, exist_ok=True)
    run = run_extended_eval_command(
        repo,
        temp_root / "empty_results",
        duplicate_path,
        None,
        temp_root / "duplicate_eval",
        strict=False,
    )
    passed = (
        Path(stem_jpg).stem != Path(stem_png).stem
        and len(set(Path(stem).stem for stem in stems)) == 2
        and summary["global_uniqueness"]["checks"]["stem_no_extension_unique"]
        and run["returncode"] != 0
    )
    return {
        "passed": passed,
        "jpg_stem": Path(stem_jpg).stem,
        "png_stem": Path(stem_png).stem,
        "exporter_stems": stems,
        "duplicate_manifest_returncode": run["returncode"],
        "run": run,
    }


def branch_tiny_diag_scoring(
    repo: Path,
    work_root: Path,
    results_root: Path,
) -> dict:
    meta_records = {}
    meta_path = work_root / "meta_manifest.jsonl"
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            meta_records[record["stem"]] = record
    tiny_record = next(
        (record for record in meta_records.values() if record.get("sample_id") == "tp-tiny-mask-832"),
        None,
    )
    if tiny_record is None:
        return {"passed": False, "reason": "tiny GT record missing"}
    fault_root = results_root / "faults" / "tiny_gt_diag_scoring"
    if fault_root.exists():
        shutil.rmtree(fault_root)
    (fault_root / "results").mkdir(parents=True)
    (fault_root / "masks").mkdir(parents=True)
    image_abs = tiny_record["image"]
    mask_abs = tiny_record["gt_mask_path"]
    dataset = tiny_record["exported_path"].split("/")[0]
    stem = tiny_record["stem"]
    answer = "<answer>fake, <|box_start|>(497,497),(501,501)<|box_end|></answer>"
    manifest = [
        {
            "images": [image_abs],
            "dataset": dataset,
            "is_tampered": True,
            "bbox_objects": {"bbox": []},
            "mask_path": mask_abs,
        }
    ]
    results = [
        {
            "images": [image_abs],
            "dataset": dataset,
            "is_tampered": True,
            "bbox_objects": {"bbox": []},
            "messages": [
                {"role": "user", "content": "tiny"},
                {"role": "assistant", "content": answer},
            ],
        }
    ]
    (fault_root / "results" / f"{dataset}.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    (fault_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    mask_dir = fault_root / "masks" / dataset
    mask_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(mask_abs, mask_dir / f"{stem}.png")
    run = run_extended_eval_command(
        repo,
        fault_root / "results",
        fault_root / "manifest.json",
        fault_root / "masks",
        fault_root / "eval",
        meta_manifest=meta_path,
        strict=False,
    )
    report = load_report(fault_root / "eval")
    total = report.get("extended", {}).get("total", {})
    per_sample = load_per_sample(fault_root / "eval").get(stem, {})
    extended = per_sample.get("extended", {})
    official_bbox = extended.get("bbox_iou")
    diag_bbox = extended.get("diag_bbox_iou")
    pure_fake_metrics = {
        "pure_fake_only": total.get("pure_fake_only"),
        "ACC": total.get("ACC"),
        "Balanced_ACC": total.get("Balanced_ACC"),
        "FPR": total.get("FPR"),
        "Real_Spec": total.get("Real_Spec"),
        "Fake_F1": total.get("Fake_F1"),
        "AUC": total.get("AUC"),
        "Fake_Recall": total.get("Fake_Recall"),
        "FN_rate": total.get("FN_rate"),
        "Invalid_fake_rate": total.get("Invalid_fake_rate"),
        "inapplicable_reason": total.get("inapplicable_reason"),
        "applicable": total.get("applicable_classification_metrics"),
    }
    passed = (
        run["returncode"] == 0
        and official_bbox == 0.0
        and diag_bbox is not None
        and diag_bbox > 0.0
        and total.get("diagnostic_gt_official_bbox_empty_n") == 1
        and extended.get("diag_gt_bboxes") == [[414, 414, 417, 417]]
        and extended.get("diag_gt_native_bboxes") == [[414, 414, 417, 417]]
        and pure_fake_metrics["pure_fake_only"] is True
        and pure_fake_metrics["ACC"] is None
        and pure_fake_metrics["Balanced_ACC"] is None
        and pure_fake_metrics["FPR"] is None
        and pure_fake_metrics["Real_Spec"] is None
        and pure_fake_metrics["Fake_F1"] is None
        and total.get("AUC") is None
        and pure_fake_metrics["Fake_Recall"] == 1.0
        and pure_fake_metrics["FN_rate"] == 0.0
        and pure_fake_metrics["Invalid_fake_rate"] == 0.0
    )
    return {
        "passed": passed,
        "stem": stem,
        "official_bbox_iou": official_bbox,
        "diagnostic_bbox_iou": diag_bbox,
        "diag_gt_bboxes": extended.get("diag_gt_bboxes"),
        "native_diag_gt_bboxes": extended.get("diag_gt_native_bboxes"),
        "official_filter_dropped": tiny_record.get("mask_audit", {}).get("official_filter_dropped"),
        "diagnostic_totals": total.get("localization_diagnostic_gt"),
        "pure_fake_metrics": pure_fake_metrics,
        "run": run,
    }


def branch_cls_only_cls_tp(repo: Path, results_root: Path) -> dict:
    fault_root = results_root / "faults" / "cls_only_cls_tp"
    if fault_root.exists():
        shutil.rmtree(fault_root)
    (fault_root / "results").mkdir(parents=True)
    fake_image = fault_root / "fake.png"
    real_image = fault_root / "real.png"
    adapt._solid_image((64, 64), (10, 20, 30)).save(fake_image)
    adapt._solid_image((64, 64), (30, 20, 10)).save(real_image)
    manifest = [
        {
            "images": [str(fake_image)],
            "dataset": "cls_aigc",
            "is_tampered": True,
            "bbox_objects": {"bbox": []},
        },
        {
            "images": [str(real_image)],
            "dataset": "cls_aigc",
            "is_tampered": False,
            "bbox_objects": {"bbox": []},
        },
    ]
    results = [
        {
            "images": [str(fake_image)],
            "dataset": "cls_aigc",
            "is_tampered": True,
            "bbox_objects": {"bbox": []},
            "messages": [
                {"role": "user", "content": "cls"},
                {"role": "assistant", "content": "<answer>fake</answer>"},
            ],
        },
        {
            "images": [str(real_image)],
            "dataset": "cls_aigc",
            "is_tampered": False,
            "bbox_objects": {"bbox": []},
            "messages": [
                {"role": "user", "content": "cls"},
                {"role": "assistant", "content": "<answer>real</answer>"},
            ],
        },
    ]
    (fault_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (fault_root / "results" / "cls_aigc.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    run = run_extended_eval_command(
        repo,
        fault_root / "results",
        fault_root / "manifest.json",
        None,
        fault_root / "eval",
        mode="cls_only",
        strict=False,
    )
    report = load_report(fault_root / "eval")
    buckets = report.get("extended", {}).get("buckets", {})
    total = report.get("extended", {}).get("total", {})
    outcomes = report.get("extended", {}).get("classification_outcomes", {})
    passed = (
        run["returncode"] == 0
        and buckets.get("CLS_TP", {}).get("count") == 1
        and "B5_tp_no_valid_bbox" not in buckets
        and outcomes.get("CLS_TP") == 1
        and outcomes.get("B4_detection_tn") == 1
        and total.get("localization_all_qualified", {}).get("n") == 0
    )
    return {
        "passed": passed,
        "buckets": {key: value.get("count") for key, value in buckets.items()},
        "classification_outcomes": outcomes,
        "localization_n": total.get("localization_all_qualified", {}).get("n"),
        "run": run,
    }


def branch_two_fake_same_name(repo: Path, results_root: Path, temp_root: Path) -> dict:
    suite_root = temp_root / "two_fake_suite"
    if suite_root.exists():
        shutil.rmtree(suite_root)
    exporter = adapt.DatasetExporter(dataset="two_fake", out_root=suite_root)
    mask = adapt._mask_with_box((96, 96), (10, 10, 60, 60))
    for index, color in enumerate(((200, 10, 10), (10, 200, 10))):
        exporter.add_sample(
            image=adapt._solid_image((96, 96), color),
            label="fake",
            sample_id=f"dup-fake-{index}",
            source_group_id="same-source",
            original_path=str(suite_root / f"dir{index}" / "same_name.png"),
            mask=mask,
        )
    exporter.finalize()
    stems = [record["stem"] for record in exporter.meta_records]
    uniqueness = exporter.global_uniqueness_audit()
    fault_root = results_root / "faults" / "two_fake_same_name"
    if fault_root.exists():
        shutil.rmtree(fault_root)
    (fault_root / "results").mkdir(parents=True)
    (fault_root / "masks" / "two_fake_tp").mkdir(parents=True)
    manifest = []
    results = []
    for record in exporter.meta_records:
        stem = record["stem"]
        manifest.append(
            {
                "images": [record["image"]],
                "dataset": "two_fake_tp",
                "is_tampered": True,
                "bbox_objects": {"bbox": [[10, 10, 60, 60]]},
                "mask_path": record["gt_mask_path"],
            }
        )
        results.append(
            {
                "images": [record["image"]],
                "dataset": "two_fake_tp",
                "is_tampered": True,
                "bbox_objects": {"bbox": [[10, 10, 60, 60]]},
                "messages": [
                    {"role": "user", "content": "dup"},
                    {
                        "role": "assistant",
                        "content": "<answer>fake, <|box_start|>(12,12),(72,72)<|box_end|></answer>",
                    },
                ],
            }
        )
        predicted = np.zeros((96, 96), dtype=np.uint8)
        predicted[10:60, 10:60] = 255
        Image.fromarray(predicted).save(fault_root / "masks" / "two_fake_tp" / f"{stem}.png")
    (fault_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (fault_root / "results" / "two_fake_tp.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    run = run_extended_eval_command(
        repo,
        fault_root / "results",
        fault_root / "manifest.json",
        fault_root / "masks",
        fault_root / "eval",
        strict=False,
    )
    report = load_report(fault_root / "eval")
    total = report.get("extended", {}).get("total", {})
    predicted_masks = sorted((fault_root / "masks").rglob("*.png"))
    passed = (
        len(stems) == 2
        and len(set(stems)) == 2
        and uniqueness["checks"]["pred_mask_key_unique"]
        and len(predicted_masks) == 2
        and len({path.stem for path in predicted_masks}) == 2
        and run["returncode"] == 0
        and total.get("localization_all_qualified", {}).get("n") == 2
    )
    return {
        "passed": passed,
        "stems": stems,
        "predicted_masks": [str(path) for path in predicted_masks],
        "localization_n": total.get("localization_all_qualified", {}).get("n"),
        "uniqueness": uniqueness,
        "run": run,
    }


def branch_latency_warm(main_output: Path) -> dict:
    path = main_output / "latency_probe.json"
    if not path.is_file():
        return {"passed": False, "reason": "latency_probe.json missing"}
    document = json.loads(path.read_text(encoding="utf-8"))
    records = document.get("records", [])
    seconds = [float(record["seconds"]) for record in records]
    warm = seconds[1:] if len(seconds) > 1 else seconds
    warm_array = np.asarray(warm, dtype=np.float64)
    full_array = np.asarray(seconds, dtype=np.float64)
    passed = len(seconds) == 29 and len(warm) == 28
    return {
        "passed": passed,
        "n": len(seconds),
        "warm_n": len(warm),
        "warmup_seconds": seconds[0] if seconds else None,
        "full": {
            "mean": float(full_array.mean()),
            "p50": float(np.percentile(full_array, 50)),
            "p95": float(np.percentile(full_array, 95)),
            "min": float(full_array.min()),
            "max": float(full_array.max()),
        },
        "warm": {
            "mean": float(warm_array.mean()),
            "p50": float(np.percentile(warm_array, 50)),
            "p90": float(np.percentile(warm_array, 90)),
            "p95": float(np.percentile(warm_array, 95)),
            "min": float(warm_array.min()),
            "max": float(warm_array.max()),
        },
        "records": [
            {"index": record.get("index"), "image": record.get("image"), "seconds": record.get("seconds")}
            for record in records
        ],
    }


def build_batch64_suite(repo: Path, work_root: Path) -> dict:
    if work_root.exists():
        shutil.rmtree(work_root)
    au_dir = repo / "datasets" / "raw" / "test" / "casia1_au"
    tp_dir = repo / "datasets" / "raw" / "test" / "casia1_tp"
    au_paths = sorted(path for path in au_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    tp_pairs = load_listing(tp_dir / "casia1_tp.txt")
    exporter = adapt.DatasetExporter(
        dataset="batch64", out_root=work_root, prompt_seed=42, prompt_trial_seed=42
    )
    specs = ["tif", "png", "jpg"]
    for index in range(32):
        source = Image.open(choose_spaced(au_paths, 32)[index]).convert("RGB").resize(
            (832, 832), Image.Resampling.LANCZOS
        )
        extension = specs[index % 3]
        raw_path = work_root / "raw" / f"real_{index:02d}.{extension}"
        save_in_format(source, raw_path)
        exporter.add_sample(
            image=source,
            label="real",
            sample_id=f"real-{index:02d}",
            source_group_id=f"batch64-real-{index:02d}",
            original_path=str(raw_path),
            native_format=extension.upper().replace("JPG", "JPEG"),
            native_bytes=raw_path.stat().st_size,
        )
    for index in range(32):
        forged_path, mask_path = choose_spaced(tp_pairs, 32)[index]
        image = Image.open(forged_path).convert("RGB").resize((832, 832), Image.Resampling.LANCZOS)
        mask = Image.open(mask_path).convert("L").resize((832, 832), Image.Resampling.NEAREST)
        extension = specs[(index + 1) % 3]
        raw_path = work_root / "raw" / f"fake_{index:02d}.{extension}"
        save_in_format(image, raw_path)
        exporter.add_sample(
            image=image,
            label="fake",
            sample_id=f"fake-{index:02d}",
            source_group_id=f"batch64-fake-{index:02d}",
            original_path=str(raw_path),
            mask=mask,
            native_format=extension.upper().replace("JPG", "JPEG"),
            native_bytes=raw_path.stat().st_size,
        )
    summary = exporter.finalize()
    return {"summary": summary, "samples": len(exporter.meta_records)}


def branch_batch64_vram(repo: Path, work_root: Path, results_root: Path) -> dict:
    design = build_batch64_suite(repo, work_root)
    output_dir = results_root / "faults" / "batch64_output"
    if output_dir.exists():
        shutil.rmtree(output_dir)
    benchmark_path = results_root / "batch64_pipeline_benchmark.json"
    command = [
        sys.executable,
        str(Path(__file__).resolve().parent / "run_suite_pipeline.py"),
        "--repo",
        str(repo),
        "--suite-root",
        str(work_root / "832x"),
        "--datasets",
        "batch64_tp",
        "batch64_au",
        "--exp-name",
        "batch64_vram",
        "--output-dir",
        str(output_dir),
        "--mode",
        "cls_only",
        "--no-use-sam2",
        "--latency-probe",
        "0",
        "--batch-size",
        "64",
        "--bootstrap-n",
        "0",
        "--no-eval-strict",
        "--benchmark-json",
        str(benchmark_path),
    ]
    run = run_pipeline_subprocess(repo, command, results_root / "batch64_pipeline.log")
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8")) if benchmark_path.is_file() else {}
    agent = benchmark.get("stages", {}).get("agent", {})
    total_mib = 24564
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        ).stdout.strip()
        total_mib = int(output.splitlines()[0].strip())
    except Exception:
        pass
    peak = agent.get("peak_vram_mib")
    headroom = (total_mib - peak) if isinstance(peak, int) else None
    gpu_zero = benchmark.get("gpu_checks", {}).get("after_agent", {})
    passed = (
        run["returncode"] == 0
        and design["samples"] == 64
        and agent.get("status") == "ok"
        and isinstance(peak, int)
        and peak < total_mib
        and headroom is not None
        and headroom > 0
        and gpu_zero.get("zero") is True
        and sum(agent.get("result_counts", {}).values()) == 64
    )
    result = {
        "passed": passed,
        "samples": design["samples"],
        "batch_size": 64,
        "gpu_total_mib": total_mib,
        "agent_peak_vram_mib": peak,
        "headroom_mib": headroom,
        "agent_status": agent.get("status"),
        "gpu_zero_after": gpu_zero.get("zero"),
        "result_counts": agent.get("result_counts"),
        "benchmark": str(benchmark_path),
        "run": run,
    }
    shutil.rmtree(work_root, ignore_errors=True)
    shutil.rmtree(output_dir, ignore_errors=True)
    return result


def branch_synthetic_adapter(repo: Path, results_root: Path) -> dict:
    log_path = results_root / "adapter_selftest.log"
    run = run_pipeline_subprocess(
        repo,
        [
            sys.executable,
            str(Path(__file__).resolve().parent / "adapt_external_datasets.py"),
            "--self-test",
        ],
        log_path,
    )
    text = log_path.read_text(encoding="utf-8", errors="replace")
    passed = (
        run["returncode"] == 0
        and "[SELF-TEST] PASS" in text
        and "clean/degraded" in text
        and "OpenSDID rejects key without real/fake component" in text
        and "OpenSDID rejects non-integer string label" in text
        and "OpenSDID rejects real row with non-empty mask" in text
        and "OpenSDID rejects missing/under-quota strata by default" in text
        and "OpenSDID pixel/perceptual base-image clustering" in text
    )
    return {"passed": passed, "returncode": run["returncode"], "log": str(log_path), "log_tail": run["log_tail"]}


def run_cli_capture(cmd: list[str], cwd: Path, log_path: Path, env: dict | None = None) -> dict:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    effective_env = dict(env if env is not None else os.environ)
    effective_env["PATH"] = str(Path(sys.executable).resolve().parent) + os.pathsep + effective_env.get("PATH", "")
    effective_env.setdefault("PYTHONUNBUFFERED", "1")
    process = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=effective_env,
        capture_output=True,
        text=True,
        check=False,
    )
    combined = (process.stdout or "") + (process.stderr or "")
    log_path.write_text(combined, encoding="utf-8")
    return {
        "cmd": cmd,
        "returncode": process.returncode,
        "seconds": time.perf_counter() - start,
        "stderr_excerpt": (process.stderr or "").strip().splitlines()[-8:],
        "log": str(log_path),
    }


def branch_prompt_map_cli_rejections(
    repo: Path,
    work_root: Path,
    results_root: Path,
) -> dict:
    manifest_path = work_root / "832x" / "eval_dataset.json"
    prompt_map_path = work_root / "prompt_map.json"
    meta_path = work_root / "meta_manifest.jsonl"
    evidence_dir = results_root / "smoke_evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    fault_root = results_root / "faults" / "prompt_map_rejections"
    if fault_root.exists():
        shutil.rmtree(fault_root)
    fault_root.mkdir(parents=True)
    missing_map = fault_root / "missing_prompt_map.json"
    empty_map = fault_root / "empty_prompt_map.json"
    empty_map.write_text("{}", encoding="utf-8")
    prompt_map = json.loads(prompt_map_path.read_text(encoding="utf-8"))
    first_pair = sorted(prompt_map.keys())[0]
    incomplete_map = fault_root / "incomplete_prompt_map.json"
    incomplete_map.write_text(
        json.dumps({key: value for key, value in prompt_map.items() if key != first_pair}),
        encoding="utf-8",
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    subset = list(reversed(manifest))[:10]
    subset_items = []
    for item in subset:
        copy = dict(item)
        image = Path(copy["images"][0])
        copy["images"] = [
            str(image.resolve() if image.is_absolute() else (work_root / "832x" / image).resolve())
        ]
        stem = Path(copy["images"][0]).stem
        record = next(
            (
                json.loads(line)
                for line in meta_path.read_text(encoding="utf-8").splitlines()
                if line.strip() and json.loads(line).get("stem") == stem
            ),
            {},
        )
        pair_id = str(record.get("pair_id") or record.get("source_group_id") or "")
        trial_seed = str(record.get("prompt_trial_seed", 42))
        copy["_eval_user_prompt"] = prompt_map[pair_id][trial_seed]["prompt"]
        subset_items.append(copy)
    subset_manifest = fault_root / "subset_manifest.json"
    subset_manifest.write_text(json.dumps(subset_items, indent=2), encoding="utf-8")
    meta_by_stem = {}
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            meta_by_stem[record.get("stem")] = record
    subset_first_stem = Path(subset_items[0]["images"][0]).stem
    subset_first_meta = meta_by_stem.get(subset_first_stem, {})
    subset_first_pair = str(
        subset_first_meta.get("pair_id")
        or subset_first_meta.get("source_group_id")
        or ""
    )
    subset_first_seed = str(subset_first_meta.get("prompt_trial_seed", 42))

    def mutated_map(prompt_value, *, drop_pair: bool = False) -> dict:
        document = json.loads(json.dumps(prompt_map))
        if drop_pair:
            document.pop(subset_first_pair, None)
        else:
            document[subset_first_pair][subset_first_seed]["prompt"] = prompt_value
        return document

    incomplete_map.write_text(
        json.dumps(mutated_map(None, drop_pair=True)), encoding="utf-8"
    )
    numeric_map = fault_root / "numeric_prompt_map.json"
    numeric_map.write_text(json.dumps(mutated_map(123)), encoding="utf-8")
    whitespace_map = fault_root / "whitespace_prompt_map.json"
    whitespace_map.write_text(json.dumps(mutated_map("   ")), encoding="utf-8")
    conflict_map = fault_root / "conflict_prompt_map.json"
    conflict_map.write_text(
        json.dumps(mutated_map(prompt_map[subset_first_pair][subset_first_seed]["prompt"] + " [CONFLICT]")),
        encoding="utf-8",
    )
    locked_manifest_items = []
    for item in manifest:
        copy = dict(item)
        image = Path(copy["images"][0])
        image_abs = image.resolve() if image.is_absolute() else (work_root / "832x" / image).resolve()
        copy["images"] = [str(image_abs)]
        record = meta_by_stem.get(image_abs.stem, {})
        pair_id = str(record.get("pair_id") or record.get("source_group_id") or "")
        trial_seed = str(record.get("prompt_trial_seed", 42))
        copy["_eval_user_prompt"] = prompt_map[pair_id][trial_seed]["prompt"]
        locked_manifest_items.append(copy)
    locked_manifest = fault_root / "locked_manifest.json"
    locked_manifest.write_text(json.dumps(locked_manifest_items, indent=2), encoding="utf-8")

    pipeline_cases = (
        ("missing_file", missing_map, manifest_path),
        ("empty_object", empty_map, manifest_path),
        ("missing_sample_mapping", incomplete_map, manifest_path),
        ("numeric_prompt_value", numeric_map, manifest_path),
        ("whitespace_prompt_value", whitespace_map, manifest_path),
        ("manifest_lock_conflict", conflict_map, locked_manifest),
    )
    pipeline_results = {}
    for name, bad_map, case_manifest in pipeline_cases:
        output_dir = fault_root / f"pipeline_{name}"
        command = [
            sys.executable,
            str(Path(__file__).resolve().parent / "run_suite_pipeline.py"),
            "--repo",
            str(repo),
            "--suite-root",
            str(work_root / "832x"),
            "--manifest",
            str(case_manifest),
            "--datasets",
            "smoke_phase0_tp",
            "smoke_phase0_au",
            "--output-dir",
            str(output_dir),
            "--eval-only",
            "--reuse-output",
            "--prompt-map",
            str(bad_map),
            "--bootstrap-n",
            "0",
        ]
        pipeline_results[name] = run_cli_capture(
            command, repo, fault_root / f"pipeline_{name}.log"
        )

    fixed_cases = (
        ("missing_file", missing_map),
        ("empty_object", empty_map),
        ("missing_sample_mapping", incomplete_map),
        ("numeric_prompt_value", numeric_map),
        ("whitespace_prompt_value", whitespace_map),
        ("manifest_lock_conflict", conflict_map),
    )
    fixed_results = {}
    for name, bad_map in fixed_cases:
        output_dir = fault_root / f"fixed_{name}"
        command = [
            sys.executable,
            str(Path(__file__).resolve().parent / "run_fixed_prompt_inference.py"),
            "--repo",
            str(repo),
            "--manifest",
            str(subset_manifest),
            "--output_dir",
            str(output_dir),
            "--datasets",
            "smoke_phase0_tp",
            "smoke_phase0_au",
            "--skip-agent",
            "--prompt-map",
            str(bad_map),
            "--meta-manifest",
            str(meta_path),
        ]
        fixed_results[name] = run_cli_capture(
            command, repo, fault_root / f"fixed_{name}.log"
        )

    all_rejected = all(
        result["returncode"] != 0 for result in pipeline_results.values()
    ) and all(result["returncode"] != 0 for result in fixed_results.values())
    evidence = {
        "contract": (
            "missing/empty/incomplete/numeric/whitespace/conflicting --prompt-map "
            "must exit nonzero through real CLI subprocesses at both entry points"
        ),
        "pipeline": pipeline_results,
        "fixed_prompt_inference": fixed_results,
        "all_rejected": all_rejected,
    }
    evidence_path = evidence_dir / "prompt_map_cli_rejection.json"
    evidence_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "passed": all_rejected,
        "pipeline": pipeline_results,
        "fixed_prompt_inference": fixed_results,
        "evidence": str(evidence_path),
    }


def branch_gpu_idle_gate() -> dict:
    from unittest import mock

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run_suite_pipeline as pipeline

    def response(returncode: int, stdout: str = "", stderr: str = ""):
        return mock.Mock(returncode=returncode, stdout=stdout, stderr=stderr)

    def twenty_mib(cmd, **kwargs):
        if "--query-gpu=memory.used" in cmd:
            return response(0, "20\n")
        return response(0, "")

    def failed(cmd, **kwargs):
        return response(1, "", "simulated nvidia-smi failure")

    with mock.patch.object(pipeline.subprocess, "run", side_effect=twenty_mib):
        busy = pipeline.wait_gpu_zero(timeout=0.05)
    with mock.patch.object(pipeline.subprocess, "run", side_effect=failed):
        broken = pipeline.wait_gpu_zero(timeout=0.05)
    passed = (
        busy.get("zero") is False
        and busy.get("idle") is False
        and busy.get("query_ok") is True
        and busy.get("reason") == "gpu_not_idle"
        and busy.get("memory_mib") == 20
        and broken.get("zero") is False
        and broken.get("idle") is False
        and broken.get("query_ok") is False
        and broken.get("reason") == "gpu_query_failed"
        and bool(broken.get("errors"))
    )
    return {
        "passed": passed,
        "threshold_mib": pipeline.GPU_IDLE_MAX_MIB,
        "busy_20mib": busy,
        "query_failure": broken,
    }


def branch_stage1_exception_cleanup(
    repo: Path,
    work_root: Path,
    results_root: Path,
) -> dict:
    output_dir = results_root / "faults" / "stage1_injected_failure"
    if output_dir.exists():
        shutil.rmtree(output_dir)
    benchmark_path = results_root / "faults" / "stage1_injected_failure_benchmark.json"
    env = dict(os.environ)
    env["FVCR_STAGE1_RAISE_AFTER_START"] = "1"
    command = [
        sys.executable,
        str(Path(__file__).resolve().parent / "run_suite_pipeline.py"),
        "--repo",
        str(repo),
        "--suite-root",
        str(work_root / "832x"),
        "--manifest",
        str(work_root / "832x" / "eval_dataset.json"),
        "--datasets",
        "smoke_phase0_tp",
        "smoke_phase0_au",
        "--output-dir",
        str(output_dir),
        "--mode",
        "cls_only",
        "--no-use-sam2",
        "--bootstrap-n",
        "0",
        "--benchmark-json",
        str(benchmark_path),
        "--eval-strict",
    ]
    run = run_cli_capture(
        command,
        repo,
        results_root / "faults" / "stage1_injected_failure.log",
        env=env,
    )
    internal_benchmark_path = output_dir / "pipeline_benchmark.json"
    benchmark = (
        json.loads(internal_benchmark_path.read_text(encoding="utf-8"))
        if internal_benchmark_path.is_file()
        else (
            json.loads(benchmark_path.read_text(encoding="utf-8"))
            if benchmark_path.is_file()
            else {}
        )
    )
    stage = benchmark.get("stages", {}).get("tool_maps", {})
    stop = stage.get("stop_services", {})
    pgid = stop.get("pgid")
    remaining = []
    if pgid:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import run_suite_pipeline as pipeline

        remaining = pipeline.process_group_members(int(pgid))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run_suite_pipeline as pipeline

    gpu = pipeline.wait_gpu_zero(timeout=5.0)
    port_free = pipeline.wait_port_free(5000, timeout=5.0)
    passed = (
        run["returncode"] != 0
        and stage.get("status") == "error"
        and stop.get("gpu_zero") is True
        and not remaining
        and port_free
        and gpu.get("zero") is True
        and gpu.get("query_ok") is True
    )
    return {
        "passed": passed,
        "returncode": run["returncode"],
        "stage": stage,
        "pgid": pgid,
        "remaining_members": remaining,
        "port_5000_free": port_free,
        "gpu_after": gpu,
        "run": run,
    }


def branch_stage1_sigterm_cleanup(
    repo: Path,
    work_root: Path,
    results_root: Path,
) -> dict:
    """SIGTERM the pipeline while the Stage-1 generator is actually running.

    A copied suite (no tool maps, no cache signature) forces a real generator
    run.  The test locates ``generate_tool_maps.py`` as a child of the pipeline
    process, signals the parent, then verifies that the generator PGID and the
    tool-service PGID are both reaped, port 5000 is free, and the GPU is idle.
    """
    source_suite = work_root / "832x"
    fixture_root = results_root / "faults" / "stage1_sigterm_suite"
    if fixture_root.exists():
        shutil.rmtree(fixture_root)
    fixture_root.mkdir(parents=True)

    def ignore_copy(directory: str, names: list[str]) -> set[str]:
        ignored = set()
        path = Path(directory)
        for name in names:
            if name in ("tool_maps", "tool_map_cache_keys.json", "eval_dataset.with_prompts.json"):
                ignored.add(name)
            elif name.startswith("tool_maps_") and name.endswith(".json"):
                ignored.add(name)
        return ignored

    shutil.copytree(source_suite, fixture_root / "832x", ignore=ignore_copy)
    suite_root = fixture_root / "832x"
    manifest_path = suite_root / "eval_dataset.json"
    output_dir = results_root / "faults" / "stage1_sigterm_output"
    if output_dir.exists():
        shutil.rmtree(output_dir)
    benchmark_path = results_root / "faults" / "stage1_sigterm_benchmark.json"
    log_path = results_root / "faults" / "stage1_sigterm.log"
    command = [
        sys.executable,
        str(Path(__file__).resolve().parent / "run_suite_pipeline.py"),
        "--repo",
        str(repo),
        "--suite-root",
        str(suite_root),
        "--manifest",
        str(manifest_path),
        "--datasets",
        "smoke_phase0_tp",
        "smoke_phase0_au",
        "--output-dir",
        str(output_dir),
        "--mode",
        "cls_only",
        "--no-use-sam2",
        "--tool-workers",
        "1",
        "--bootstrap-n",
        "0",
        "--benchmark-json",
        str(benchmark_path),
        "--eval-strict",
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            command,
            cwd=str(repo),
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
    generator_pgid = None
    generator_pid = None
    deadline = time.time() + 240
    while time.time() < deadline and process.poll() is None:
        try:
            listing = subprocess.run(
                ["ps", "-eo", "pid=,ppid=,pgid=,command="],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            ).stdout
        except Exception:
            listing = ""
        for line in listing.splitlines():
            parts = line.strip().split(None, 3)
            if len(parts) < 4:
                continue
            try:
                pid, ppid, pgid = int(parts[0]), int(parts[1]), int(parts[2])
            except ValueError:
                continue
            if ppid == process.pid and "generate_tool_maps.py" in parts[3]:
                generator_pid, generator_pgid = pid, pgid
                break
        if generator_pgid is not None:
            break
        time.sleep(0.1)
    injected = False
    if generator_pgid is not None and process.poll() is None:
        os.kill(process.pid, signal.SIGTERM)
        injected = True
    try:
        returncode = process.wait(timeout=180)
    except subprocess.TimeoutExpired:
        process.kill()
        returncode = process.wait(timeout=30)
    internal_benchmark_path = output_dir / "pipeline_benchmark.json"
    benchmark = (
        json.loads(internal_benchmark_path.read_text(encoding="utf-8"))
        if internal_benchmark_path.is_file()
        else (
            json.loads(benchmark_path.read_text(encoding="utf-8"))
            if benchmark_path.is_file()
            else {}
        )
    )
    stages = benchmark.get("stages", {})
    stage = stages.get("tool_maps", {})
    stop = stage.get("stop_services", {})
    service_pgid = stop.get("pgid")
    child_groups = benchmark.get("stage1_process_cleanup", {}).get("child_groups", [])
    generator_report = next(
        (entry for entry in child_groups if entry.get("pgid") == generator_pgid),
        {},
    )
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run_suite_pipeline as pipeline

    generator_remaining = (
        pipeline.process_group_members(int(generator_pgid)) if generator_pgid else None
    )
    service_remaining = (
        pipeline.process_group_members(int(service_pgid)) if service_pgid else None
    )
    port_free = pipeline.wait_port_free(5000, timeout=10.0)
    gpu = pipeline.wait_gpu_zero(timeout=10.0)
    gpu_check = benchmark.get("gpu_checks", {}).get("after_tool_maps")
    passed = (
        injected
        and returncode != 0
        and generator_pgid is not None
        and bool(generator_report.get("alive_at_stop")) is True
        and generator_report.get("remaining_after_kill") == []
        and generator_report.get("zombie_after_kill") == []
        and generator_report.get("process_exitcode") is not None
        and generator_remaining == []
        and service_pgid is not None
        and service_remaining == []
        and stop.get("port_5000_released") is True
        and port_free
        and stop.get("gpu_zero") is True
        and isinstance(gpu_check, dict)
        and gpu_check.get("zero") is True
        and gpu_check.get("query_ok") is True
        and gpu_check.get("memory_mib", 999999) <= 10
        and not gpu_check.get("apps")
        and gpu.get("zero") is True
    )
    evidence = {
        "contract": (
            "SIGTERM during Stage-1 generator must reap generator PGID and "
            "tool-service PGID, release port 5000, and leave the GPU idle"
        ),
        "cmd": command,
        "injected": injected,
        "returncode": returncode,
        "generator_pid": generator_pid,
        "generator_pgid": generator_pgid,
        "generator_report": generator_report,
        "generator_remaining_members": generator_remaining,
        "service_pgid": service_pgid,
        "service_stop_report": stop,
        "service_remaining_members": service_remaining,
        "port_5000_free": port_free,
        "gpu_after": gpu,
        "gpu_check_after_tool_maps": gpu_check,
        "passed": passed,
        "log": str(log_path),
    }
    evidence_path = results_root / "smoke_evidence" / "stage1_sigterm_cleanup.json"
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    evidence["evidence"] = str(evidence_path)
    return evidence


def branch_tool_cache_unsigned_reuse_block(
    repo: Path,
    work_root: Path,
    results_root: Path,
) -> dict:
    """Old tool maps without a cache signature must block ordinary Stage 1."""
    source_manifest = work_root / "832x" / "eval_dataset.json"
    manifest = json.loads(source_manifest.read_text(encoding="utf-8"))
    fault_root = results_root / "faults" / "tool_cache_unsigned"
    if fault_root.exists():
        shutil.rmtree(fault_root)
    suite_root = fault_root / "832x"
    suite_root.mkdir(parents=True)
    manifest_path = suite_root / "eval_dataset.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    old_maps = []
    for item in manifest:
        image = Path(item["images"][0])
        dataset = item.get("dataset", "unknown")
        stem = image.stem
        for subdir, suffix in (("ELA", "_ELA.png"), ("FFT", "_FFT.png"), ("NPP", "_NPP.png")):
            path = suite_root / "tool_maps" / dataset / subdir / f"{stem}{suffix}"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"stale-tool-map-without-signature")
            old_maps.append(str(path))
    cache_path = suite_root / "tool_map_cache_keys.json"
    output_dir = fault_root / "output"
    command = [
        sys.executable,
        str(Path(__file__).resolve().parent / "run_suite_pipeline.py"),
        "--repo",
        str(repo),
        "--suite-root",
        str(suite_root),
        "--manifest",
        str(manifest_path),
        "--datasets",
        "smoke_phase0_tp",
        "smoke_phase0_au",
        "--output-dir",
        str(output_dir),
        "--bootstrap-n",
        "0",
    ]
    run = run_cli_capture(command, repo, fault_root / "unsigned_reuse.log")
    key_written = cache_path.is_file()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run_suite_pipeline as pipeline

    service_started = not pipeline.wait_port_free(5000, timeout=2.0)
    # The explicit force path must delete every old map/index/cache artefact.
    force_fixture = fault_root / "force_cleanup_fixture"
    force_suite = force_fixture / "832x"
    force_suite.mkdir(parents=True)
    (force_suite / "tool_maps" / "dummy").mkdir(parents=True)
    (force_suite / "tool_maps" / "dummy" / "map.png").write_bytes(b"old")
    (force_suite / "tool_maps_ELA.json").write_text("[]", encoding="utf-8")
    (force_suite / "tool_map_cache_keys.json").write_text("{}", encoding="utf-8")
    force_cleanup = pipeline.clear_tool_map_artifacts(force_suite, force_suite / "tool_maps")
    force_cleared = (
        not (force_suite / "tool_maps" / "dummy" / "map.png").exists()
        and not (force_suite / "tool_maps_ELA.json").exists()
        and not (force_suite / "tool_map_cache_keys.json").exists()
        and (force_suite / "tool_maps").is_dir()
    )
    passed = (
        run["returncode"] != 0
        and not key_written
        and not service_started
        and len(old_maps) == len(manifest) * 3
        and force_cleared
        and any(
            "without tool_map_cache_keys.json" in line
            for line in run.get("stderr_excerpt", [])
        )
    )
    evidence_path = results_root / "smoke_evidence" / "tool_cache_unsigned_reuse_block.json"
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence = {
        "contract": (
            "ordinary Stage 1 must block and must not write a new cache key when "
            "old tool maps exist without tool_map_cache_keys.json; explicit "
            "--force-regenerate-tool-maps clears old maps/indices"
        ),
        "old_tool_map_count": len(old_maps),
        "old_tool_maps_sample": old_maps[:3],
        "cache_key_written": key_written,
        "service_port_bound_after_run": service_started,
        "run": run,
        "force_cleanup": force_cleanup,
        "force_cleared": force_cleared,
        "passed": passed,
        "evidence": str(evidence_path),
    }
    evidence_path.write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return evidence


def branch_tool_cache_tamper(
    repo: Path,
    work_root: Path,
    results_root: Path,
) -> dict:
    suite_root = work_root / "832x"
    cache_path = suite_root / "tool_map_cache_keys.json"
    if not cache_path.is_file():
        return {"passed": False, "reason": "tool_map_cache_keys.json missing"}
    cache_document = json.loads(cache_path.read_text(encoding="utf-8"))
    entry = cache_document["entries"][0]
    tool_map_path = Path(entry["tool_map_path"])
    cache_backup = cache_path.read_bytes()
    tool_map_backup = tool_map_path.read_bytes() if tool_map_path.is_file() else None
    fault_root = results_root / "faults" / "tool_cache_tamper"
    if fault_root.exists():
        shutil.rmtree(fault_root)
    fault_root.mkdir(parents=True)
    base_cmd = [
        sys.executable,
        str(Path(__file__).resolve().parent / "run_suite_pipeline.py"),
        "--repo",
        str(repo),
        "--suite-root",
        str(suite_root),
        "--manifest",
        str(suite_root / "eval_dataset.json"),
        "--datasets",
        "smoke_phase0_tp",
        "smoke_phase0_au",
        "--eval-only",
        "--skip-tool-maps",
        "--reuse-output",
        "--bootstrap-n",
        "0",
    ]
    results = {}
    try:
        tampered = json.loads(json.dumps(cache_document))
        tampered["entries"][0]["input_pixel_sha256"] = "0" * 64
        cache_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
        results["cache_key_tamper"] = run_cli_capture(
            base_cmd + ["--output-dir", str(fault_root / "cache_key_output")],
            repo,
            fault_root / "cache_key_tamper.log",
        )
        cache_path.write_bytes(cache_backup)
        if tool_map_backup is not None:
            tool_map_path.write_bytes(tool_map_backup + b"\x00tampered")
            results["tool_file_tamper"] = run_cli_capture(
                base_cmd + ["--output-dir", str(fault_root / "tool_file_output")],
                repo,
                fault_root / "tool_file_tamper.log",
            )
    finally:
        cache_path.write_bytes(cache_backup)
        if tool_map_backup is not None:
            tool_map_path.write_bytes(tool_map_backup)
    restored_ok = (
        hashlib_sha256(cache_path.read_bytes()) == hashlib_sha256(cache_backup)
        and (
            tool_map_backup is None
            or hashlib_sha256(tool_map_path.read_bytes()) == hashlib_sha256(tool_map_backup)
        )
    )
    passed = (
        len(results) == 2
        and all(result["returncode"] != 0 for result in results.values())
        and restored_ok
    )
    evidence_path = results_root / "smoke_evidence" / "tool_cache_tamper_block.json"
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(
        json.dumps(
            {"passed": passed, "results": results, "restored": restored_ok},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return {"passed": passed, "results": results, "restored": restored_ok, "evidence": str(evidence_path)}


def hashlib_sha256(payload: bytes) -> str:
    import hashlib

    return hashlib.sha256(payload).hexdigest()


def branch_native_gt_diagnostics(repo: Path, results_root: Path) -> dict:
    fault_root = results_root / "faults" / "native_gt_diagnostics"
    if fault_root.exists():
        shutil.rmtree(fault_root)
    (fault_root / "results").mkdir(parents=True)
    (fault_root / "masks").mkdir(parents=True)
    exporter = adapt.DatasetExporter(
        dataset="native_gt",
        out_root=fault_root / "suite",
        prompt_seed=None,
    )
    # Find a 2x2 native target that vanishes under the 832 NEAREST resize.
    width = height = 2000
    vanish_position = None
    for position in ((4, 4), (10, 10), (100, 100), (500, 500), (1000, 1000)):
        x, y = position
        probe = np.zeros((height, width), dtype=np.uint8)
        probe[y:y + 2, x:x + 2] = 255
        resized = np.asarray(
            Image.fromarray(probe).resize((832, 832), resample=Image.Resampling.NEAREST)
        ) > 127
        if resized.sum() == 0:
            vanish_position = position
            break
    if vanish_position is None:
        return {"passed": False, "reason": "no 2x2 target vanishes at 832"}
    x, y = vanish_position
    native_mask = np.zeros((height, width), dtype=np.uint8)
    native_mask[y:y + 2, x:x + 2] = 255
    image_array = np.full((height, width, 3), 128, dtype=np.uint8)
    image_array[y:y + 2, x:x + 2] = 255
    image = Image.fromarray(image_array)
    mask = Image.fromarray(native_mask)
    record = exporter.add_sample(
        image=image,
        label="fake",
        sample_id="native-vanished-2x2",
        source_group_id="native-vanished-group",
        original_path=None,
        mask=mask,
        native_format="PNG",
        native_bytes=None,
    )
    exporter.finalize()
    if record["mask_audit"]["at_832_foreground_pixels"] != 0:
        return {
            "passed": False,
            "reason": "target did not vanish",
            "mask_audit": record["mask_audit"],
        }
    dataset = record["exported_path"].split("/")[0]
    stem = record["stem"]
    # Choose a 1-2 px 832 prediction whose linear native mapping overlaps the
    # 2x2 native GT after rounding.
    predicted_832_box = [
        int(round(x * 832 / width)),
        int(round(y * 832 / height)),
        int(round((x + 2) * 832 / width)),
        int(round((y + 2) * 832 / height)),
    ]
    if predicted_832_box[2] <= predicted_832_box[0]:
        predicted_832_box[2] = predicted_832_box[0] + 1
    if predicted_832_box[3] <= predicted_832_box[1]:
        predicted_832_box[3] = predicted_832_box[1] + 1

    def normalized_for_832(value: int) -> int:
        # Invert int(n * 0.832) == value for an integer 0-1000 token.
        for candidate in range(0, 1001):
            if int(candidate * 0.832) == value:
                return candidate
        return min(1000, int(value / 0.832) + 1)

    answer_box = [normalized_for_832(value) for value in predicted_832_box]
    answer = (
        f"<answer>fake, <|box_start|>({answer_box[0]},{answer_box[1]}),"
        f"({answer_box[2]},{answer_box[3]})<|box_end|></answer>"
    )
    manifest = [
        {
            "images": [record["image"]],
            "dataset": dataset,
            "is_tampered": True,
            "bbox_objects": {"bbox": []},
            "mask_path": record["gt_mask_path"],
        }
    ]
    results = [
        {
            "images": [record["image"]],
            "dataset": dataset,
            "is_tampered": True,
            "bbox_objects": {"bbox": []},
            "messages": [
                {"role": "user", "content": "native diag"},
                {"role": "assistant", "content": answer},
            ],
        }
    ]
    (fault_root / "results" / f"{dataset}.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    (fault_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    mask_dir = fault_root / "masks" / dataset
    mask_dir.mkdir(parents=True, exist_ok=True)
    pred_mask = np.zeros((832, 832), dtype=np.uint8)
    pred_mask[
        predicted_832_box[1]:predicted_832_box[3],
        predicted_832_box[0]:predicted_832_box[2],
    ] = 255
    Image.fromarray(pred_mask).save(mask_dir / f"{stem}.png")
    run = run_extended_eval_command(
        repo,
        fault_root / "results",
        fault_root / "manifest.json",
        fault_root / "masks",
        fault_root / "eval",
        meta_manifest=fault_root / "suite" / "meta_manifest.jsonl",
        strict=True,
    )
    report = load_report(fault_root / "eval")
    total = report.get("extended", {}).get("total", {})
    sample = load_per_sample(fault_root / "eval").get(stem, {})
    extended = sample.get("extended", {})
    official = sample.get("official", {})
    native_agg = total.get("localization_native_diagnostic", {})
    vanished_ok = (
        run["returncode"] == 0
        and extended.get("gt_vanished_after_832_resize") is True
        and extended.get("invalid_native_gt") is False
        and extended.get("bucket") != "B1_exec_or_parse_error"
        and official.get("pixel_iou") == 0.0
        and official.get("pixel_f1") == 0.0
        and effective_native_bbox(extended) > 0.0
        and native_agg.get("n") == 1
        and native_agg.get("BBox_IoU", 0.0) > 0.0
        and total.get("gt_vanished_after_832_resize_n") == 1
    )

    # Second fixture: native GT itself is all-black -> true execution fault.
    black_exporter = adapt.DatasetExporter(
        dataset="native_black",
        out_root=fault_root / "black_suite",
        prompt_seed=None,
    )
    black_image = Image.fromarray(np.full((2000, 2000, 3), 64, dtype=np.uint8))
    black_mask = Image.fromarray(np.zeros((2000, 2000), dtype=np.uint8))
    black_record = black_exporter.add_sample(
        image=black_image,
        label="fake",
        sample_id="native-black-gt",
        source_group_id="native-black-group",
        original_path=None,
        mask=black_mask,
        native_format="PNG",
        native_bytes=None,
    )
    black_exporter.finalize()
    black_dataset = black_record["exported_path"].split("/")[0]
    black_stem = black_record["stem"]
    black_manifest = [
        {
            "images": [black_record["image"]],
            "dataset": black_dataset,
            "is_tampered": True,
            "bbox_objects": {"bbox": []},
            "mask_path": black_record["gt_mask_path"],
        }
    ]
    black_results = [
        {
            "images": [black_record["image"]],
            "dataset": black_dataset,
            "is_tampered": True,
            "bbox_objects": {"bbox": []},
            "messages": [
                {"role": "user", "content": "native black"},
                {"role": "assistant", "content": "<answer>fake, <|box_start|>(1,1),(2,2)<|box_end|></answer>"},
            ],
        }
    ]
    (fault_root / "black_results").mkdir(parents=True, exist_ok=True)
    (fault_root / "black_results" / f"{black_dataset}.json").write_text(
        json.dumps(black_results, indent=2), encoding="utf-8"
    )
    (fault_root / "black_manifest.json").write_text(
        json.dumps(black_manifest, indent=2), encoding="utf-8"
    )
    black_mask_dir = fault_root / "black_masks" / black_dataset
    black_mask_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pred_mask).save(black_mask_dir / f"{black_stem}.png")
    black_run = run_extended_eval_command(
        repo,
        fault_root / "black_results",
        fault_root / "black_manifest.json",
        fault_root / "black_masks",
        fault_root / "black_eval",
        meta_manifest=fault_root / "black_suite" / "meta_manifest.jsonl",
        strict=True,
    )
    black_report = load_report(fault_root / "black_eval")
    black_total = black_report.get("extended", {}).get("total", {})
    black_sample = load_per_sample(fault_root / "black_eval").get(black_stem, {})
    black_extended = black_sample.get("extended", {})
    black_ok = (
        black_run["returncode"] == 2
        and black_extended.get("invalid_native_gt") is True
        and black_extended.get("bucket") == "B1_exec_or_parse_error"
        and str(black_extended.get("bucket_reason") or "").startswith("invalid_gt_mask")
        and black_report.get("execution_fault_blocking", {}).get("blocked") is True
        and black_total.get("invalid_native_gt_n") == 1
    )
    evidence = {
        "vanished_native_gt": {
            "passed": vanished_ok,
            "native_size": [width, height],
            "target_position": [x, y],
            "at_832_foreground_pixels": record["mask_audit"]["at_832_foreground_pixels"],
            "native_diag_bboxes": record.get("native_diag_bboxes"),
            "answer": answer,
            "report": {
                "returncode": run["returncode"],
                "official": official,
                "extended": {
                    key: extended.get(key)
                    for key in (
                        "gt_vanished_after_832_resize",
                        "invalid_native_gt",
                        "bucket",
                        "bucket_reason",
                        "bbox_iou",
                        "native_diag_bbox_iou",
                        "native_diag_pixel_f1",
                        "native_diag_pixel_iou",
                    )
                },
                "native_aggregate": native_agg,
            },
        },
        "native_black_gt": {
            "passed": black_ok,
            "returncode": black_run["returncode"],
            "extended": {
                key: black_extended.get(key)
                for key in ("invalid_native_gt", "bucket", "bucket_reason")
            },
            "blocking": black_report.get("execution_fault_blocking"),
        },
    }
    evidence_path = results_root / "smoke_evidence" / "native_gt_diagnostics.json"
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "passed": bool(vanished_ok and black_ok),
        "vanished": evidence["vanished_native_gt"],
        "native_black": evidence["native_black_gt"],
        "evidence": str(evidence_path),
    }


def effective_native_bbox(extended: dict) -> float:
    value = extended.get("native_diag_bbox_iou")
    return float(value) if value is not None else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("/root/autodl-tmp/ForgeryVCR"))
    parser.add_argument("--work-root", type=Path, default=Path("/root/autodl-tmp/ForgeryVCR/datasets/test_suites/smoke_phase0"))
    parser.add_argument("--aigc-work-root", type=Path, default=Path("/root/autodl-tmp/ForgeryVCR/datasets/test_suites/smoke_phase0_aigc"))
    parser.add_argument("--results-root", type=Path, default=Path("/root/autodl-tmp/ForgeryVCR/results/phase0"))
    parser.add_argument("--main-output", type=Path, default=Path("/root/autodl-tmp/ForgeryVCR/inference_outputs/smoke_phase0"))
    parser.add_argument("--aigc-output", type=Path, default=Path("/root/autodl-tmp/ForgeryVCR/inference_outputs/smoke_phase0_aigc"))
    parser.add_argument("--bootstrap-n", type=int, default=100)
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()
    repo = args.repo.resolve()
    results_root = args.results_root.resolve()
    results_root.mkdir(parents=True, exist_ok=True)
    args.work_root = args.work_root.resolve()
    args.aigc_work_root = args.aigc_work_root.resolve()
    args.main_output = args.main_output.resolve()
    args.aigc_output = args.aigc_output.resolve()

    document: dict = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "repo": str(repo),
            "work_root": str(args.work_root),
            "aigc_work_root": str(args.aigc_work_root),
            "results_root": str(results_root),
            "main_output": str(args.main_output),
            "aigc_output": str(args.aigc_output),
            "bootstrap_n": args.bootstrap_n,
        },
        "disk": {"before": disk_snapshot()},
        "branches": {},
        "pipeline": {},
        "timings": {},
        "failures": [],
    }

    def mark(name: str, payload: dict) -> None:
        document["branches"][name] = payload
        if not payload.get("passed", False):
            document["failures"].append(name)
        print(f"[BRANCH] {name}: passed={payload.get('passed')}")

    # Build both suites (CPU only).
    design = build_main_suite(repo, args.work_root)
    document["smoke_design"] = design
    document["disk"]["after_main_suite_build"] = disk_snapshot()
    aigc_design = build_aigc_suite(repo, args.aigc_work_root)
    document["aigc_design"] = aigc_design
    document["disk"]["after_aigc_suite_build"] = disk_snapshot()

    # Main real pipeline: tool maps -> agent -> latency probe -> SAM2 -> eval.
    main_cmd = [
        sys.executable,
        str(Path(__file__).resolve().parent / "run_suite_pipeline.py"),
        "--repo",
        str(repo),
        "--suite-root",
        str(args.work_root / "832x"),
        "--datasets",
        "smoke_phase0_tp",
        "smoke_phase0_au",
        "--exp-name",
        "smoke_phase0",
        "--output-dir",
        str(args.main_output),
        "--mode",
        "localization",
        "--use-sam2",
        "--latency-probe",
        "-1",
        "--bootstrap-n",
        str(args.bootstrap_n),
        "--benchmark-json",
        str(results_root / "smoke_pipeline_benchmark.json"),
    ]
    main_run = run_pipeline_subprocess(repo, main_cmd, results_root / "smoke_main_pipeline.log")
    main_benchmark_path = args.main_output / "pipeline_benchmark.json"
    main_benchmark = (
        json.loads(main_benchmark_path.read_text(encoding="utf-8"))
        if main_benchmark_path.is_file()
        else {}
    )
    document["pipeline"]["main"] = main_benchmark
    document["pipeline"]["main_run"] = main_run
    main_ok = (
        main_run["returncode"] == 0
        and main_benchmark.get("stages", {}).get("agent", {}).get("status") == "ok"
        and main_benchmark.get("stages", {}).get("sam2", {}).get("status") == "ok"
        and main_benchmark.get("stages", {}).get("extended_eval", {}).get("status") == "ok"
    )
    document["disk"]["after_main_run"] = disk_snapshot()

    # Branch 1: real-run confusion + controlled TP/FN/FP/TN.
    main_report_path = args.main_output / "extended_eval" / "diag_report.json"
    main_report = (
        json.loads(main_report_path.read_text(encoding="utf-8"))
        if main_report_path.is_file()
        else {}
    )
    main_total = main_report.get("extended", {}).get("total", {})
    controlled = controlled_branch_test(repo, args.work_root, args.main_output, results_root)
    branch1_passed = bool(main_ok and controlled.get("passed"))
    mark(
        "1_normal_tp_fn_fp_tn_and_unique_stems",
        {
            "passed": branch1_passed,
            "real_run_confusion": {
                "TP": main_total.get("TP"),
                "FP": main_total.get("FP"),
                "TN": main_total.get("TN"),
                "FN": main_total.get("FN"),
                "invalid_count": main_total.get("invalid_count"),
                "samples": main_total.get("samples"),
            },
            "controlled": controlled,
            "unique_stem_check": design["summary"]["stem_collisions_resolved"] == 0,
        },
    )

    # Branch 2: identical source basenames.
    meta_by_stem = {}
    for line in (args.work_root / "meta_manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            meta_by_stem[record.get("stem")] = record
    dup_records = [
        record
        for record in meta_by_stem.values()
        if record.get("sample_id") in ("dup-real", "dup-fake")
    ]
    stems = [record["stem"] for record in dup_records]
    tool_paths = []
    for record in dup_records:
        dataset = "smoke_phase0_tp" if record["label"] == "fake" else "smoke_phase0_au"
        for tool, suffix in (("ELA", "_ELA.png"), ("FFT", "_FFT.png"), ("NPP", "_NPP.png")):
            tool_paths.append(
                args.work_root / "832x" / "tool_maps" / dataset / tool / f"{record['stem']}{suffix}"
            )
    masks = []
    if (args.main_output / "pred_masks").is_dir():
        for record in dup_records:
            for candidate in (args.main_output / "pred_masks").rglob(f"{record['stem']}.png"):
                masks.append(candidate)
    dup_passed = (
        len(stems) == 2
        and len(set(stems)) == 2
        and all(path.is_file() for path in tool_paths)
        and len({str(path) for path in tool_paths}) == len(tool_paths)
    )
    mark(
        "2_duplicate_source_basenames",
        {
            "passed": dup_passed,
            "source_basenames": [Path(record["original_path"]).name for record in dup_records],
            "stems": stems,
            "tool_maps": [str(path) for path in tool_paths],
            "pred_masks": [str(path) for path in masks],
            "distinct_pred_mask_count": len({path.stem for path in masks}),
        },
    )

    # Branch 3: tiny GT mask.
    tiny_meta = design.get("tiny_mask") or {}
    mask_audit = tiny_meta.get("mask_audit", {})
    tiny_passed = (
        bool(mask_audit.get("official_filter_dropped")) is True
        and mask_audit.get("at_832_foreground_pixels", 0) == 9
        and bool(mask_audit.get("at_832_diagnostic_bboxes"))
        and mask_audit.get("at_832_official_bboxes") == []
    )
    mark(
        "3_tiny_gt_mask_official_filter_vs_diagnostic",
        {
            "passed": tiny_passed,
            "sample": tiny_meta.get("stem"),
            "official_filter_dropped": mask_audit.get("official_filter_dropped"),
            "foreground_pixels_832": mask_audit.get("at_832_foreground_pixels"),
            "official_bboxes_832": mask_audit.get("at_832_official_bboxes"),
            "diagnostic_bboxes_832": mask_audit.get("at_832_diagnostic_bboxes"),
        },
    )

    # Branch 4: full-image AIGC classification-only.
    aigc_cmd = [
        sys.executable,
        str(Path(__file__).resolve().parent / "run_suite_pipeline.py"),
        "--repo",
        str(repo),
        "--suite-root",
        str(args.aigc_work_root / "832x"),
        "--datasets",
        "smoke_aigc",
        "--exp-name",
        "smoke_phase0_aigc",
        "--output-dir",
        str(args.aigc_output),
        "--mode",
        "cls_only",
        "--no-use-sam2",
        "--latency-probe",
        "0",
        "--bootstrap-n",
        "0",
        "--benchmark-json",
        str(results_root / "smoke_aigc_pipeline_benchmark.json"),
    ]
    aigc_run = run_pipeline_subprocess(repo, aigc_cmd, results_root / "smoke_aigc_pipeline.log")
    aigc_benchmark_path = args.aigc_output / "pipeline_benchmark.json"
    aigc_benchmark = (
        json.loads(aigc_benchmark_path.read_text(encoding="utf-8"))
        if aigc_benchmark_path.is_file()
        else {}
    )
    aigc_report_path = args.aigc_output / "extended_eval" / "diag_report.json"
    aigc_report = (
        json.loads(aigc_report_path.read_text(encoding="utf-8"))
        if aigc_report_path.is_file()
        else {}
    )
    aigc_total = aigc_report.get("extended", {}).get("total", {})
    aigc_passed = (
        aigc_run["returncode"] == 0
        and aigc_benchmark.get("stages", {}).get("agent", {}).get("status") == "ok"
        and aigc_benchmark.get("stages", {}).get("sam2", {}).get("status") == "skipped"
        and aigc_benchmark.get("stages", {}).get("extended_eval", {}).get("status") == "ok"
        and aigc_total.get("localization_all_qualified", {}).get("Pixel_F1") is None
        and aigc_total.get("localization_all_qualified", {}).get("n") == 0
    )
    document["pipeline"]["aigc"] = aigc_benchmark
    document["pipeline"]["aigc_run"] = aigc_run
    document["disk"]["after_aigc_run"] = disk_snapshot()
    mark(
        "4_full_image_aigc_cls_only_no_sam2",
        {
            "passed": aigc_passed,
            "confusion": {
                "TP": aigc_total.get("TP"),
                "FP": aigc_total.get("FP"),
                "TN": aigc_total.get("TN"),
                "FN": aigc_total.get("FN"),
                "invalid_count": aigc_total.get("invalid_count"),
            },
            "localization_all_qualified": aigc_total.get("localization_all_qualified"),
            "model_box_rate": {
                "returned_bbox_count": aigc_total.get("model_returned_bbox_count"),
                "returned_bbox_rate": aigc_total.get("model_returned_bbox_rate"),
                "mean_returned_bbox_count": aigc_total.get("mean_returned_bbox_count"),
                "mean_returned_bbox_area_ratio": aigc_total.get("mean_returned_bbox_area_ratio"),
            },
            "sam2_stage": aigc_benchmark.get("stages", {}).get("sam2"),
            "run": aigc_run,
        },
    )

    # Branch 5: missing SAM2 mask file.
    missing_mask = branch5_missing_mask(repo, results_root)
    mark("5_missing_sam2_mask_blocked", missing_mask)

    # Branch 6: missing tool map.
    missing_tool = branch6_missing_tool_map(repo, args.work_root, results_root)
    mark("6_missing_tool_map_detected", missing_tool)

    # Branch 7: fixed-prompt lock under manifest reorder + subset.
    prompt_lock = branch_fixed_prompt_lock(repo, args.work_root, args.main_output, results_root)
    mark("7_fixed_prompt_lock_shuffle_subset", prompt_lock)

    # Branch 8: unreadable/corrupted SAM2 mask blocks in B1 and propagates.
    unreadable = branch_unreadable_sam2_mask(repo, results_root)
    mark("8_unreadable_sam2_mask_blocked", unreadable)

    # Branch 9: missing inference result blocks.
    missing_result = branch_missing_result(repo, results_root)
    mark("9_missing_inference_result_blocked", missing_result)

    # Branch 10: .jpg/.png same stem collision rejection.
    stem_collision = branch_extension_stem_collision(
        repo, results_root, results_root / "faults" / "stem_collision"
    )
    mark("10_jpg_png_stem_collision_rejected", stem_collision)

    # Branch 11: tiny GT official vs diagnostic double scoring.
    tiny_diag = branch_tiny_diag_scoring(repo, args.work_root, results_root)
    mark("11_tiny_gt_diagnostic_scoring", tiny_diag)

    # Branch 12: cls_only fake without bbox is CLS_TP, never B5.
    cls_tp = branch_cls_only_cls_tp(repo, results_root)
    mark("12_cls_only_cls_tp_not_b5", cls_tp)

    # Branch 13: two fake images with the same source basename.
    two_fake = branch_two_fake_same_name(
        repo, results_root, results_root / "faults" / "two_fake_temp"
    )
    mark("13_two_fake_same_name_independent_masks", two_fake)

    # Branch 14: full 29-image latency list + warm statistics.
    latency = branch_latency_warm(args.main_output)
    mark("14_latency_29_warm_p50_p95", latency)

    # Branch 15: synthetic clean/degraded adapter (real + fake).
    synthetic = branch_synthetic_adapter(repo, results_root)
    mark("15_synthetic_clean_degraded_adapter", synthetic)

    # Branch 16: batch_size=64 VRAM capacity acceptance.
    batch64 = branch_batch64_vram(
        repo,
        results_root / "faults" / "batch64_suite",
        results_root,
    )
    mark("16_batch64_vram_capacity", batch64)
    document["disk"]["after_batch64"] = disk_snapshot()

    # Branch 18: real CLI rejection of missing/empty/incomplete prompt maps.
    prompt_rejections = branch_prompt_map_cli_rejections(repo, args.work_root, results_root)
    mark("18_prompt_map_missing_empty_incomplete_rejected", prompt_rejections)

    # Branch 19: GPU idle gate is <=10 MiB and query failure is fatal/non-idle.
    gpu_gate = branch_gpu_idle_gate()
    mark("19_gpu_idle_gate_10mib_and_query_failure", gpu_gate)

    # Branch 20: Stage-1 injected exception still reclaims the owned PGID.
    stage1_cleanup = branch_stage1_exception_cleanup(repo, args.work_root, results_root)
    mark("20_stage1_exception_pgid_cleanup", stage1_cleanup)

    # Branch 23: real SIGTERM while the Stage-1 generator is running.
    stage1_sigterm = branch_stage1_sigterm_cleanup(repo, args.work_root, results_root)
    mark("23_stage1_sigterm_generator_cleanup", stage1_sigterm)

    # Branch 21: tampered tool cache key/file blocks cached reuse.
    cache_tamper = branch_tool_cache_tamper(repo, args.work_root, results_root)
    mark("21_tool_cache_tamper_blocked", cache_tamper)

    # Branch 24: unsigned old tool maps block ordinary Stage 1 (no silent reuse).
    unsigned_reuse = branch_tool_cache_unsigned_reuse_block(
        repo, args.work_root, results_root
    )
    mark("24_tool_cache_unsigned_reuse_blocked", unsigned_reuse)

    # Branch 22: native-resolution GT diagnostics vs true invalid native GT.
    native_gt = branch_native_gt_diagnostics(repo, results_root)
    mark("22_native_resolution_gt_diagnostics", native_gt)

    # Tool-map cache key contract (input pixel SHA + tool + version + params).
    main_benchmark_tool_cache = main_benchmark.get("tool_cache_keys", {})
    tool_cache_passed = (
        main_benchmark_tool_cache.get("entries_total") == 29 * 3
        and main_benchmark_tool_cache.get("unique_cache_keys") == 29 * 3
    )
    mark(
        "17_tool_map_cache_key_contract",
        {
            "passed": tool_cache_passed,
            **main_benchmark_tool_cache,
        },
    )

    # Shortcut baseline on the smoke meta manifest.
    shortcut_output = results_root / "smoke_shortcut_baseline.json"
    shortcut_cmd = [
        sys.executable,
        str(Path(__file__).resolve().parent / "shortcut_baseline.py"),
        "--meta-manifest",
        str(args.work_root / "meta_manifest.jsonl"),
        "--output",
        str(shortcut_output),
        "--n-splits",
        "5",
    ]
    shortcut_run = run_pipeline_subprocess(repo, shortcut_cmd, results_root / "smoke_shortcut.log")
    document["shortcut_baseline"] = {
        "run": shortcut_run,
        "report": str(shortcut_output),
        "document": (
            json.loads(shortcut_output.read_text(encoding="utf-8"))
            if shortcut_output.is_file()
            else None
        ),
    }

    # Timings / disk breakdown.
    main_stages = main_benchmark.get("stages", {})
    latency = (
        main_stages.get("latency_probe", {}).get("latency")
        or {}
    )
    document["timings"] = {
        "tool_maps_seconds": main_stages.get("tool_maps", {}).get("seconds"),
        "agent_seconds": main_stages.get("agent", {}).get("seconds"),
        "sam2_seconds": main_stages.get("sam2", {}).get("seconds"),
        "extended_eval_seconds": main_stages.get("extended_eval", {}).get("seconds"),
        "agent_samples_per_second": main_stages.get("agent", {}).get("throughput_samples_per_s"),
        "agent_mean_seconds_per_sample": main_stages.get("agent", {}).get("mean_seconds_per_sample"),
        "single_image_latency": latency,
        "peak_vram_mib": {
            "tool_maps": main_stages.get("tool_maps", {}).get("peak_vram_mib"),
            "agent": main_stages.get("agent", {}).get("peak_vram_mib"),
            "sam2": main_stages.get("sam2", {}).get("peak_vram_mib"),
            "aigc_agent": aigc_benchmark.get("stages", {}).get("agent", {}).get("peak_vram_mib"),
        },
    }
    n_main = design["summary"]["samples"]
    n_aigc = aigc_design["samples"]
    original_bytes = directory_size(args.work_root / "native")
    suite_832_total = directory_size(args.work_root / "832x")
    tool_map_bytes = directory_size(args.work_root / "832x" / "tool_maps")
    at_832_bytes = max(0, suite_832_total - tool_map_bytes)
    pred_mask_bytes = directory_size(args.main_output / "pred_masks")
    document["disk"]["breakdown"] = {
        "main_samples": n_main,
        "aigc_samples": n_aigc,
        "original_bytes_total": original_bytes,
        "original_bytes_per_image": original_bytes / max(1, n_main),
        "at_832_bytes_total": at_832_bytes,
        "at_832_bytes_per_image": at_832_bytes / max(1, n_main),
        "three_tool_maps_bytes_total": tool_map_bytes,
        "three_tool_maps_bytes_per_image": tool_map_bytes / max(1, n_main),
        "pred_masks_bytes_total": pred_mask_bytes,
        "pred_masks_bytes_per_image": pred_mask_bytes / max(1, n_main),
        "results_output_bytes_total": directory_size(args.main_output),
    }

    # Evidence snapshot before cleanup.
    evidence_dir = results_root / "smoke_evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    for source in (
        args.work_root / "meta_manifest.jsonl",
        args.work_root / "prompt_map.json",
        args.work_root / "smoke_design.json",
        args.work_root / "832x" / "eval_dataset.json",
        args.work_root / "832x" / "eval_dataset.with_prompts.json",
        args.main_output / "prompt_lock_verification.json",
        args.aigc_work_root / "meta_manifest.jsonl",
        args.aigc_work_root / "832x" / "eval_dataset.json",
    ):
        if source.is_file():
            destination = evidence_dir / source.name
            if destination.exists():
                destination = evidence_dir / f"{source.parent.name}__{source.name}"
            shutil.copyfile(source, destination)

    document["cleanup"] = {"before": disk_snapshot()}
    if not args.keep_work:
        for path in (
            args.work_root,
            args.aigc_work_root,
            args.main_output,
            args.aigc_output,
        ):
            if path.exists():
                shutil.rmtree(path)
    document["cleanup"]["after"] = disk_snapshot()
    document["disk"]["after_cleanup"] = disk_snapshot()
    document["final_disk"] = document["disk"]["after_cleanup"]
    document["results_output_bytes"] = document["disk"]["breakdown"][
        "results_output_bytes_total"
    ]
    document["all_passed"] = not document["failures"]
    benchmark_path = results_root / "smoke_benchmark.json"
    benchmark_path.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[DONE] smoke benchmark -> {benchmark_path}")
    print(f"       all_passed={document['all_passed']} failures={document['failures']}")
    return 0 if document["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
