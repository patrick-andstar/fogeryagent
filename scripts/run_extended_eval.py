#!/usr/bin/env python3
"""Manifest-driven, non-invasive extended evaluator for ForgeryVCR.

Two evaluation modes are produced from the same results directory:

* ``official_compat``: a line-by-line reimplementation of ``eval/evaluate.py``
  (keyword presence parser, 0-1000 -> 832 bbox normalisation, Hungarian
  ``max(n_gt, n_pred)`` bbox mIoU, all-black => IoU 1.0 quirk preserved).
  This mode exists only to reconcile the 1,720 CASIA v1 trajectories against
  the official evaluator.

* ``extended``: strict ``<answer>`` verdict parsing (negations, empty replies),
  explicit execution-fault accounting, safe empty-mask handling, complete
  mutually exclusive failure buckets, multi-region/area-stratified
  localisation metrics, tool-policy and ``zoom_in`` coordinate audits, and
  source-group cluster bootstrap confidence intervals.

The evaluator is manifest-driven and never imports ``eval/config_eval.py``'s
``TARGET_DATASETS``.  It writes:

    eval_metrics_official.tsv   exact official 5-column table (official_compat)
    eval_metrics_extended.tsv   extended per-dataset table
    diag_report.json            full diagnostic report
    diag_summary.csv            compact per-dataset extended metrics
    per_sample_eval.jsonl       per-sample official + extended records
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover

    def tqdm(iterable, **kwargs):
        return iterable


IMG_SIZE_DEFAULT = 832
OFFICIAL_FAKE_KEYWORDS = ("fake", "manipulated", "tampered", "forged", "altered")
FAKE_KEYWORDS = OFFICIAL_FAKE_KEYWORDS + ("fabricated", "spliced")
FAKE_NOUN_KEYWORDS = (
    "manipulation",
    "tampering",
    "forgery",
    "splicing",
    "alteration",
    "doctored",
    "fabrication",
)
REAL_KEYWORDS = ("real", "authentic", "genuine", "original", "pristine", "unaltered")
FORENSIC_TOOLS = ("ELA", "NPP", "FFT")
AREA_STRATA = (
    ("tiny", 0.0, 0.01),
    ("small", 0.01, 0.05),
    ("medium", 0.05, 0.20),
    ("large", 0.20, math.inf),
)
BUCKET_KEYS = (
    "B0_loc_contract_excluded",
    "B1_exec_or_parse_error",
    "B2_detection_fn",
    "B3_detection_fp",
    "B4_detection_tn",
    "B5_tp_no_valid_bbox",
    "B6_tp_low_bbox",
    "B7_tp_mid_bbox",
    "B8_tp_high_bbox_low_mask",
    "B9_tp_high_bbox_high_mask",
)


# ---------------------------------------------------------------------------
# Path / manifest helpers
# ---------------------------------------------------------------------------


def resolve_path(value: str | None, base: Path) -> str | None:
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    return str(path.resolve())


def real_key(path: str | None) -> str | None:
    if not path:
        return None
    try:
        return str(Path(path).resolve())
    except Exception:
        return path


def base_dataset_name(name: str) -> str:
    return name.replace("_tp", "").replace("_au", "")


def last_assistant_content(sample: dict) -> tuple[str, dict | None]:
    messages = sample.get("messages") or []
    for message in reversed(messages):
        if message.get("role") == "assistant":
            return message.get("content") or "", message
    return "", None


def find_result_for_entry(
    entry: dict,
    by_path: dict[str, dict],
    by_stem: dict[str, list[dict]],
) -> tuple[dict | None, str | None]:
    for key in (real_key(entry["image_path"]), real_key(entry.get("raw_image"))):
        if key and key in by_path:
            return by_path[key], None
    candidates = by_stem.get(entry["stem"], [])
    if len(candidates) == 1:
        return candidates[0], "matched_by_stem"
    if len(candidates) > 1:
        return None, "ambiguous_stem"
    return None, "missing_result"


def load_manifest(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise TypeError(f"manifest must be a JSON list: {path}")
    base = path.parent
    entries = []
    stem_counter: Counter = Counter()
    for index, item in enumerate(data):
        images = item.get("images") or []
        raw = images[0] if images else item.get("image_path") or item.get("forged_path")
        image_path = resolve_path(raw, base)
        if not image_path:
            raise ValueError(f"manifest entry {index} has no image path")
        stem = Path(image_path).stem
        stem_counter[stem] += 1
        bbox_objects = item.get("bbox_objects") or {}
        bboxes = bbox_objects.get("bbox", item.get("bboxes", item.get("bbox", []))) or []
        mask_value = (
            item.get("mask_path")
            or item.get("gt_mask_path")
            or item.get("gt_mask")
            or item.get("mask")
        )
        entries.append(
            {
                "index": index,
                "dataset": item.get("dataset")
                or item.get("dataset_name")
                or "unknown",
                "image_path": image_path,
                "raw_image": raw,
                "stem": stem,
                "is_tampered": bool(item.get("is_tampered", False)),
                "gt_bboxes": [list(map(int, box)) for box in bboxes if len(box) == 4],
                "mask_path": resolve_path(mask_value, base) if mask_value else None,
                "localization_eligible": bool(item.get("localization_eligible", True)),
                "raw_entry": item,
            }
        )
    duplicates = {stem: count for stem, count in stem_counter.items() if count > 1}
    if duplicates:
        example = ", ".join(
            f"{stem} x{count}" for stem, count in sorted(duplicates.items())[:5]
        )
        raise ValueError(
            "manifest violates global-stem uniqueness: "
            f"{len(duplicates)} duplicated stems ({example}); pred_masks/tool_maps "
            "would collide, refusing to evaluate."
        )
    return entries


def load_meta_manifest(path: Path | None) -> dict[str, dict]:
    if path is None:
        return {}
    records: dict[str, dict] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            keys = []
            for field in ("image", "image_path", "exported_path", "path", "stem"):
                value = record.get(field)
                if value:
                    keys.append(Path(str(value)).stem)
            for key in keys:
                records[key] = record
    return records


def extract_diag_bboxes(meta: dict | None) -> tuple[list[list[int]], list[list[int]], str | None]:
    """Return (at-832 diagnostic boxes, native diagnostic boxes, source field)."""
    if not meta:
        return [], [], None
    audit = meta.get("mask_audit") or {}
    candidates_832 = (
        ("diag_bboxes_832", meta.get("diag_bboxes_832")),
        ("diag_bboxes", meta.get("diag_bboxes")),
        ("mask_audit.at_832_diagnostic_bboxes", audit.get("at_832_diagnostic_bboxes")),
    )
    boxes_832 = []
    source = None
    for label, value in candidates_832:
        if value:
            boxes_832 = [list(map(int, box)) for box in value if len(box) == 4]
            source = label
            break
    native_candidates = (
        ("native_diag_bboxes", meta.get("native_diag_bboxes")),
        ("mask_audit.native_diagnostic_bboxes", audit.get("native_diagnostic_bboxes")),
    )
    boxes_native = []
    for label, value in native_candidates:
        if value:
            boxes_native = [list(map(int, box)) for box in value if len(box) == 4]
            break
    return boxes_832, boxes_native, source


def build_gt_lookup(manifest_entries: list[dict], manifest_path: Path) -> dict[str, str]:
    """Reproduce official GT-mask lookup and extend it with manifest/meta fields."""
    base = manifest_path.parent
    lookup: dict[str, str] = {}
    datasets = sorted({entry["dataset"] for entry in manifest_entries})
    for ds_name in datasets:
        json_file = base / ds_name / f"{ds_name}.json"
        if not json_file.is_file():
            continue
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, list):
            continue
        json_dir = json_file.parent
        for item in data:
            if not isinstance(item, dict):
                continue
            image_value = (
                item.get("forged_path")
                or item.get("image_path")
                or (item.get("images")[0] if item.get("images") else None)
            )
            mask_value = item.get("mask_path") or item.get("mask") or item.get("gt_mask_path")
            if not image_value or not mask_value:
                continue
            image_abs = resolve_path(str(image_value), json_dir)
            mask_abs = resolve_path(str(mask_value), json_dir)
            if image_abs and mask_abs:
                lookup[real_key(image_abs)] = mask_abs
    for entry in manifest_entries:
        if entry.get("mask_path"):
            lookup.setdefault(real_key(entry["image_path"]), entry["mask_path"])
    return lookup


def build_results_index(results_dir: Path) -> tuple[dict[str, dict], dict[str, list[dict]], list[str]]:
    by_path: dict[str, dict] = {}
    by_stem: dict[str, list[dict]] = defaultdict(list)
    files = sorted(results_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no result JSON files under {results_dir}")
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[WARN] cannot read result JSON {path}: {exc}", file=sys.stderr)
            continue
        if not isinstance(data, list):
            continue
        for sample in data:
            if not isinstance(sample, dict):
                continue
            images = sample.get("images") or []
            image = images[0] if images else sample.get("image_path")
            if image:
                by_path[real_key(image)] = sample
                by_stem[Path(image).stem].append(sample)
    return by_path, by_stem, [str(path) for path in files]


CASIA_ID_TOKEN = re.compile(r"^([A-Za-z]{2,5})(\d{3,6})$")


def parse_casia_source_id(stem: str) -> str | None:
    """Map a CASIA v1 stem to its base-image family id.

    Authentic names are ``Au_<category>_<number>`` (the category and number are
    separate underscore tokens, e.g. ``Au_ani_0001`` -> ``ani:1``).  Forged
    names carry source/donor tokens such as ``Sp_D_CRN_A_nat0033_obj0059_0385``;
    the source is the penultimate ID-like token before the trailing serial.

    Returning the same ``<category>:<number>`` namespace for both authentic and
    forged files is what collapses the 1,720 CASIA v1 images into the 800 true
    base-image families (800 au groups, with all 920 forged sources inside
    them) instead of 1,327 spurious groups.
    """
    tokens = re.split(r"[_\-\s]+", str(stem))
    if tokens and tokens[0].lower() == "au" and len(tokens) >= 3 and tokens[2].isdigit():
        return f"{tokens[1].lower()}:{int(tokens[2])}"
    work = tokens[:-1] if tokens and tokens[-1].isdigit() else tokens
    candidates = []
    for token in work:
        match = CASIA_ID_TOKEN.fullmatch(token)
        if match:
            candidates.append((match.group(1).lower(), int(match.group(2))))
    if not candidates:
        return None
    if len(candidates) >= 2:
        category, number = candidates[-2]
    else:
        category, number = candidates[0]
    return f"{category}:{number}"


def derive_source_group(entry: dict, meta: dict | None) -> str:
    if meta and meta.get("source_group_id"):
        return str(meta["source_group_id"])
    stem = entry["stem"]
    if "__" in stem:
        parts = stem.split("__")
        if len(parts) >= 3:
            return parts[1]
    casia_id = parse_casia_source_id(stem)
    if casia_id:
        return f"casia1:{casia_id}"
    return stem


# ---------------------------------------------------------------------------
# Official-compatible parsing / metrics (verbatim behaviour)
# ---------------------------------------------------------------------------


def parse_model_response_official(response_text: str) -> tuple[bool, list[list[int]]]:
    if not response_text:
        return False, []
    answer_match = re.search(r"<answer>(.*?)</answer>", response_text, re.DOTALL | re.IGNORECASE)
    content = answer_match.group(1).strip() if answer_match else response_text.strip()
    content_lower = content.lower()
    is_pred_fake = any(kw in content_lower for kw in OFFICIAL_FAKE_KEYWORDS)
    if not is_pred_fake:
        real_keywords = ["real", "authentic", "genuine", "original"]
        is_pred_real = any(kw in content_lower for kw in real_keywords)
        if not is_pred_real:
            is_pred_fake = False
    bboxes: list[list[int]] = []
    if is_pred_fake:
        pattern = re.compile(r"\((\d+)\s*,\s*(-?\d+)\)\s*,\s*\((\d+)\s*,\s*(-?\d+)\)")
        for match in pattern.findall(content):
            try:
                x1, y1, x2, y2 = map(int, match)
                bboxes.append([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)])
            except Exception:
                continue
    return is_pred_fake, bboxes


def normalize_bbox_official(bbox: list[int], img_size: int) -> list[int]:
    x1, y1, x2, y2 = bbox
    scale = img_size / 1000.0
    return [int(x1 * scale), int(y1 * scale), int(x2 * scale), int(y2 * scale)]


def calculate_iou(box_a: list[int], box_b: list[int]) -> float:
    x_a = max(box_a[0], box_b[0])
    y_a = max(box_a[1], box_b[1])
    x_b = min(box_a[2], box_b[2])
    y_b = min(box_a[3], box_b[3])
    inter = max(0, x_b - x_a) * max(0, y_b - y_a)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    denominator = float(area_a + area_b - inter)
    return inter / denominator if denominator > 0 else 0.0


def calculate_bbox_miou(gt_boxes: list[list[int]], pred_boxes: list[list[int]]) -> float:
    if not gt_boxes or not pred_boxes:
        return 0.0
    num_gt, num_pred = len(gt_boxes), len(pred_boxes)
    matrix = np.zeros((num_gt, num_pred))
    for i in range(num_gt):
        for j in range(num_pred):
            matrix[i, j] = calculate_iou(gt_boxes[i], pred_boxes[j])
    row_ind, col_ind = linear_sum_assignment(-matrix)
    total = matrix[row_ind, col_ind].sum()
    denominator = max(num_gt, num_pred)
    return float(total / denominator) if denominator > 0 else 0.0


def calculate_f1_score(tp: int, fp: int, fn: int) -> float:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0


def load_mask(path: str | None, img_size: int, threshold: int = 128) -> tuple[np.ndarray | None, str | None]:
    if not path or not os.path.isfile(path):
        return None, "missing"
    try:
        with Image.open(path) as image:
            image = image.convert("L")
            if image.size != (img_size, img_size):
                image = image.resize((img_size, img_size), resample=Image.NEAREST)
            return np.array(image) > threshold, None
    except Exception as exc:
        return None, f"unreadable:{exc!r}"


def calculate_pixel_metrics_official(
    pred_mask_path: str | None,
    gt_mask_path: str | None,
    img_size: int,
) -> tuple[float, float]:
    gt_mask, _ = load_mask(gt_mask_path, img_size)
    if gt_mask is None:
        gt_mask = np.zeros((img_size, img_size), dtype=bool)
    pred_mask, _ = load_mask(pred_mask_path, img_size)
    if pred_mask is None:
        pred_mask = np.zeros((img_size, img_size), dtype=bool)
    return pixel_metrics_from_arrays(pred_mask, gt_mask)


def pixel_metrics_from_arrays(pred_mask: np.ndarray, gt_mask: np.ndarray) -> tuple[float, float]:
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    if union == 0:
        iou = 1.0 if intersection == 0 else 0.0
    else:
        iou = float(intersection / union)
    tp = intersection
    fp = np.logical_and(pred_mask, ~gt_mask).sum()
    fn = np.logical_and(~pred_mask, gt_mask).sum()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return iou, float(f1)


def _native_size_from_meta(meta: dict | None) -> tuple[int, int] | None:
    if not meta:
        return None
    value = meta.get("native_size")
    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            width, height = int(value[0]), int(value[1])
            if width > 0 and height > 0:
                return width, height
        except Exception:
            pass
    if isinstance(value, dict):
        try:
            width = int(value.get("width") or value.get("w"))
            height = int(value.get("height") or value.get("h"))
            if width > 0 and height > 0:
                return width, height
        except Exception:
            pass
    try:
        width = int(meta.get("native_width"))
        height = int(meta.get("native_height"))
        if width > 0 and height > 0:
            return width, height
    except Exception:
        pass
    audit = meta.get("mask_audit") or {}
    try:
        width = int(audit.get("native_width"))
        height = int(audit.get("native_height"))
        if width > 0 and height > 0:
            return width, height
    except Exception:
        pass
    return None


def load_native_gt(meta: dict | None, base: Path) -> dict:
    """Load the native-resolution GT mask / boxes recorded by the adapter."""
    if not meta:
        return {"available": False, "reason": "no_meta_record"}
    raw_path = meta.get("native_gt_mask_path")
    size = _native_size_from_meta(meta)
    boxes = [
        list(map(int, box))
        for box in (meta.get("native_diag_bboxes") or [])
        if len(box) == 4
    ]
    if not boxes:
        audit = meta.get("mask_audit") or {}
        boxes = [
            list(map(int, box))
            for box in (audit.get("native_diagnostic_bboxes") or [])
            if len(box) == 4
        ]
    if not raw_path:
        return {
            "available": False,
            "reason": "native_gt_mask_path_missing",
            "size": size,
            "bboxes": boxes,
            "path": None,
        }
    path = resolve_path(str(raw_path), base)
    if not path or not os.path.isfile(path):
        return {
            "available": False,
            "reason": "native_gt_mask_missing",
            "size": size,
            "bboxes": boxes,
            "path": path,
        }
    try:
        with Image.open(path) as image:
            mask_image = image.convert("L")
            array = np.asarray(mask_image) > 127
            width, height = mask_image.size
    except Exception as exc:
        return {
            "available": False,
            "reason": f"native_gt_mask_unreadable:{exc!r}",
            "size": size,
            "bboxes": boxes,
            "path": path,
        }
    if size is None:
        size = (int(width), int(height))
    if not boxes and array.any():
        ys, xs = np.where(array)
        boxes = [[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]]
    return {
        "available": True,
        "reason": None,
        "path": path,
        "mask": array,
        "size": size or (int(width), int(height)),
        "bboxes": boxes,
        "foreground_pixels": int(array.sum()),
    }


def map_bboxes_832_to_native(
    boxes: list[list[int]], native_size: tuple[int, int], img_size: int = IMG_SIZE_DEFAULT
) -> list[list[int]]:
    width, height = native_size
    mapped = []
    for x1, y1, x2, y2 in boxes:
        box = [
            int(round(x1 * width / img_size)),
            int(round(y1 * height / img_size)),
            int(round(x2 * width / img_size)),
            int(round(y2 * height / img_size)),
        ]
        box = [
            max(0, min(width, box[0])),
            max(0, min(height, box[1])),
            max(0, min(width, box[2])),
            max(0, min(height, box[3])),
        ]
        if box[2] > box[0] and box[3] > box[1]:
            mapped.append(box)
    return mapped


def map_mask_832_to_native(
    mask: np.ndarray, native_size: tuple[int, int]
) -> np.ndarray:
    width, height = native_size
    image = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    resized = image.resize((width, height), resample=Image.Resampling.NEAREST)
    return np.asarray(resized) > 127


# ---------------------------------------------------------------------------
# Extended strict parsing / metrics
# ---------------------------------------------------------------------------


def _keyword_hits(text: str, keywords: Iterable[str]) -> list[tuple[int, str, bool]]:
    pattern = re.compile(r"\b(" + "|".join(sorted(set(keywords), key=len, reverse=True)) + r")\b", re.IGNORECASE)
    hits = []
    negation = re.compile(
        r"(?:\b(?:not|no|never|without|free\s+of|absence\s+of|isn't|aren't|wasn't|weren't|don't|doesn't|didn't)\b"
        r"(?:\s+\w+){0,3}\s*$)",
        re.IGNORECASE,
    )
    for match in pattern.finditer(text):
        prefix = text[max(0, match.start() - 48): match.start()]
        negated = bool(negation.search(prefix))
        if negated:
            neg_match = negation.search(prefix)
            tail = prefix[neg_match.start():] if neg_match else ""
            # "not only / not just / not merely / not simply X" is emphatic,
            # not a negation of X.  Adverbs such as "clearly/obviously/simply"
            # may sit between the emphatic marker and X.  Treating the phrase
            # as negation flips e.g. "not just clearly fake" to real.
            if re.fullmatch(
                r"\bnot\s+(?:only|just|merely|simply)\s+(?:[\w-]+\s+){0,4}",
                tail,
                re.IGNORECASE,
            ):
                negated = False
        hits.append((match.start(), match.group(0).lower(), negated))
    return hits


def _strip_concessive_clauses(text: str) -> str:
    """Remove although/though/even-though concession clauses.

    ``X, although Y`` and ``Although Y, X`` both keep the main clause ``X``.
    ``but/however/yet`` remain true contrast markers handled later.
    """
    result = text
    result = re.sub(
        r"^\s*(?:even\s+)?(?:although|though)\b[^,.;]*(?:[,.;]\s*)?",
        "",
        result,
        flags=re.IGNORECASE,
    )
    result = re.sub(
        r"[,;]\s*(?:even\s+)?(?:although|though)\b[^,.;]*",
        "",
        result,
        flags=re.IGNORECASE,
    )
    result = re.sub(
        r"\s+(?:even\s+)?(?:although|though)\b[^,.;]*",
        " ",
        result,
        flags=re.IGNORECASE,
    )
    return result.strip(" ,;.")


UNCERTAIN_PATTERNS = (
    r"\b(?:can\s*not|cannot|can't|unable\s+to)\s+(?:tell|determine|decide|say|confirm)\b",
    r"\b(?:not|impossible\s+to)\s+(?:sure|certain)\b",
    r"\bunsure\b",
    r"\buncertain\b",
    r"\bunclear\b",
    r"\bnot\s+clear\b",
    r"\bambiguous\b",
    r"\bhard\s+to\s+(?:tell|say|determine|decide)\b",
    r"\bdifficult\s+to\s+(?:tell|say|determine|decide)\b",
    r"\bmaybe\b",
    r"\bperhaps\b",
    r"\bpossibly\b",
    r"\bnot\s+sure\b",
    r"\bit\s+depends\b",
)
UNCERTAIN_RE = re.compile("|".join(UNCERTAIN_PATTERNS), re.IGNORECASE)
CONTRAST_RE = re.compile(
    r"\b(?:but|however|yet|although|though|actually|nevertheless|nonetheless)\b",
    re.IGNORECASE,
)


def _verdict_from_clause(text: str) -> tuple[bool | None, str | None]:
    fake_hits = _keyword_hits(text, FAKE_KEYWORDS + FAKE_NOUN_KEYWORDS)
    real_hits = _keyword_hits(text, REAL_KEYWORDS)
    unnegated_fake = [hit for hit in fake_hits if not hit[2]]
    unnegated_real = [hit for hit in real_hits if not hit[2]]
    if unnegated_fake and not unnegated_real:
        return True, "explicit_fake"
    if unnegated_real and not unnegated_fake:
        return False, "explicit_real"
    if unnegated_fake and unnegated_real:
        return unnegated_fake[0][0] < unnegated_real[0][0], "both_keywords_first_wins"
    if fake_hits and all(hit[2] for hit in fake_hits) and not real_hits:
        return False, "negated_fake_implies_real"
    if real_hits and all(hit[2] for hit in real_hits) and not fake_hits:
        return True, "negated_real_implies_fake"
    return None, None


def parse_answer_extended(content: str, img_size: int = IMG_SIZE_DEFAULT) -> dict:
    result = {
        "status": "invalid",
        "reason": None,
        "pred_is_fake": None,
        "pred_bboxes": [],
        "raw_answer": None,
        "bbox_source": None,
        "verdict_clause": None,
    }
    if not content or not content.strip():
        result["reason"] = "empty_response"
        return result
    match = re.search(r"<answer>(.*?)</answer>", content, re.DOTALL | re.IGNORECASE)
    if not match:
        result["reason"] = "missing_answer_tag"
        return result
    answer = match.group(1).strip()
    result["raw_answer"] = answer
    if not answer:
        result["reason"] = "empty_answer_tag"
        return result

    # Remove box sentinels so they do not perturb keyword/negation parsing.
    verdict_text = re.sub(r"<\|?box_(?:start|end)\|?>", " ", answer, flags=re.IGNORECASE)
    verdict_text = re.sub(r"<\|?box_(?:start|end)\|?>", " ", verdict_text, flags=re.IGNORECASE)

    # Concessive clauses ("X, although Y" / "Although Y, X") defer to the main
    # clause; they are not true contrast like "but/however/yet".
    verdict_text = _strip_concessive_clauses(verdict_text)

    # Explicit uncertainty always wins over clause keywords: "I cannot tell
    # whether the image is actually fake" must be invalid, not fake.
    if UNCERTAIN_RE.search(verdict_text):
        result["reason"] = "uncertain"
        return result

    # A true contrast sentence ("appears fake ... but is actually authentic")
    # is decided by the post-contrast main clause.
    contrast_matches = list(CONTRAST_RE.finditer(verdict_text))
    post_contrast = verdict_text[contrast_matches[-1].end():] if contrast_matches else ""
    pre_contrast = verdict_text[: contrast_matches[-1].start()] if contrast_matches else verdict_text
    post_label, post_reason = _verdict_from_clause(post_contrast) if post_contrast else (None, None)
    if post_label is not None:
        label, reason = post_label, f"post_contrast:{post_reason}"
        result["verdict_clause"] = post_contrast.strip()[:200]
    else:
        if contrast_matches and UNCERTAIN_RE.search(pre_contrast):
            result["reason"] = "uncertain"
            return result
        label, reason = _verdict_from_clause(verdict_text)
        result["verdict_clause"] = verdict_text.strip()[:200]

    if label is None:
        result["reason"] = "ambiguous_or_no_verdict"
        return result

    result["status"] = "ok"
    result["reason"] = reason
    result["pred_is_fake"] = bool(label)

    if label:
        raw_boxes = []
        for bbox_match in re.finditer(
            r"\(\s*(\d+)\s*,\s*(-?\d+)\s*\)\s*,\s*\(\s*(\d+)\s*,\s*(-?\d+)\s*\)",
            answer,
        ):
            try:
                raw_boxes.append([int(value) for value in bbox_match.groups()])
            except Exception:
                continue
        source = "paren"
        if not raw_boxes:
            # Explicit JSON-list fallback, recorded separately so differences
            # against official_compat stay visible.
            for bbox_match in re.finditer(
                r"\[\s*(\d+)\s*,\s*(-?\d+)\s*,\s*(\d+)\s*,\s*(-?\d+)\s*\]", answer
            ):
                try:
                    raw_boxes.append([int(value) for value in bbox_match.groups()])
                except Exception:
                    continue
            source = "json_list"
        scale = img_size / 1000.0
        normalized = []
        for x1, y1, x2, y2 in raw_boxes:
            box = [int(x1 * scale), int(y1 * scale), int(x2 * scale), int(y2 * scale)]
            box = [min(box[0], box[2]), min(box[1], box[3]), max(box[0], box[2]), max(box[1], box[3])]
            box = [
                max(0, min(img_size, box[0])),
                max(0, min(img_size, box[1])),
                max(0, min(img_size, box[2])),
                max(0, min(img_size, box[3])),
            ]
            if box[2] > box[0] and box[3] > box[1]:
                normalized.append(box)
        result["pred_bboxes"] = normalized
        result["bbox_source"] = source if normalized else None
    return result


def instance_scores(
    gt_boxes: list[list[int]],
    pred_boxes: list[list[int]],
    threshold: float = 0.5,
) -> tuple[float, int, int]:
    n_gt, n_pred = len(gt_boxes), len(pred_boxes)
    if n_gt == 0:
        return 0.0, 0, max(0, n_pred)
    if n_pred == 0:
        return 0.0, n_gt, 0
    matrix = np.zeros((n_gt, n_pred))
    for i in range(n_gt):
        for j in range(n_pred):
            matrix[i, j] = calculate_iou(gt_boxes[i], pred_boxes[j])
    rows, cols = linear_sum_assignment(-matrix)
    matched = int(sum(1 for r, c in zip(rows, cols) if matrix[r, c] >= threshold))
    return matched / n_gt, n_gt - matched, n_pred - matched


def union_box_pixel_iou(gt_boxes: list[list[int]], pred_boxes: list[list[int]], img_size: int) -> float:
    gt_canvas = np.zeros((img_size, img_size), dtype=bool)
    pred_canvas = np.zeros((img_size, img_size), dtype=bool)
    for box in gt_boxes:
        gt_canvas[max(0, box[1]): min(img_size, box[3]), max(0, box[0]): min(img_size, box[2])] = True
    for box in pred_boxes:
        pred_canvas[max(0, box[1]): min(img_size, box[3]), max(0, box[0]): min(img_size, box[2])] = True
    union = np.logical_or(gt_canvas, pred_canvas).sum()
    inter = np.logical_and(gt_canvas, pred_canvas).sum()
    return float(inter / union) if union > 0 else 0.0


def area_stratum(ratio: float) -> str:
    for name, low, high in AREA_STRATA:
        if low <= ratio < high:
            return name
    return "large"


def mean_or_none(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


# ---------------------------------------------------------------------------
# Tool policy / zoom audit
# ---------------------------------------------------------------------------


def audit_tools(sample: dict) -> dict:
    counts = Counter()
    requested = Counter()
    errors = 0
    fallback_warnings = 0
    zoom_boxes: list[list[int]] = []
    assistant_turns = 0
    tool_call_messages = 0
    for message in sample.get("messages") or []:
        role = message.get("role")
        if role == "assistant":
            assistant_turns += 1
            content = message.get("content") or ""
            for call_text in re.findall(r"<tool_call>(.*?)</tool_call>", content, re.DOTALL):
                try:
                    call = json.loads(call_text)
                except Exception:
                    match = re.search(r'["\']name["\']\s*:\s*["\'](.*?)["\']', call_text)
                    call = {"name": match.group(1)} if match else None
                if not call:
                    continue
                tool_call_messages += 1
                name = call.get("name")
                requested[name] += 1
                if name == "zoom_in":
                    bbox = (call.get("arguments") or {}).get("bbox")
                    if isinstance(bbox, list) and len(bbox) == 4:
                        try:
                            zoom_boxes.append([int(v) for v in bbox])
                        except Exception:
                            pass
        elif role == "tool_response":
            name = message.get("tool_name")
            if name:
                counts[name] += 1
            if message.get("error") or "error" in str(message.get("content", "")).lower():
                errors += 1
                if "zoom failed" in str(message.get("error", "")).lower():
                    fallback_warnings += 1
        if "warning" in message:
            fallback_warnings += 1
    executed = {name: int(counts[name]) for name in FORENSIC_TOOLS}
    distinct_forensic = sum(1 for name in FORENSIC_TOOLS if counts[name] > 0)
    any_tool = any(counts.values()) or tool_call_messages > 0
    return {
        "tool_counts": dict(counts),
        "requested_counts": dict(requested),
        "executed_forensic": executed,
        "distinct_forensic_tools": distinct_forensic,
        "multi_tool_cooperation": distinct_forensic >= 2,
        "zero_tool_direct": not any_tool,
        "assistant_turns": assistant_turns,
        "tool_errors": errors,
        "zoom_fallback_warnings": fallback_warnings,
        "zoom_boxes": zoom_boxes,
    }


def summarize_tools(per_sample: list[dict]) -> dict:
    tool_totals = Counter()
    requested_totals = Counter()
    turn_hist = Counter()
    distinct_hist = Counter()
    multi = zero = errors = fallbacks = 0
    zoom_boxes: list[list[int]] = []
    for record in per_sample:
        audit = record["tool_audit"]
        for name, count in audit["tool_counts"].items():
            tool_totals[name] += int(count)
        for name, count in audit["requested_counts"].items():
            requested_totals[name] += int(count)
        turn_hist[int(audit["assistant_turns"])] += 1
        distinct_hist[int(audit["distinct_forensic_tools"])] += 1
        multi += int(audit["multi_tool_cooperation"])
        zero += int(audit["zero_tool_direct"])
        errors += int(audit["tool_errors"])
        fallbacks += int(audit["zoom_fallback_warnings"])
        zoom_boxes.extend(audit["zoom_boxes"])
    n = len(per_sample) or 1
    flat_coords = [coord for box in zoom_boxes for coord in box]
    zoom_summary: dict[str, Any] = {
        "calls": len(zoom_boxes),
        "coordinate_count": len(flat_coords),
        "max_coordinate": max(flat_coords) if flat_coords else None,
        "min_coordinate": min(flat_coords) if flat_coords else None,
        "fraction_coords_gt_832": (
            sum(1 for value in flat_coords if value > 832) / len(flat_coords)
            if flat_coords
            else None
        ),
        "fraction_coords_gt_1000": (
            sum(1 for value in flat_coords if value > 1000) / len(flat_coords)
            if flat_coords
            else None
        ),
        "calls_with_any_coord_gt_832": sum(
            1 for box in zoom_boxes if any(abs(value) > 832 for value in box)
        ),
        "calls_with_any_coord_gt_1000": sum(
            1 for box in zoom_boxes if any(abs(value) > 1000 for value in box)
        ),
        "call_max_coordinate_percentiles": (
            {
                "p50": float(np.percentile([max(abs(v) for v in box) for box in zoom_boxes], 50)),
                "p95": float(np.percentile([max(abs(v) for v in box) for box in zoom_boxes], 95)),
                "max": int(max(max(abs(v) for v in box) for box in zoom_boxes)),
            }
            if zoom_boxes
            else None
        ),
        "coordinate_histogram": {},
    }
    for label, low, high in (
        ("0-100", 0, 100),
        ("101-300", 101, 300),
        ("301-500", 301, 500),
        ("501-832", 501, 832),
        ("833-1000", 833, 1000),
        (">1000", 1001, None),
    ):
        if high is None:
            count = sum(1 for value in flat_coords if value >= low)
        else:
            count = sum(1 for value in flat_coords if low <= value <= high)
        zoom_summary["coordinate_histogram"][label] = count
    return {
        "n_samples": len(per_sample),
        "tool_call_totals": dict(tool_totals),
        "requested_totals": dict(requested_totals),
        "tool_counts_per_sample": {
            name: {str(k): int(v) for k, v in Counter(
                record["tool_audit"]["tool_counts"].get(name, 0) for record in per_sample
            ).items()}
            for name in sorted(tool_totals)
        },
        "distinct_forensic_tools_histogram": {
            str(k): int(v) for k, v in sorted(distinct_hist.items())
        },
        "assistant_turn_histogram": {str(k): int(v) for k, v in sorted(turn_hist.items())},
        "multi_tool_cooperation_count": multi,
        "multi_tool_cooperation_rate": multi / n,
        "zero_tool_direct_count": zero,
        "zero_tool_direct_rate": zero / n,
        "tool_error_count": errors,
        "zoom_fallback_warning_count": fallbacks,
        "zoom_in": zoom_summary,
        "fft_activations": int(tool_totals.get("FFT", 0)),
    }


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------


def _metric_bundle(
    gt: np.ndarray,
    pred: np.ndarray,
    valid: np.ndarray,
    pixel_f1: np.ndarray,
    pixel_iou: np.ndarray,
    bbox_iou: np.ndarray,
    loc_mask: np.ndarray,
) -> dict[str, float]:
    tp = int(np.sum(valid & (gt == 1) & (pred == 1)))
    fp = int(np.sum(valid & (gt == 0) & (pred == 1)))
    tn = int(np.sum(valid & (gt == 0) & (pred == 0)))
    fn = int(np.sum(valid & (gt == 1) & (pred == 0)))
    valid_n = tp + fp + tn + fn
    has_positives = (tp + fn) > 0
    has_negatives = (fp + tn) > 0
    fake_recall = tp / (tp + fn) if has_positives else float("nan")
    real_spec = tn / (tn + fp) if has_negatives else float("nan")
    both = has_positives and has_negatives
    metrics = {
        "ACC": (tp + tn) / valid_n if (valid_n and both) else float("nan"),
        "Balanced_ACC": (
            (fake_recall + real_spec) / 2.0 if both else float("nan")
        ),
        "Fake_F1": calculate_f1_score(tp, fp, fn) if valid_n else float("nan"),
        "Fake_Recall": fake_recall,
        "Real_Spec": real_spec,
        "FPR": fp / (fp + tn) if has_negatives else float("nan"),
    }
    idx = loc_mask
    metrics["Pixel_F1"] = float(pixel_f1[idx].mean()) if idx.any() else float("nan")
    metrics["Pixel_IoU"] = float(pixel_iou[idx].mean()) if idx.any() else float("nan")
    metrics["BBox_IoU"] = float(bbox_iou[idx].mean()) if idx.any() else float("nan")
    return metrics


def cluster_bootstrap(
    groups: list[str],
    gt_labels: list[bool],
    pred_labels: list[bool | None],
    pixel_f1: list[float | None],
    pixel_iou: list[float | None],
    bbox_iou: list[float | None],
    loc_scored: list[bool],
    n_boot: int,
    seed: int,
) -> dict:
    if n_boot <= 0:
        return {"n_boot": 0, "note": "disabled", "estimable": False, "reason": "bootstrap_disabled"}
    unique_groups = sorted(set(groups))
    n_groups = len(unique_groups)
    if n_groups < 2:
        return {
            "n_boot": n_boot,
            "n_groups": n_groups,
            "seed": seed,
            "estimable": False,
            "reason": "fewer_than_2_groups",
            "metrics": {name: None for name in (
                "ACC", "Balanced_ACC", "Fake_F1", "Fake_Recall", "Real_Spec",
                "FPR", "Pixel_F1", "Pixel_IoU", "BBox_IoU",
            )},
        }
    group_index = {group: index for index, group in enumerate(unique_groups)}
    group_codes = np.array([group_index[group] for group in groups], dtype=np.int64)
    members: list[list[int]] = [[] for _ in unique_groups]
    for sample_index, code in enumerate(group_codes):
        members[code].append(sample_index)
    gt = np.array([1 if value else 0 for value in gt_labels], dtype=np.int8)
    pred = np.array([1 if value else 0 for value in pred_labels], dtype=np.int8)
    valid = np.array([value is not None for value in pred_labels], dtype=bool)
    p_f1 = np.array([np.nan if value is None else value for value in pixel_f1], dtype=np.float64)
    p_iou = np.array([np.nan if value is None else value for value in pixel_iou], dtype=np.float64)
    b_iou = np.array([np.nan if value is None else value for value in bbox_iou], dtype=np.float64)
    loc_mask = np.array(loc_scored, dtype=bool)
    rng = np.random.default_rng(seed)
    metric_names = ("ACC", "Balanced_ACC", "Fake_F1", "Fake_Recall", "Real_Spec", "FPR", "Pixel_F1", "Pixel_IoU", "BBox_IoU")
    draws: dict[str, list[float]] = {name: [] for name in metric_names}
    undefined: dict[str, int] = {name: 0 for name in metric_names}
    for _ in range(n_boot):
        sampled = rng.integers(0, n_groups, size=n_groups)
        indices: list[int] = []
        for code in sampled:
            indices.extend(members[int(code)])
        index_array = np.asarray(indices, dtype=np.int64)
        bundle = _metric_bundle(
            gt[index_array],
            pred[index_array],
            valid[index_array],
            p_f1[index_array],
            p_iou[index_array],
            b_iou[index_array],
            loc_mask[index_array],
        )
        for name, value in bundle.items():
            # A resample that contains only one class (or no localisation
            # samples) makes the metric undefined.  Record it explicitly
            # instead of inserting a fabricated zero.
            if isinstance(value, float) and math.isnan(value):
                undefined[name] += 1
            else:
                draws[name].append(float(value))
    summary = {"n_boot": n_boot, "n_groups": n_groups, "seed": seed, "estimable": None, "metrics": {}}
    for name, values in draws.items():
        entity = {
            "mean": float(np.mean(values)) if values else None,
            "ci95_low": float(np.percentile(values, 2.5)) if values else None,
            "ci95_high": float(np.percentile(values, 97.5)) if values else None,
            "valid_resamples": len(values),
            "undefined_resamples": int(undefined[name]),
            "estimable": bool(values),
        }
        if not values:
            entity["reason"] = "no_valid_resample"
        summary["metrics"][name] = entity
    summary["estimable"] = any(entity["estimable"] for entity in summary["metrics"].values())
    if not summary["estimable"]:
        summary["reason"] = "all_metrics_undefined"
    return summary


PAIRED_METRIC_NAMES = (
    "ACC",
    "Balanced_ACC",
    "Fake_F1",
    "Fake_Recall",
    "FN_rate",
    "Real_Spec",
    "FPR",
    "Pixel_F1",
    "Pixel_IoU",
    "BBox_IoU",
)

PAIRED_PIXEL_METRICS = ("Pixel_F1", "Pixel_IoU", "BBox_IoU")
PAIRED_METRIC_FIELDS = {
    "Pixel_F1": "pixel_f1",
    "Pixel_IoU": "pixel_iou",
    "BBox_IoU": "bbox_iou",
}
PAIRED_CLASSIFICATION_METRICS = (
    "ACC",
    "Balanced_ACC",
    "Fake_F1",
    "Fake_Recall",
    "FN_rate",
    "Real_Spec",
    "FPR",
)


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    return None


def _gt_valid(record: dict) -> bool:
    return isinstance(record.get("gt_is_tampered"), (bool, np.bool_))


def metric_from_records(records: list[dict], metric_name: str) -> float | None:
    """Recompute one ratio/mean metric from a list of per-sample records.

    Classification metrics use a single common denominator: every paired
    record whose ``gt_is_tampered`` is valid.  An arm's invalid response is a
    non-TP (for fake GT) or non-TN (for real GT), never silently dropped.
    Localisation metrics use only finite values of their own field.
    """
    if metric_name in PAIRED_PIXEL_METRICS:
        field = PAIRED_METRIC_FIELDS[metric_name]
        values = [
            _finite_number(record.get(field))
            for record in records
            if record.get("loc_scored")
        ]
        values = [value for value in values if value is not None]
        return float(np.mean(values)) if values else None

    eligible = [record for record in records if _gt_valid(record)]
    if not eligible:
        return None
    tp = fp = tn = fn = 0
    positives = 0
    negatives = 0
    for record in eligible:
        gt_fake = bool(record.get("gt_is_tampered"))
        valid = bool(record.get("valid_response"))
        pred_fake = record.get("pred_is_fake") is True
        if gt_fake:
            positives += 1
            if valid and pred_fake:
                tp += 1
            else:
                fn += 1
        else:
            negatives += 1
            if valid and pred_fake:
                fp += 1
            elif valid and record.get("pred_is_fake") is False:
                tn += 1
            else:
                pass  # invalid/non-boolean fake real prediction is a non-TN
    total = len(eligible)
    has_positives = positives > 0
    has_negatives = negatives > 0
    if metric_name == "ACC":
        if not (total and has_positives and has_negatives):
            return None
        return (tp + tn) / total
    if metric_name == "Balanced_ACC":
        if not (has_positives and has_negatives):
            return None
        return ((tp / positives) + (tn / negatives)) / 2.0
    if metric_name == "Fake_F1":
        if not (has_positives and has_negatives and total):
            return None
        return calculate_f1_score(tp, fp, fn)
    if metric_name == "Fake_Recall":
        return tp / positives if has_positives else None
    if metric_name == "FN_rate":
        return fn / positives if has_positives else None
    if metric_name == "Real_Spec":
        return tn / negatives if has_negatives else None
    if metric_name == "FPR":
        return fp / negatives if has_negatives else None
    raise ValueError(f"unknown paired metric: {metric_name}")


def _paired_metric_undefined(metric_name: str) -> float:
    return float("nan")


def paired_cluster_bootstrap(
    groups: list[str],
    values_a: list[float | None] | None = None,
    values_b: list[float | None] | None = None,
    n_boot: int = 1000,
    seed: int = 42,
    metric_name: str = "metric",
    records_a: list[dict] | None = None,
    records_b: list[dict] | None = None,
    metric_fn=None,
) -> dict:
    """Group-level paired A/B bootstrap with one shared aggregation function.

    Every metric defines exactly one paired eligibility rule and one
    ``agg_fn``.  The observed point estimate is
    ``agg_fn(arm_b) - agg_fn(arm_a)`` over all eligible original pairs, and
    every whole-group resample calls the *same* ``agg_fn`` on the resampled
    pooled records.  There is no per-sample averaging of ratio metrics.

    * Classification metrics: any pair whose ``gt_is_tampered`` is valid enters
      the common denominator in both arms; an arm's invalid response is a
      non-TP / non-TN, not an exclusion.
    * Localisation metrics: each metric checks its own field
      (``pixel_f1`` / ``pixel_iou`` / ``bbox_iou``) and requires finite values.
    * ``values`` mode: a pair is eligible only when both values are finite
      (``NaN``/``Inf`` are rejected).
    """
    if records_a is not None or records_b is not None:
        if records_a is None or records_b is None:
            raise ValueError("records_a and records_b must be supplied together")
        if len(groups) != len(records_a) or len(groups) != len(records_b):
            raise ValueError("groups/records_a/records_b must have identical length")
        values_a = None
        values_b = None
        if metric_fn is None:
            if metric_name not in PAIRED_METRIC_NAMES:
                raise ValueError(
                    f"metric_fn is required for non-standard metric {metric_name!r}"
                )
            metric_fn = lambda subset, name=metric_name: metric_from_records(  # noqa: E731
                subset, name
            )
        metric_mode = "records"
    else:
        if values_a is None or values_b is None:
            raise ValueError("values_a/values_b or records_a/records_b are required")
        if len(groups) != len(values_a) or len(groups) != len(values_b):
            raise ValueError("groups/values_a/values_b must have identical length")
        metric_mode = "values"
        metric_fn = None

    unique_groups = sorted(set(groups))
    n_groups = len(unique_groups)
    group_index = {group: index for index, group in enumerate(unique_groups)}
    members: list[list[int]] = [[] for _ in range(n_groups)]
    for sample_index, group in enumerate(groups):
        members[group_index[group]].append(sample_index)

    def pair_is_valid(index: int) -> bool:
        if metric_mode == "values":
            return (
                _finite_number(values_a[index]) is not None
                and _finite_number(values_b[index]) is not None
            )
        if metric_name in PAIRED_METRIC_FIELDS:
            field = PAIRED_METRIC_FIELDS[metric_name]
            return bool(
                records_a[index].get("loc_scored")
                and records_b[index].get("loc_scored")
                and _finite_number(records_a[index].get(field)) is not None
                and _finite_number(records_b[index].get(field)) is not None
            )
        return bool(_gt_valid(records_a[index]) and _gt_valid(records_b[index]))

    valid_pair_indices = [
        index for index in range(len(groups)) if pair_is_valid(index)
    ]
    eligible_set = set(valid_pair_indices)
    valid_group_ids = sorted({group_index[groups[index]] for index in valid_pair_indices})
    n_valid_paired_groups = len(valid_group_ids)

    def agg_values(indices: list[int], values: list[float | None]) -> float | None:
        finite = [
            _finite_number(values[index])
            for index in indices
            if _finite_number(values[index]) is not None
        ]
        finite = [value for value in finite if value is not None]
        return float(np.mean(finite)) if finite else None

    def agg_fn(indices: list[int]) -> float | None:
        """Single source of truth for point estimate and every resample."""
        if metric_mode == "values":
            metric_a = agg_values(indices, values_a)
            metric_b = agg_values(indices, values_b)
        else:
            subset_a = [records_a[index] for index in indices]
            subset_b = [records_b[index] for index in indices]
            metric_a = metric_fn(subset_a)
            metric_b = metric_fn(subset_b)
        if metric_a is None or metric_b is None:
            return None
        return float(metric_b) - float(metric_a)

    base = {
        "metric": metric_name,
        "metric_mode": metric_mode,
        "n_boot": int(n_boot),
        "n_groups": n_groups,
        "n_valid_paired_groups": n_valid_paired_groups,
        "eligible_pairs": len(valid_pair_indices),
        "eligibility": (
            "both_values_finite"
            if metric_mode == "values"
            else (
                f"both_loc_scored_and_{PAIRED_METRIC_FIELDS[metric_name]}_finite"
                if metric_name in PAIRED_METRIC_FIELDS
                else "both_gt_is_tampered_valid"
            )
        ),
        "seed": seed,
        "estimable": False,
        "reason": None,
        "point_estimate": None,
        "mean_difference": None,
        "bootstrap_mean": None,
        "ci_low": None,
        "ci_high": None,
        "ci95_low": None,
        "ci95_high": None,
        "valid_resamples": 0,
        "undefined_resamples": 0,
    }

    observed = agg_fn(valid_pair_indices)
    base["point_estimate"] = observed
    base["mean_difference"] = observed

    if not valid_pair_indices:
        base["reason"] = "no_valid_pairs"
        return base
    if n_valid_paired_groups < 2:
        base["reason"] = "fewer_than_2_valid_paired_groups"
        return base
    if n_boot <= 0:
        base["reason"] = "bootstrap_disabled"
        return base

    rng = np.random.default_rng(seed)
    draws: list[float] = []
    undefined = 0
    for _ in range(n_boot):
        sampled = rng.choice(valid_group_ids, size=n_valid_paired_groups, replace=True)
        indices: list[int] = []
        for code in sampled:
            indices.extend(
                index for index in members[int(code)] if index in eligible_set
            )
        difference = agg_fn(indices)
        if difference is None:
            undefined += 1
            continue
        draws.append(difference)

    base["valid_resamples"] = len(draws)
    base["undefined_resamples"] = int(undefined)
    if observed is None:
        base["reason"] = "observed_metric_undefined"
        return base
    if not draws:
        base["reason"] = "no_valid_resample"
        return base
    base["estimable"] = True
    base["bootstrap_mean"] = float(np.mean(draws))
    base["ci_low"] = float(np.percentile(draws, 2.5))
    base["ci_high"] = float(np.percentile(draws, 97.5))
    base["ci95_low"] = base["ci_low"]
    base["ci95_high"] = base["ci_high"]
    return base


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------


def evaluate(
    results_dir: Path,
    manifest_path: Path,
    mask_dir: Path | None,
    meta_manifest_path: Path | None,
    output_dir: Path,
    mode: str = "localization",
    img_size: int = IMG_SIZE_DEFAULT,
    bootstrap_n: int = 1000,
    bootstrap_seed: int = 42,
    strict_exec_errors: bool = True,
    max_samples: int | None = None,
    include_stems: set[str] | None = None,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    entries = load_manifest(manifest_path)
    if include_stems is not None:
        entries = [entry for entry in entries if entry["stem"] in include_stems]
    if max_samples:
        entries = entries[:max_samples]
    meta_records = load_meta_manifest(meta_manifest_path)
    gt_lookup = build_gt_lookup(entries, manifest_path)
    by_path, by_stem, result_files = build_results_index(results_dir)

    official_stats: dict[str, dict] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "gt_tampered": 0, "gt_authentic": 0}
    )
    official_bbox_scores: dict[str, list[float]] = defaultdict(list)
    official_pixel_iou: dict[str, list[float]] = defaultdict(list)
    official_pixel_f1: dict[str, list[float]] = defaultdict(list)
    official_missing_gt: Counter = Counter()
    official_both_black_iou_one = 0
    official_missing_result = 0

    per_sample_records: list[dict] = []
    extended_samples: list[dict] = []
    fault_counts: Counter = Counter()
    diff_records: list[dict] = []

    for entry in tqdm(entries, desc="Evaluating manifest"):
        sample, match_note = find_result_for_entry(entry, by_path, by_stem)
        meta = meta_records.get(entry["stem"])
        dataset_full = (sample or {}).get("dataset") or entry["dataset"]
        dataset_base = base_dataset_name(dataset_full)
        source_group = derive_source_group(entry, meta)
        diag_bboxes_832, diag_bboxes_native, diag_source = extract_diag_bboxes(meta)

        # --- GT resolution (manifest is authoritative; results must agree) ---
        gt_tampered = entry["is_tampered"]
        gt_bboxes = entry["gt_bboxes"]
        result_gt_tampered = None
        result_gt_bboxes = None
        if sample is not None:
            result_gt_tampered = bool(sample.get("is_tampered", False))
            result_gt_bboxes = (sample.get("bbox_objects") or {}).get("bbox", [])
            if result_gt_tampered != gt_tampered:
                fault_counts["manifest_result_gt_mismatch"] += 1
            if result_gt_bboxes is not None and [
                list(map(int, box)) for box in result_gt_bboxes
            ] != gt_bboxes:
                fault_counts["manifest_result_bbox_mismatch"] += 1

        content = ""
        inference_error = None
        if sample is not None:
            content, _ = last_assistant_content(sample)
            inference_error = sample.get("inference_error")
        if sample is None:
            fault_counts["missing_result"] += 1
        if inference_error:
            fault_counts["inference_error"] += 1
        if match_note == "ambiguous_stem":
            fault_counts["ambiguous_stem"] += 1

        # ----------------------------- official -----------------------------
        official_pred_fake, official_bboxes_raw = parse_model_response_official(content)
        official_bboxes = [normalize_bbox_official(box, img_size) for box in official_bboxes_raw]
        official_gt_mask_path = None
        for key in (real_key(entry["image_path"]), real_key((sample or {}).get("images", [""])[0] if (sample or {}).get("images") else None)):
            if key and key in gt_lookup:
                official_gt_mask_path = gt_lookup[key]
                break
        if official_gt_mask_path is None and meta:
            official_gt_mask_path = resolve_path(
                meta.get("gt_mask_path") or meta.get("mask_path"), manifest_path.parent
            )

        if gt_tampered:
            official_stats[dataset_base]["gt_tampered"] += 1
        else:
            official_stats[dataset_base]["gt_authentic"] += 1
        official_pixel_iou_value = None
        official_pixel_f1_value = None
        official_bbox_iou_value = None
        official_pred_mask_path = None
        official_pred_mask_found = False
        if sample is not None:
            if gt_tampered:
                if official_pred_fake:
                    official_stats[dataset_base]["tp"] += 1
                    official_bbox_iou_value = calculate_bbox_miou(gt_bboxes, official_bboxes)
                else:
                    official_stats[dataset_base]["fn"] += 1
                    official_bbox_iou_value = 0.0
                official_bbox_scores[dataset_base].append(official_bbox_iou_value)

                if mask_dir is not None:
                    if not official_gt_mask_path or not os.path.isfile(official_gt_mask_path):
                        official_missing_gt[dataset_full] += 1
                    else:
                        stem = Path(entry["image_path"]).stem
                        candidate = mask_dir / dataset_full / f"{stem}.png"
                        if not candidate.is_file():
                            flat = mask_dir / f"{stem}.png"
                            candidate = flat if flat.is_file() else candidate
                        official_pred_mask_path = str(candidate)
                        official_pred_mask_found = candidate.is_file()
                        p_iou, p_f1 = calculate_pixel_metrics_official(
                            official_pred_mask_path, official_gt_mask_path, img_size
                        )
                        official_pixel_iou[dataset_base].append(p_iou)
                        official_pixel_f1[dataset_base].append(p_f1)
                        official_pixel_iou_value = p_iou
                        official_pixel_f1_value = p_f1
                        if p_iou == 1.0 and p_f1 == 0.0:
                            official_both_black_iou_one += 1
            else:
                if not official_pred_fake:
                    official_stats[dataset_base]["tn"] += 1
                else:
                    official_stats[dataset_base]["fp"] += 1
        else:
            official_missing_result += 1

        # ----------------------------- extended -----------------------------
        parsed = parse_answer_extended(content, img_size)
        if sample is None:
            parsed = {
                "status": "invalid",
                "reason": "missing_result",
                "pred_is_fake": None,
                "pred_bboxes": [],
                "raw_answer": None,
                "bbox_source": None,
            }
        if inference_error:
            parsed = dict(parsed)
            parsed["status"] = "invalid"
            parsed["reason"] = "inference_error"
            parsed["pred_is_fake"] = None
            parsed["pred_bboxes"] = []
        pred_is_fake = parsed["pred_is_fake"]
        pred_bboxes = parsed["pred_bboxes"]
        valid_response = parsed["status"] == "ok"

        gt_mask = None
        gt_mask_status = None
        gt_mask_path_extended = None
        gt_vanished_after_832_resize = False
        invalid_native_gt = False
        loc_contract_excluded = bool(gt_tampered and mode == "localization" and not entry.get("localization_eligible", True))
        native_gt_info = {"available": False, "reason": "not_loaded"}
        for key in (real_key(entry["image_path"]),):
            if key and key in gt_lookup:
                gt_mask_path_extended = gt_lookup[key]
                break
        if gt_mask_path_extended is None and meta:
            gt_mask_path_extended = resolve_path(
                meta.get("gt_mask_path") or meta.get("mask_path"), manifest_path.parent
            )
        if gt_tampered and mode == "localization" and not loc_contract_excluded:
            native_gt_info = load_native_gt(meta, manifest_path.parent)
            gt_mask, gt_mask_status = load_mask(gt_mask_path_extended, img_size)
            if gt_mask is None:
                # A missing/unreadable native GT is a true execution fault.  A
                # native GT that is valid at native resolution but disappears
                # after the 832 NEAREST resize is *not* a fault: score 832 as
                # empty and use the native diagnostic path instead.
                if native_gt_info.get("available") and native_gt_info.get(
                    "foreground_pixels", 0
                ) > 0:
                    gt_vanished_after_832_resize = True
                    gt_mask = np.zeros((img_size, img_size), dtype=bool)
                else:
                    invalid_native_gt = True
                    fault_counts[
                        "invalid_gt_mask_missing"
                        if gt_mask_status == "missing"
                        else "invalid_gt_mask_unreadable"
                    ] += 1
            elif gt_mask.sum() == 0:
                if native_gt_info.get("available") and native_gt_info.get(
                    "foreground_pixels", 0
                ) > 0:
                    gt_vanished_after_832_resize = True
                    # Keep an all-zero 832 GT so official 832 scoring yields 0.
                else:
                    invalid_native_gt = True
                    fault_counts["invalid_gt_mask_empty"] += 1
                    gt_mask = None
        invalid_gt_mask = (
            gt_tampered
            and mode == "localization"
            and not loc_contract_excluded
            and gt_mask is None
        )

        pred_mask_path = None
        pred_mask_found = False
        pred_mask_status = None
        pred_mask = None
        empty_pred_mask = False
        missing_sam2_mask = False
        unreadable_sam2_mask = False
        if (
            mode == "localization"
            and gt_tampered
            and not loc_contract_excluded
            and valid_response
            and pred_is_fake
            and pred_bboxes
        ):
            stem = Path(entry["image_path"]).stem
            candidate = (mask_dir / dataset_full / f"{stem}.png") if mask_dir else None
            if candidate is not None and not candidate.is_file():
                flat = mask_dir / f"{stem}.png"
                if flat.is_file():
                    candidate = flat
            if candidate is None or not candidate.is_file():
                missing_sam2_mask = True
                fault_counts["missing_sam2_mask_file"] += 1
            else:
                pred_mask_path = str(candidate)
                pred_mask_found = True
                pred_mask, pred_mask_status = load_mask(pred_mask_path, img_size)
                if pred_mask is None:
                    unreadable_sam2_mask = True
                    fault_counts["unreadable_sam2_mask_file"] += 1
                elif pred_mask.sum() == 0:
                    empty_pred_mask = True
                    fault_counts["empty_pred_mask"] += 1
        missing_result = sample is None

        if valid_response and not pred_is_fake and pred_bboxes:
            fault_counts["real_with_bbox"] += 1
        if valid_response and pred_is_fake and not pred_bboxes:
            fault_counts["fake_without_valid_bbox"] += 1
        if not valid_response:
            fault_counts["invalid_response"] += 1

        # --- localisation metrics ---
        pixel_iou_value = None
        pixel_f1_value = None
        bbox_iou_value = None
        i_recall = None
        missed_boxes = None
        extra_boxes = None
        union_pixel_iou = None
        gt_area_ratio = None
        stratum = None
        loc_scored = False
        diag_bbox_iou = None
        diag_instance_recall = None
        diag_missed_boxes = None
        diag_extra_boxes = None
        diag_union_box_pixel_iou = None
        diag_scored = False
        native_diag_bbox_iou = None
        native_diag_pixel_f1 = None
        native_diag_pixel_iou = None
        native_diag_scored = False
        native_gt_size = native_gt_info.get("size")
        official_bbox_empty = gt_tampered and not gt_bboxes
        if gt_tampered:
            gt_area_ratio = float(gt_mask.mean()) if gt_mask is not None else None
            if gt_area_ratio is not None:
                stratum = area_stratum(gt_area_ratio)
            if (
                mode == "localization"
                and not loc_contract_excluded
                and valid_response
                and not invalid_gt_mask
                and not missing_sam2_mask
                and not unreadable_sam2_mask
            ):
                loc_scored = True
                if not pred_is_fake or not pred_bboxes:
                    pixel_iou_value = 0.0
                    pixel_f1_value = 0.0
                    bbox_iou_value = 0.0
                    i_recall, missed_boxes, extra_boxes = instance_scores(gt_bboxes, [])
                    union_pixel_iou = 0.0
                else:
                    bbox_iou_value = calculate_bbox_miou(gt_bboxes, pred_bboxes)
                    i_recall, missed_boxes, extra_boxes = instance_scores(gt_bboxes, pred_bboxes)
                    if pred_mask is None:
                        pred_mask = np.zeros((img_size, img_size), dtype=bool)
                    intersection = np.logical_and(pred_mask, gt_mask).sum()
                    union = np.logical_or(pred_mask, gt_mask).sum()
                    pixel_iou_value = float(intersection / union) if union > 0 else 0.0
                    tp_px = intersection
                    fp_px = np.logical_and(pred_mask, ~gt_mask).sum()
                    fn_px = np.logical_and(~pred_mask, gt_mask).sum()
                    precision = tp_px / (tp_px + fp_px) if (tp_px + fp_px) > 0 else 0.0
                    recall = tp_px / (tp_px + fn_px) if (tp_px + fn_px) > 0 else 0.0
                    pixel_f1_value = (
                        float(2 * precision * recall / (precision + recall))
                        if (precision + recall) > 0
                        else 0.0
                    )
                    union_pixel_iou = union_box_pixel_iou(gt_bboxes, pred_bboxes, img_size)
                # Diagnostic GT boxes (no opening, no area filter): score the
                # same prediction a second time so tiny GT targets that the
                # official filter drops still receive a real localisation score.
                if diag_bboxes_832:
                    diag_scored = True
                    if not pred_is_fake or not pred_bboxes:
                        diag_bbox_iou = 0.0
                        diag_instance_recall, diag_missed_boxes, diag_extra_boxes = instance_scores(
                            diag_bboxes_832, []
                        )
                        diag_union_box_pixel_iou = 0.0
                    else:
                        diag_bbox_iou = calculate_bbox_miou(diag_bboxes_832, pred_bboxes)
                        diag_instance_recall, diag_missed_boxes, diag_extra_boxes = instance_scores(
                            diag_bboxes_832, pred_bboxes
                        )
                        diag_union_box_pixel_iou = union_box_pixel_iou(
                            diag_bboxes_832, pred_bboxes, img_size
                        )
                # Native-resolution diagnostic scoring: map the 832 boxes
                # linearly back to (W, H) and the SAM2 mask with NEAREST, then
                # score against the native GT.  This remains valid even when
                # the GT foreground vanished after the 832 resize.
                if (
                    native_gt_info.get("available")
                    and native_gt_info.get("foreground_pixels", 0) > 0
                    and native_gt_size
                ):
                    native_diag_scored = True
                    native_gt_mask = native_gt_info.get("mask")
                    native_gt_boxes = native_gt_info.get("bboxes") or []
                    if not pred_is_fake or not pred_bboxes:
                        native_diag_bbox_iou = 0.0
                        native_diag_pixel_f1 = 0.0
                        if native_gt_mask is not None and native_gt_mask.size:
                            native_diag_pixel_iou = 0.0
                        else:
                            native_diag_pixel_iou = 0.0
                    else:
                        native_pred_boxes = map_bboxes_832_to_native(
                            pred_bboxes, native_gt_size, img_size
                        )
                        native_diag_bbox_iou = calculate_bbox_miou(
                            native_gt_boxes, native_pred_boxes
                        )
                        if pred_mask is not None and native_gt_mask is not None:
                            native_pred_mask = map_mask_832_to_native(
                                pred_mask, native_gt_size
                            )
                            native_diag_pixel_iou, native_diag_pixel_f1 = (
                                pixel_metrics_from_arrays(
                                    native_pred_mask, native_gt_mask
                                )
                            )
                        else:
                            native_diag_pixel_iou = 0.0
                            native_diag_pixel_f1 = 0.0

        # --- bucket assignment ---
        bucket_reason = None
        if sample is None:
            bucket = "B1_exec_or_parse_error"
            bucket_reason = "missing_result"
        elif inference_error:
            bucket = "B1_exec_or_parse_error"
            bucket_reason = "inference_error"
        elif not valid_response:
            bucket = "B1_exec_or_parse_error"
            bucket_reason = parsed["reason"]
        elif gt_tampered and loc_contract_excluded:
            bucket = "B0_loc_contract_excluded"
            bucket_reason = "localization_ineligible_by_frozen_contract"
        elif gt_tampered and invalid_gt_mask:
            bucket = "B1_exec_or_parse_error"
            bucket_reason = "invalid_gt_mask"
        elif gt_tampered and pred_is_fake and pred_bboxes and missing_sam2_mask:
            bucket = "B1_exec_or_parse_error"
            bucket_reason = "missing_sam2_mask_file"
        elif gt_tampered and pred_is_fake and pred_bboxes and unreadable_sam2_mask:
            bucket = "B1_exec_or_parse_error"
            bucket_reason = "unreadable_sam2_mask_file"
        elif gt_tampered and not pred_is_fake:
            bucket = "B2_detection_fn"
        elif not gt_tampered and pred_is_fake:
            bucket = "B3_detection_fp"
        elif not gt_tampered and not pred_is_fake:
            bucket = "B4_detection_tn"
        elif mode != "localization":
            # Full-image AIGC classification has no localisation target: a
            # correct "fake" verdict is a classification TP, never a missing
            # localisation box (B5).
            bucket = "CLS_TP" if gt_tampered and pred_is_fake else "B1_exec_or_parse_error"
            if bucket == "B1_exec_or_parse_error":
                bucket_reason = "unclassified_cls_only_state"
        elif gt_tampered and pred_is_fake and not pred_bboxes:
            bucket = "B5_tp_no_valid_bbox"
        else:
            if bbox_iou_value is None:
                bbox_iou_value = 0.0
            if bbox_iou_value < 0.30:
                bucket = "B6_tp_low_bbox"
            elif bbox_iou_value < 0.50:
                bucket = "B7_tp_mid_bbox"
            elif (pixel_f1_value or 0.0) < 0.45:
                bucket = "B8_tp_high_bbox_low_mask"
            else:
                bucket = "B9_tp_high_bbox_high_mask"

        tool_audit = audit_tools(sample or {})
        extended_sample = {
            "index": entry["index"],
            "dataset_full": dataset_full,
            "dataset_base": dataset_base,
            "image": entry["image_path"],
            "stem": entry["stem"],
            "source_group_id": source_group,
            "gt_is_tampered": gt_tampered,
            "gt_bboxes": gt_bboxes,
            "valid_response": valid_response,
            "pred_is_fake": pred_is_fake,
            "pred_bboxes": pred_bboxes,
            "parse": parsed,
            "bucket": bucket,
            "bucket_reason": bucket_reason,
            "loc_scored": loc_scored,
            "pixel_iou": pixel_iou_value,
            "pixel_f1": pixel_f1_value,
            "bbox_iou": bbox_iou_value,
            "instance_recall": i_recall,
            "missed_boxes": missed_boxes,
            "extra_boxes": extra_boxes,
            "union_box_pixel_iou": union_pixel_iou,
            "gt_area_ratio": gt_area_ratio,
            "area_stratum": stratum,
            "invalid_gt_mask": invalid_gt_mask,
            "localization_eligible": bool(entry.get("localization_eligible", True)),
            "loc_contract_excluded": bool(loc_contract_excluded),
            "missing_sam2_mask_file": missing_sam2_mask,
            "unreadable_sam2_mask_file": unreadable_sam2_mask,
            "pred_mask_status": pred_mask_status,
            "empty_pred_mask": empty_pred_mask,
            "missing_result": missing_result,
            "gt_mask_path": gt_mask_path_extended,
            "pred_mask_path": pred_mask_path,
            "inference_error": inference_error,
            "diag_gt_bboxes": diag_bboxes_832,
            "diag_gt_native_bboxes": diag_bboxes_native,
            "diag_gt_source": diag_source,
            "diag_scored": diag_scored,
            "diag_bbox_iou": diag_bbox_iou,
            "diag_instance_recall": diag_instance_recall,
            "diag_missed_boxes": diag_missed_boxes,
            "diag_extra_boxes": diag_extra_boxes,
            "diag_union_box_pixel_iou": diag_union_box_pixel_iou,
            "gt_vanished_after_832_resize": bool(gt_vanished_after_832_resize),
            "invalid_native_gt": bool(invalid_native_gt),
            "native_gt_mask_path": native_gt_info.get("path"),
            "native_gt_size": list(native_gt_size) if native_gt_size else None,
            "native_gt_bboxes": native_gt_info.get("bboxes") or [],
            "native_diag_scored": native_diag_scored,
            "native_diag_bbox_iou": native_diag_bbox_iou,
            "native_diag_pixel_f1": native_diag_pixel_f1,
            "native_diag_pixel_iou": native_diag_pixel_iou,
            "official_gt_bbox_empty": bool(official_bbox_empty),
            "tool_audit": tool_audit,
        }
        extended_samples.append(extended_sample)

        # --- diffs vs official ---
        label_changed = (
            (official_pred_fake != pred_is_fake)
            if valid_response
            else True
        )
        bbox_changed = official_bboxes != pred_bboxes
        if label_changed or (valid_response and official_pred_fake and bbox_changed):
            diff_records.append(
                {
                    "stem": entry["stem"],
                    "dataset": dataset_full,
                    "official_pred_is_fake": official_pred_fake,
                    "official_bboxes": official_bboxes,
                    "extended_valid": valid_response,
                    "extended_reason": parsed["reason"],
                    "extended_pred_is_fake": pred_is_fake,
                    "extended_bboxes": pred_bboxes,
                    "official_answer": parsed["raw_answer"],
                }
            )

        per_sample_records.append(
            {
                "index": entry["index"],
                "dataset_full": dataset_full,
                "dataset_base": dataset_base,
                "image": entry["image_path"],
                "stem": entry["stem"],
                "source_group_id": source_group,
                "match_note": match_note,
                "gt_is_tampered": gt_tampered,
                "gt_bboxes": gt_bboxes,
                "official": {
                    "pred_is_fake": official_pred_fake,
                    "pred_bboxes": official_bboxes,
                    "bbox_iou": official_bbox_iou_value,
                    "pixel_iou": official_pixel_iou_value,
                    "pixel_f1": official_pixel_f1_value,
                    "gt_mask_found": bool(official_gt_mask_path and os.path.isfile(official_gt_mask_path))
                    if gt_tampered
                    else None,
                    "pred_mask_found": official_pred_mask_found if gt_tampered and mask_dir else None,
                },
                "extended": {
                    key: value
                    for key, value in extended_sample.items()
                    if key not in ("tool_audit",)
                },
                "tool_audit": tool_audit,
                "diff": {
                    "label_changed": label_changed,
                    "bbox_changed": bbox_changed,
                },
            }
        )

    # ---------------------- official tables ----------------------
    official_rows = []
    sorted_datasets = sorted(official_stats.keys())
    global_tp = global_fp = global_tn = global_fn = 0
    all_bbox: list[float] = []
    all_pixel_iou: list[float] = []
    all_pixel_f1: list[float] = []
    for dataset in sorted_datasets:
        stats = official_stats[dataset]
        global_tp += stats["tp"]
        global_fp += stats["fp"]
        global_tn += stats["tn"]
        global_fn += stats["fn"]
        total = stats["gt_tampered"] + stats["gt_authentic"]
        bbox_values = official_bbox_scores[dataset]
        all_bbox.extend(bbox_values)
        pixel_iou_values = official_pixel_iou[dataset]
        pixel_f1_values = official_pixel_f1[dataset]
        all_pixel_iou.extend(pixel_iou_values)
        all_pixel_f1.extend(pixel_f1_values)
        official_rows.append(
            {
                "Dataset": dataset,
                "Class_F1": calculate_f1_score(stats["tp"], stats["fp"], stats["fn"]),
                "ACC": (stats["tp"] + stats["tn"]) / total if total else 0.0,
                "Pixel_F1": mean_or_none(pixel_f1_values) if mask_dir else None,
                "Pixel_IoU": mean_or_none(pixel_iou_values) if mask_dir else None,
                "BBox_IoU": mean_or_none(bbox_values),
                "Samples": total,
                "Tampered": stats["gt_tampered"],
                "Authentic": stats["gt_authentic"],
                "TP": stats["tp"],
                "FP": stats["fp"],
                "TN": stats["tn"],
                "FN": stats["fn"],
                "Pixel_Count": len(pixel_iou_values) if mask_dir else None,
                "BBox_Count": len(bbox_values),
            }
        )
    total_count = global_tp + global_fp + global_tn + global_fn
    official_total = {
        "Dataset": "Total",
        "Class_F1": calculate_f1_score(global_tp, global_fp, global_fn),
        "ACC": (global_tp + global_tn) / total_count if total_count else 0.0,
        "Pixel_F1": mean_or_none(all_pixel_f1) if mask_dir else None,
        "Pixel_IoU": mean_or_none(all_pixel_iou) if mask_dir else None,
        "BBox_IoU": mean_or_none(all_bbox),
        "Samples": total_count,
        "Tampered": global_tp + global_fn,
        "Authentic": global_tn + global_fp,
        "TP": global_tp,
        "FP": global_fp,
        "TN": global_tn,
        "FN": global_fn,
        "Pixel_Count": len(all_pixel_iou) if mask_dir else None,
        "BBox_Count": len(all_bbox),
    }
    official_rows.append(official_total)
    official_table = pd.DataFrame(official_rows)
    official_table[["Dataset", "Class_F1", "ACC", "Pixel_F1", "Pixel_IoU", "BBox_IoU"]].to_csv(
        output_dir / "eval_metrics_official.tsv",
        sep="\t",
        index=False,
        float_format="%.4f",
    )

    # ---------------------- extended metrics ----------------------
    def extended_metrics(samples: list[dict], dataset_label: str) -> dict:
        valid_samples = [sample for sample in samples if sample["valid_response"]]
        tp = sum(1 for s in valid_samples if s["gt_is_tampered"] and s["pred_is_fake"])
        fp = sum(1 for s in valid_samples if not s["gt_is_tampered"] and s["pred_is_fake"])
        tn = sum(1 for s in valid_samples if not s["gt_is_tampered"] and not s["pred_is_fake"])
        fn = sum(1 for s in valid_samples if s["gt_is_tampered"] and not s["pred_is_fake"])
        invalid_count = len(samples) - len(valid_samples)
        valid_n = len(valid_samples)
        total = len(samples)
        positives = sum(1 for s in samples if s["gt_is_tampered"])
        negatives = total - positives
        valid_fake = tp + fn
        n_invalid_fake = positives - valid_fake
        fake_recall = tp / positives if positives else None
        fn_rate = fn / positives if positives else None
        invalid_fake_rate = n_invalid_fake / positives if positives else None
        fake_recall_valid_only = tp / valid_fake if valid_fake else None
        fn_rate_valid_only = fn / valid_fake if valid_fake else None
        real_spec = tn / (tn + fp) if (tn + fp) else None
        has_both_classes = positives > 0 and negatives > 0
        balanced = (
            float(np.mean([fake_recall_valid_only, real_spec]))
            if has_both_classes and fake_recall_valid_only is not None and real_spec is not None
            else None
        )
        inapplicable_reason = None
        if positives > 0 and negatives == 0:
            inapplicable_reason = "pure_fake_dataset_no_authentic_samples"
        elif positives == 0 and negatives > 0:
            inapplicable_reason = "pure_real_dataset_no_tampered_samples"
        loc_samples = [s for s in samples if s["gt_is_tampered"] and s["loc_scored"]]
        native_loc_samples = [
            s for s in loc_samples if s.get("native_diag_scored")
        ]
        all_classification_tp = [s for s in loc_samples if s["pred_is_fake"]]
        valid_bbox_tp = [
            s for s in all_classification_tp if s["pred_bboxes"]
        ]
        tp_only = valid_bbox_tp
        diag_loc_samples = [s for s in loc_samples if s["diag_scored"]]
        official_bbox_empty_diag = [
            s for s in diag_loc_samples if s["official_gt_bbox_empty"]
        ]

        def loc_agg(subset: list[dict]) -> dict:
            if not subset:
                return {
                    "n": 0,
                    "Pixel_F1": None,
                    "Pixel_IoU": None,
                    "BBox_IoU": None,
                    "Instance_Recall@0.5": None,
                    "Avg_Missed_Boxes": None,
                    "Avg_Extra_Boxes": None,
                    "Union_Box_Pixel_IoU": None,
                }
            return {
                "n": len(subset),
                "Pixel_F1": float(np.mean([s["pixel_f1"] for s in subset])),
                "Pixel_IoU": float(np.mean([s["pixel_iou"] for s in subset])),
                "BBox_IoU": float(np.mean([s["bbox_iou"] for s in subset])),
                "Instance_Recall@0.5": float(np.mean([s["instance_recall"] for s in subset])),
                "Avg_Missed_Boxes": float(np.mean([s["missed_boxes"] for s in subset])),
                "Avg_Extra_Boxes": float(np.mean([s["extra_boxes"] for s in subset])),
                "Union_Box_Pixel_IoU": float(np.mean([s["union_box_pixel_iou"] for s in subset])),
            }

        def native_diag_agg(subset: list[dict]) -> dict:
            if not subset:
                return {
                    "n": 0,
                    "BBox_IoU": None,
                    "Pixel_F1": None,
                    "Pixel_IoU": None,
                }
            return {
                "n": len(subset),
                "BBox_IoU": float(np.mean([s["native_diag_bbox_iou"] for s in subset])),
                "Pixel_F1": float(np.mean([s["native_diag_pixel_f1"] for s in subset])),
                "Pixel_IoU": float(np.mean([s["native_diag_pixel_iou"] for s in subset])),
            }

        def diag_agg(subset: list[dict]) -> dict:
            if not subset:
                return {
                    "n": 0,
                    "BBox_IoU": None,
                    "Instance_Recall@0.5": None,
                    "Avg_Missed_Boxes": None,
                    "Avg_Extra_Boxes": None,
                    "Union_Box_Pixel_IoU": None,
                }
            return {
                "n": len(subset),
                "BBox_IoU": float(np.mean([s["diag_bbox_iou"] for s in subset])),
                "Instance_Recall@0.5": float(np.mean([s["diag_instance_recall"] for s in subset])),
                "Avg_Missed_Boxes": float(np.mean([s["diag_missed_boxes"] for s in subset])),
                "Avg_Extra_Boxes": float(np.mean([s["diag_extra_boxes"] for s in subset])),
                "Union_Box_Pixel_IoU": float(np.mean([s["diag_union_box_pixel_iou"] for s in subset])),
            }

        box_samples = [
            sample for sample in valid_samples if sample["pred_bboxes"]
        ]
        box_area_ratios = [
            sum(
                max(0, box[2] - box[0]) * max(0, box[3] - box[1])
                for box in sample["pred_bboxes"]
            ) / float(img_size * img_size)
            for sample in box_samples
        ]
        strata = {}
        for stratum_name, _, _ in AREA_STRATA:
            stratum_all = [s for s in loc_samples if s["area_stratum"] == stratum_name]
            stratum_tp = [s for s in tp_only if s["area_stratum"] == stratum_name]
            strata[stratum_name] = {
                "all_qualified": loc_agg(stratum_all),
                "tp_only": loc_agg(stratum_tp),
            }
        return {
            "dataset": dataset_label,
            "samples": total,
            "positives": positives,
            "negatives": negatives,
            "valid_responses": valid_n,
            "invalid_count": invalid_count,
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
            "ACC": (tp + tn) / valid_n if valid_n and has_both_classes else None,
            "ACC_all_invalid_as_wrong": (
                (tp + tn) / total if total and has_both_classes else None
            ),
            "Balanced_ACC": balanced,
            "Fake_F1": calculate_f1_score(tp, fp, fn) if has_both_classes else None,
            "Fake_Recall": fake_recall,
            "Fake_Recall_valid_only": fake_recall_valid_only,
            "Real_Spec": real_spec,
            "FPR": fp / (fp + tn) if (fp + tn) else None,
            "FN": fn,
            "FN_rate": fn_rate,
            "FN_rate_valid_only": fn_rate_valid_only,
            "Invalid_fake_rate": invalid_fake_rate,
            "n_total_fake": positives,
            "n_valid_fake": valid_fake,
            "n_invalid_fake": n_invalid_fake,
            "n_authentic": negatives,
            "Prevalence": positives / total if total else None,
            "AUC": None,
            "inapplicable_reason": inapplicable_reason,
            "model_returned_bbox_count": len(box_samples),
            "model_returned_bbox_rate": len(box_samples) / valid_n if valid_n else None,
            "mean_returned_bbox_count": (
                float(np.mean([len(sample["pred_bboxes"]) for sample in box_samples]))
                if box_samples
                else None
            ),
            "mean_returned_bbox_area_ratio": (
                float(np.mean(box_area_ratios)) if box_area_ratios else None
            ),
            "pure_fake_only": negatives == 0 and positives > 0,
            "pure_fake_FN_rate": fn_rate if negatives == 0 and positives > 0 else None,
            "applicable_classification_metrics": (
                ["Fake_Recall", "FN_rate", "Invalid_fake_rate"] if negatives == 0 else
                ([] if positives == 0 else [
                    "ACC", "Balanced_ACC", "Fake_F1", "Fake_Recall",
                    "Real_Spec", "FPR", "FN_rate", "Invalid_fake_rate",
                ])
            ),
            "denominator_rules_classification": {
                "Fake_Recall": "TP / n_total_fake (invalid/missing fake responses count in the denominator)",
                "FN_rate": "FN / n_total_fake; Fake_Recall + FN_rate + Invalid_fake_rate == 1.0",
                "Invalid_fake_rate": "n_invalid_fake / n_total_fake",
                "Fake_Recall_valid_only": "TP / (TP + FN); FN_rate_valid_only + Fake_Recall_valid_only == 1.0",
                "FN_rate_valid_only": "FN / (TP + FN)",
            },
            "localization_all_qualified": loc_agg(loc_samples),
            "localization_all_classification_tp": loc_agg(all_classification_tp),
            "localization_valid_bbox_tp": loc_agg(valid_bbox_tp),
            "localization_tp_only": loc_agg(valid_bbox_tp),
            "all_qualified_tampered_n": len(loc_samples),
            "all_classification_tp_n": len(all_classification_tp),
            "valid_bbox_tp_n": len(valid_bbox_tp),
            "classification_tp_n": sum(
                1 for s in valid_samples if s["gt_is_tampered"] and s["pred_is_fake"]
            ),
            "missing_result_n": sum(1 for s in samples if s.get("missing_result")),
            "invalid_response_n": sum(1 for s in samples if not s["valid_response"]),
            "invalid_gt_n": sum(1 for s in samples if s.get("invalid_gt_mask")),
            "missing_sam2_mask_file_n": sum(
                1 for s in samples if s.get("missing_sam2_mask_file")
            ),
            "unreadable_sam2_mask_file_n": sum(
                1 for s in samples if s.get("unreadable_sam2_mask_file")
            ),
            "denominator_rules": {
                "all_qualified_tampered": "fake GT + valid response + scoreable (valid GT mask and readable/missing-free SAM2 mask); includes FN/B5 with zero scores",
                "all_classification_tp": "subset of all_qualified_tampered predicted fake; B5 (no valid bbox) kept with zero localisation score",
                "valid_bbox_tp": "subset of all_classification_tp with at least one valid predicted bbox (B5 excluded)",
                "missing_result/invalid_response/invalid_gt": "never enter localisation denominator; counted as execution/parse faults",
            },
            "localization_diagnostic_gt": diag_agg(diag_loc_samples),
            "localization_native_diagnostic": native_diag_agg(native_loc_samples),
            "gt_vanished_after_832_resize_n": sum(
                1 for s in samples if s.get("gt_vanished_after_832_resize")
            ),
            "invalid_native_gt_n": sum(1 for s in samples if s.get("invalid_native_gt")),
            "diagnostic_gt_official_bbox_empty_n": len(official_bbox_empty_diag),
            "diagnostic_gt_official_bbox_empty_mean_bbox_iou": (
                float(np.mean([s["diag_bbox_iou"] for s in official_bbox_empty_diag]))
                if official_bbox_empty_diag else None
            ),
            "area_strata": strata,
        }

    extended_total = extended_metrics(extended_samples, "Total")
    extended_per_dataset = {}
    for dataset_full in sorted({sample["dataset_full"] for sample in extended_samples}):
        subset = [sample for sample in extended_samples if sample["dataset_full"] == dataset_full]
        extended_per_dataset[dataset_full] = extended_metrics(subset, dataset_full)

    bucket_counts = Counter(sample["bucket"] for sample in extended_samples)
    active_bucket_keys = list(BUCKET_KEYS)
    if mode != "localization":
        active_bucket_keys = [
            "B1_exec_or_parse_error",
            "B2_detection_fn",
            "B3_detection_fp",
            "B4_detection_tn",
            "CLS_TP",
        ]
    bucket_details = {
        key: {
            "count": int(bucket_counts.get(key, 0)),
            "reason_counts": dict(
                Counter(
                    sample["bucket_reason"]
                    for sample in extended_samples
                    if sample["bucket"] == key and sample["bucket_reason"]
                )
            ),
        }
        for key in active_bucket_keys
    }
    bucket_sum = sum(item["count"] for item in bucket_details.values())

    classification_outcomes = Counter()
    for sample in extended_samples:
        if sample.get("missing_result") or sample.get("inference_error") or not sample["valid_response"]:
            classification_outcomes["B1_exec_or_parse_error"] += 1
        elif sample["gt_is_tampered"] and not sample["pred_is_fake"]:
            classification_outcomes["B2_detection_fn"] += 1
        elif not sample["gt_is_tampered"] and sample["pred_is_fake"]:
            classification_outcomes["B3_detection_fp"] += 1
        elif not sample["gt_is_tampered"] and not sample["pred_is_fake"]:
            classification_outcomes["B4_detection_tn"] += 1
        elif sample["gt_is_tampered"] and sample["pred_is_fake"]:
            classification_outcomes["CLS_TP"] += 1
    classification_outcome_details = {
        key: int(classification_outcomes.get(key, 0))
        for key in (
            "B1_exec_or_parse_error",
            "B2_detection_fn",
            "B3_detection_fp",
            "B4_detection_tn",
            "CLS_TP",
        )
    }
    classification_sum = sum(classification_outcome_details.values())

    tool_policy = summarize_tools(per_sample_records)

    bootstrap = cluster_bootstrap(
        groups=[sample["source_group_id"] for sample in extended_samples],
        gt_labels=[sample["gt_is_tampered"] for sample in extended_samples],
        pred_labels=[
            sample["pred_is_fake"] if sample["valid_response"] else None
            for sample in extended_samples
        ],
        pixel_f1=[sample["pixel_f1"] if sample["loc_scored"] else None for sample in extended_samples],
        pixel_iou=[sample["pixel_iou"] if sample["loc_scored"] else None for sample in extended_samples],
        bbox_iou=[sample["bbox_iou"] if sample["loc_scored"] else None for sample in extended_samples],
        loc_scored=[sample["loc_scored"] for sample in extended_samples],
        n_boot=bootstrap_n,
        seed=bootstrap_seed,
    )

    fault_summary = {key: int(value) for key, value in sorted(fault_counts.items())}
    blocking_fault_keys = (
        "missing_result",
        "inference_error",
        "ambiguous_stem",
        "manifest_result_gt_mismatch",
        "manifest_result_bbox_mismatch",
        "invalid_gt_mask_missing",
        "invalid_gt_mask_empty",
        "invalid_gt_mask_unreadable",
        "missing_sam2_mask_file",
        "unreadable_sam2_mask_file",
    )
    fatal_faults = sum(int(fault_summary.get(key, 0)) for key in blocking_fault_keys)

    # ---------------------- write outputs ----------------------
    extended_rows = []
    for dataset_name, metrics in [*extended_per_dataset.items(), ("Total", extended_total)]:
        extended_rows.append(
            {
                "Dataset": dataset_name,
                "Samples": metrics["samples"],
                "Valid": metrics["valid_responses"],
                "Invalid": metrics["invalid_count"],
                "TP": metrics["TP"],
                "FP": metrics["FP"],
                "TN": metrics["TN"],
                "FN": metrics["FN"],
                "ACC": metrics["ACC"],
                "Balanced_ACC": metrics["Balanced_ACC"],
                "Fake_F1": metrics["Fake_F1"],
                "Fake_Recall": metrics["Fake_Recall"],
                "Fake_Recall_valid_only": metrics["Fake_Recall_valid_only"],
                "Real_Spec": metrics["Real_Spec"],
                "FPR": metrics["FPR"],
                "FN_rate": metrics["FN_rate"],
                "FN_rate_valid_only": metrics["FN_rate_valid_only"],
                "Invalid_fake_rate": metrics["Invalid_fake_rate"],
                "n_total_fake": metrics["n_total_fake"],
                "n_authentic": metrics["n_authentic"],
                "Prevalence": metrics["Prevalence"],
                "AUC": metrics["AUC"],
                "inapplicable_reason": metrics["inapplicable_reason"],
                "Model_BBox_Rate": metrics["model_returned_bbox_rate"],
                "Model_BBox_Mean_Count": metrics["mean_returned_bbox_count"],
                "Model_BBox_Mean_Area_Ratio": metrics["mean_returned_bbox_area_ratio"],
                "Pixel_F1_all": metrics["localization_all_qualified"]["Pixel_F1"],
                "Pixel_IoU_all": metrics["localization_all_qualified"]["Pixel_IoU"],
                "BBox_IoU_all": metrics["localization_all_qualified"]["BBox_IoU"],
                "Pixel_F1_TP": metrics["localization_valid_bbox_tp"]["Pixel_F1"],
                "Pixel_IoU_TP": metrics["localization_valid_bbox_tp"]["Pixel_IoU"],
                "BBox_IoU_TP": metrics["localization_valid_bbox_tp"]["BBox_IoU"],
                "TP_only_n": metrics["valid_bbox_tp_n"],
                "All_Classification_TP_n": metrics["all_classification_tp_n"],
                "Qualified_n": metrics["all_qualified_tampered_n"],
                "Missing_Result_n": metrics["missing_result_n"],
                "Invalid_Response_n": metrics["invalid_response_n"],
                "Invalid_GT_n": metrics["invalid_gt_n"],
                "Unreadable_SAM2_Mask_n": metrics["unreadable_sam2_mask_file_n"],
                "Missing_SAM2_Mask_n": metrics["missing_sam2_mask_file_n"],
                "Diag_BBox_IoU": metrics["localization_diagnostic_gt"]["BBox_IoU"],
                "Diag_n": metrics["localization_diagnostic_gt"]["n"],
                "Diag_Official_Empty_n": metrics["diagnostic_gt_official_bbox_empty_n"],
                "Diag_Official_Empty_BBox_IoU": metrics["diagnostic_gt_official_bbox_empty_mean_bbox_iou"],
                "Native_Diag_n": metrics["localization_native_diagnostic"]["n"],
                "Native_Diag_BBox_IoU": metrics["localization_native_diagnostic"]["BBox_IoU"],
                "Native_Diag_Pixel_F1": metrics["localization_native_diagnostic"]["Pixel_F1"],
                "Native_Diag_Pixel_IoU": metrics["localization_native_diagnostic"]["Pixel_IoU"],
                "GT_Vanished_After_832_n": metrics["gt_vanished_after_832_resize_n"],
                "Invalid_Native_GT_n": metrics["invalid_native_gt_n"],
            }
        )
    pd.DataFrame(extended_rows).to_csv(
        output_dir / "eval_metrics_extended.tsv",
        sep="\t",
        index=False,
        float_format="%.6f",
    )

    summary_rows = []
    for row in extended_rows:
        summary_rows.append(
            {
                **row,
                **{key: bucket_details.get(key, {}).get("count", 0) for key in BUCKET_KEYS},
                **{f"cls_{key}": value for key, value in classification_outcome_details.items()},
            }
        )
    pd.DataFrame(summary_rows).to_csv(output_dir / "diag_summary.csv", index=False, float_format="%.6f")

    with (output_dir / "per_sample_eval.jsonl").open("w", encoding="utf-8") as handle:
        for record in per_sample_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    report = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "results_dir": str(results_dir.resolve()),
            "manifest": str(manifest_path.resolve()),
            "mask_dir": str(mask_dir.resolve()) if mask_dir else None,
            "meta_manifest": str(meta_manifest_path.resolve()) if meta_manifest_path else None,
            "output_dir": str(output_dir.resolve()),
            "mode": mode,
            "img_size": img_size,
            "result_files": result_files,
            "bootstrap_n": bootstrap_n,
            "bootstrap_seed": bootstrap_seed,
        },
        "counts": {
            "manifest_samples": len(entries),
            "matched_results": len(entries) - fault_summary.get("missing_result", 0),
            "missing_results": fault_summary.get("missing_result", 0),
            "invalid_responses": fault_summary.get("invalid_response", 0),
            "invalid_gt": (
                fault_summary.get("invalid_gt_mask_missing", 0)
                + fault_summary.get("invalid_gt_mask_empty", 0)
                + fault_summary.get("invalid_gt_mask_unreadable", 0)
            ),
            "missing_sam2_masks": fault_summary.get("missing_sam2_mask_file", 0),
            "unreadable_sam2_masks": fault_summary.get("unreadable_sam2_mask_file", 0),
            "gt_vanished_after_832_resize": sum(
                1 for sample in extended_samples if sample.get("gt_vanished_after_832_resize")
            ),
            "invalid_native_gt": sum(
                1 for sample in extended_samples if sample.get("invalid_native_gt")
            ),
            "official_missing_gt_skipped": dict(official_missing_gt),
            "official_missing_result": official_missing_result,
            "official_both_black_iou_1_count": official_both_black_iou_one,
        },
        "official_compat": {
            "table": official_rows,
            "total": official_total,
        },
        "extended": {
            "total": extended_total,
            "per_dataset": extended_per_dataset,
            "fault_counts": fault_summary,
            "buckets": bucket_details,
            "bucket_sum": bucket_sum,
            "bucket_sum_matches_total": bucket_sum == len(extended_samples),
            "classification_outcomes": classification_outcome_details,
            "classification_sum": classification_sum,
            "classification_sum_matches_total": classification_sum == len(extended_samples),
            "tool_policy": tool_policy,
            "bootstrap": bootstrap,
        },
        "differences_extended_vs_official": {
            "count": len(diff_records),
            "samples": diff_records,
        },
        "execution_fault_blocking": {
            "strict": strict_exec_errors,
            "fatal_fault_count": fatal_faults,
            "fatal_fault_keys": {
                key: fault_summary.get(key, 0)
                for key in blocking_fault_keys
                if fault_summary.get(key, 0)
            },
            "blocked_on_execution_faults": bool(fatal_faults > 0),
            "blocked": bool(strict_exec_errors and fatal_faults > 0),
        },
    }
    (output_dir / "diag_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


PARSER_SELF_TESTS = (
    ("<answer>fake</answer>", True, "explicit_fake"),
    ("<answer>real</answer>", False, "explicit_real"),
    ("<answer>This image is not fake.</answer>", False, "negated_fake_implies_real"),
    ("<answer>It appears fake at first glance, but is actually authentic.</answer>", False, None),
    ("<answer>The image appears authentic, however it is actually fake.</answer>", True, None),
    ("<answer>I can't tell whether it is fake.</answer>", None, "uncertain"),
    ("<answer>It is unclear if this image is real or fake.</answer>", None, "uncertain"),
    ("<answer>fake, <|box_start|>(10,20),(300,400)<|box_end|></answer>", True, "explicit_fake"),
    (
        "<answer>The image is not only fake but also poorly edited</answer>",
        True,
        "explicit_fake",
    ),
    (
        "<answer>This image is not just manipulated, it is heavily spliced</answer>",
        True,
        "explicit_fake",
    ),
    (
        "<answer>It is not merely edited but completely fabricated</answer>",
        True,
        "explicit_fake",
    ),
    (
        "<answer>not just clearly fake</answer>",
        True,
        "explicit_fake",
    ),
    (
        "<answer>authentic, although it looks fake</answer>",
        False,
        "explicit_real",
    ),
    (
        "<answer>I cannot tell whether the image is actually fake</answer>",
        None,
        "uncertain",
    ),
    (
        "<answer>Although it looks authentic, it is fake</answer>",
        True,
        "explicit_fake",
    ),
    (
        "<answer>Even though it looks authentic, the image is fake</answer>",
        True,
        "explicit_fake",
    ),
    (
        "<answer>The image is real, though it looks manipulated</answer>",
        False,
        "explicit_real",
    ),
)


def run_self_test() -> int:
    failures = []
    for answer, expected_label, expected_reason in PARSER_SELF_TESTS:
        parsed = parse_answer_extended(answer)
        if expected_label is None:
            if parsed["status"] != "invalid" or (
                expected_reason and parsed["reason"] != expected_reason
            ):
                failures.append({"answer": answer, "expected": expected_reason, "got": parsed})
        elif parsed["status"] != "ok" or parsed["pred_is_fake"] is not expected_label:
            failures.append(
                {
                    "answer": answer,
                    "expected_label": expected_label,
                    "expected_reason": expected_reason,
                    "got": parsed,
                }
            )
    # CASIA source-group parsing: authentic and forged names must meet in the
    # same 800-family namespace.
    group_cases = {
        "Au_ani_0001": "ani:1",
        "Sp_D_CRN_A_nat0033_obj0059_0385": "nat:33",
        "Sp_D_CND_A_pla0005_pla0023_0281": "pla:5",
    }
    for stem, expected in group_cases.items():
        actual = parse_casia_source_id(stem)
        if actual != expected:
            failures.append(
                {"case": "casia_source_group", "stem": stem, "expected": expected, "got": actual}
            )
    # Group bootstrap boundary: <2 groups is non-estimable, and single-class
    # resamples are counted as undefined instead of being filled with zero.
    single = cluster_bootstrap(
        groups=["g1", "g1"],
        gt_labels=[True, False],
        pred_labels=[True, False],
        pixel_f1=[1.0, 1.0],
        pixel_iou=[1.0, 1.0],
        bbox_iou=[1.0, 1.0],
        loc_scored=[True, True],
        n_boot=20,
        seed=1,
    )
    if single.get("estimable") is not False or single.get("reason") != "fewer_than_2_groups":
        failures.append({"case": "bootstrap_single_group", "got": single})
    two = cluster_bootstrap(
        groups=["fake-group", "real-group"],
        gt_labels=[True, False],
        pred_labels=[True, False],
        pixel_f1=[1.0, 1.0],
        pixel_iou=[1.0, 1.0],
        bbox_iou=[1.0, 1.0],
        loc_scored=[True, True],
        n_boot=100,
        seed=2,
    )
    acc_entity = two["metrics"]["ACC"]
    if (
        acc_entity["valid_resamples"] + acc_entity["undefined_resamples"] != 100
        or acc_entity["undefined_resamples"] == 0
    ):
        failures.append({"case": "bootstrap_undefined_resamples", "got": acc_entity})
    paired = paired_cluster_bootstrap(
        groups=["g1", "g1", "g2", "g2"],
        values_a=[1.0, 0.0, 1.0, 0.0],
        values_b=[0.0, 0.0, 0.0, 0.0],
        n_boot=100,
        seed=3,
        metric_name="BBox_IoU",
    )
    if (
        not paired["estimable"]
        or paired["valid_resamples"] + paired["undefined_resamples"] != 100
        or paired["ci_low"] is None
        or paired["point_estimate"] is None
    ):
        failures.append({"case": "paired_bootstrap", "got": paired})
    paired_single = paired_cluster_bootstrap(
        groups=["g1", "g1"],
        values_a=[1.0, 0.0],
        values_b=[0.0, 0.0],
        n_boot=10,
        seed=4,
    )
    if (
        paired_single["estimable"] is not False
        or paired_single["reason"] != "fewer_than_2_valid_paired_groups"
    ):
        failures.append({"case": "paired_bootstrap_single_group", "got": paired_single})

    # Counterexample 1: 1 valid group + 2 fully missing groups must be
    # non-estimable (the old group count treated 3 groups as estimable).
    one_valid_group = paired_cluster_bootstrap(
        groups=["g1", "g2", "g3"],
        values_a=[0.0, None, None],
        values_b=[1.0, None, None],
        n_boot=50,
        seed=11,
    )
    if (
        one_valid_group["estimable"] is not False
        or one_valid_group["reason"] != "fewer_than_2_valid_paired_groups"
        or one_valid_group["ci_low"] is not None
        or one_valid_group["ci_high"] is not None
    ):
        failures.append({"case": "paired_bootstrap_one_valid_group", "got": one_valid_group})

    # Counterexample 2: point estimate must be the observed 0.9, never the
    # bootstrap resample mean (~0.6986 for this exact configuration).
    observed_diff = paired_cluster_bootstrap(
        groups=["g1"] + ["g2"] * 9,
        values_a=[0.0] * 10,
        values_b=[0.0] + [1.0] * 9,
        n_boot=500,
        seed=12,
    )
    if (
        observed_diff["estimable"] is not True
        or abs(float(observed_diff["point_estimate"]) - 0.9) > 1e-12
        or observed_diff["bootstrap_mean"] is None
        or abs(float(observed_diff["point_estimate"]) - float(observed_diff["bootstrap_mean"])) < 1e-6
    ):
        failures.append({"case": "paired_bootstrap_observed_point_estimate", "got": observed_diff})

    # Counterexample 3: ratio metrics must be recomputed after pooling each
    # resampled group, not bootstrapped from per-sample metric values.
    def _rec(gt_fake: bool, pred_fake: bool) -> dict:
        return {
            "gt_is_tampered": gt_fake,
            "pred_is_fake": pred_fake,
            "valid_response": True,
            "loc_scored": False,
        }

    records_a = [
        _rec(True, False),
        _rec(False, True),
        _rec(True, True),
        _rec(False, False),
    ]
    records_b = [
        _rec(True, True),
        _rec(False, False),
        _rec(True, True),
        _rec(False, True),
    ]
    paired_groups = ["g1", "g1", "g2", "g2"]
    balanced_pair = paired_cluster_bootstrap(
        groups=paired_groups,
        records_a=records_a,
        records_b=records_b,
        n_boot=200,
        seed=13,
        metric_name="Balanced_ACC",
    )
    fake_f1_pair = paired_cluster_bootstrap(
        groups=paired_groups,
        records_a=records_a,
        records_b=records_b,
        n_boot=200,
        seed=13,
        metric_name="Fake_F1",
    )
    if (
        balanced_pair["estimable"] is not True
        or abs(float(balanced_pair["point_estimate"]) - 0.25) > 1e-12
        or fake_f1_pair["estimable"] is not True
        or abs(float(fake_f1_pair["point_estimate"]) - 0.3) > 1e-12
    ):
        failures.append(
            {
                "case": "paired_bootstrap_ratio_fold_recompute",
                "balanced": balanced_pair,
                "fake_f1": fake_f1_pair,
            }
        )

    # Counterexample 4: common denominator.  Three matched fake images, arm A
    # has 2 TP + 1 invalid, arm B has 3 TP; Fake_Recall difference must be 1/3
    # (the invalid arm-A response is a non-TP in the denominator, not dropped).
    denominator_a = [
        _rec(True, True),
        _rec(True, True),
        {**_rec(True, False), "valid_response": False},
    ]
    denominator_b = [_rec(True, True), _rec(True, True), _rec(True, True)]
    denominator_pair = paired_cluster_bootstrap(
        groups=["g1", "g2", "g3"],
        records_a=denominator_a,
        records_b=denominator_b,
        n_boot=100,
        seed=14,
        metric_name="Fake_Recall",
    )
    if (
        denominator_pair["eligible_pairs"] != 3
        or denominator_pair["point_estimate"] is None
        or abs(float(denominator_pair["point_estimate"]) - (1.0 / 3.0)) > 1e-12
    ):
        failures.append(
            {"case": "paired_bootstrap_common_denominator", "got": denominator_pair}
        )

    # Counterexample 5: BBox_IoU eligibility must inspect bbox_iou, never
    # pixel_f1.  Pixel_F1 present + bbox_iou missing => no eligible pair.
    def _loc_rec(
        pixel_f1: float | None,
        pixel_iou: float | None,
        bbox_iou: float | None,
    ) -> dict:
        return {
            "gt_is_tampered": True,
            "pred_is_fake": True,
            "valid_response": True,
            "loc_scored": True,
            "pixel_f1": pixel_f1,
            "pixel_iou": pixel_iou,
            "bbox_iou": bbox_iou,
        }

    bbox_missing = paired_cluster_bootstrap(
        groups=["g1", "g2"],
        records_a=[_loc_rec(1.0, 1.0, None), _loc_rec(1.0, 1.0, None)],
        records_b=[_loc_rec(1.0, 1.0, 1.0), _loc_rec(1.0, 1.0, 1.0)],
        n_boot=20,
        seed=15,
        metric_name="BBox_IoU",
    )
    if (
        bbox_missing["eligible_pairs"] != 0
        or bbox_missing["reason"] != "no_valid_pairs"
    ):
        failures.append({"case": "paired_bbox_eligibility_field", "got": bbox_missing})
    bbox_only = paired_cluster_bootstrap(
        groups=["g1", "g2"],
        records_a=[_loc_rec(None, None, 1.0), _loc_rec(None, None, 1.0)],
        records_b=[_loc_rec(None, None, 0.0), _loc_rec(None, None, 0.0)],
        n_boot=20,
        seed=15,
        metric_name="BBox_IoU",
    )
    if (
        bbox_only["eligible_pairs"] != 2
        or bbox_only["point_estimate"] is None
        or abs(float(bbox_only["point_estimate"]) + 1.0) > 1e-12
    ):
        failures.append({"case": "paired_bbox_only_field", "got": bbox_only})

    # Counterexample 6: values mode must reject NaN/Inf pairs, never treat NaN
    # as a valid observed difference.
    nan_values = paired_cluster_bootstrap(
        groups=["g1", "g2", "g3"],
        values_a=[float("nan"), 0.0, 0.0],
        values_b=[1.0, 1.0, 1.0],
        n_boot=50,
        seed=16,
    )
    if (
        nan_values["eligible_pairs"] != 2
        or nan_values["point_estimate"] is None
        or abs(float(nan_values["point_estimate"]) - 1.0) > 1e-12
    ):
        failures.append({"case": "paired_values_reject_nan", "got": nan_values})

    # Counterexample 7: Real_Spec / FPR with no real samples has a zero
    # denominator; it must return None and count undefined resamples instead of
    # raising ZeroDivisionError.
    fake_only_a = [_rec(True, True), _rec(True, True), _rec(True, False)]
    fake_only_b = [_rec(True, True), _rec(True, True), _rec(True, True)]
    real_spec_pair = paired_cluster_bootstrap(
        groups=["g1", "g2", "g3"],
        records_a=fake_only_a,
        records_b=fake_only_b,
        n_boot=20,
        seed=17,
        metric_name="Real_Spec",
    )
    fpr_pair = paired_cluster_bootstrap(
        groups=["g1", "g2", "g3"],
        records_a=fake_only_a,
        records_b=fake_only_b,
        n_boot=20,
        seed=17,
        metric_name="FPR",
    )
    if (
        metric_from_records(fake_only_a, "Real_Spec") is not None
        or real_spec_pair["point_estimate"] is not None
        or real_spec_pair["undefined_resamples"] != 20
        or real_spec_pair["reason"] != "observed_metric_undefined"
        or fpr_pair["point_estimate"] is not None
        or fpr_pair["undefined_resamples"] != 20
    ):
        failures.append(
            {
                "case": "paired_zero_negative_denominator",
                "real_spec": real_spec_pair,
                "fpr": fpr_pair,
            }
        )
    if failures:
        print(json.dumps({"status": "FAIL", "failures": failures}, indent=2))
        return 1
    print(
        f"[SELF-TEST] PASS parser ({len(PARSER_SELF_TESTS)} cases), "
        "CASIA grouping (3 cases), cluster bootstrap boundaries (4 cases), "
        "paired cluster bootstrap counterexamples (7 cases)"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--results_dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--mask_dir", type=Path, default=None)
    parser.add_argument("--meta_manifest", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--mode", choices=("localization", "cls_only"), default="localization")
    parser.add_argument("--img_size", type=int, default=IMG_SIZE_DEFAULT)
    parser.add_argument("--bootstrap_n", type=int, default=1000)
    parser.add_argument("--bootstrap_seed", type=int, default=42)
    parser.add_argument(
        "--no-strict-exec-errors",
        action="store_true",
        help="Return exit code 0 even when missing SAM2 masks / invalid GT masks are found.",
    )
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument(
        "--include_stems_file",
        type=Path,
        default=None,
        help="Newline-delimited stems to keep (used for clean-subset re-scoring).",
    )
    args = parser.parse_args()
    if args.self_test:
        return run_self_test()
    if args.results_dir is None or args.manifest is None:
        parser.error("--results_dir and --manifest are required unless --self-test")

    include_stems = None
    if args.include_stems_file:
        include_stems = {
            line.strip()
            for line in args.include_stems_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    output_dir = args.output_dir or (args.results_dir / "extended_eval")
    report = evaluate(
        results_dir=args.results_dir,
        manifest_path=args.manifest,
        mask_dir=args.mask_dir,
        meta_manifest_path=args.meta_manifest,
        output_dir=output_dir,
        mode=args.mode,
        img_size=args.img_size,
        bootstrap_n=args.bootstrap_n,
        bootstrap_seed=args.bootstrap_seed,
        strict_exec_errors=not args.no_strict_exec_errors,
        max_samples=args.max_samples,
        include_stems=include_stems,
    )
    total = report["extended"]["total"]
    print(
        f"[extended] n={total['samples']} valid={total['valid_responses']} "
        f"TP={total['TP']} FP={total['FP']} TN={total['TN']} FN={total['FN']} "
        f"BalACC={total['Balanced_ACC']} FakeF1={total['Fake_F1']} "
        f"PixelF1={total['localization_all_qualified']['Pixel_F1']} "
        f"BBoxIoU={total['localization_all_qualified']['BBox_IoU']}"
    )
    print(f"[extended] buckets={report['extended']['buckets']}")
    if report["execution_fault_blocking"]["blocked"]:
        print(
            "[BLOCKED] execution faults detected (missing SAM2 masks / invalid GT masks); "
            "see diag_report.json",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
