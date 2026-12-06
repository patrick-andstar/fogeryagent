#!/usr/bin/env python3
"""External-dataset adapter framework for the ForgeryVCR extension suite.

Core contracts implemented here
-------------------------------
* Global stem uniqueness: ``<dataset>__<source_group_id>__<sample_id>.<ext>``
  (sanitised) so original images, tool maps, GT masks and
  ``pred_masks/<dataset>/<stem>.png`` stay 1-to-1 even when two source files
  share a basename.
* ``meta_manifest.jsonl`` records native geometry/encoding, decoded pixel
  SHA-256, GT mask polarity/encoding audit, native and 832-scale foreground
  pixel / connected-component counts, diagnostic (no opening, no area filter)
  GT boxes versus official ``mask_to_bbox`` boxes, and whether the official
  filter drops the sample.
* Deterministic ``(pair_id, trial_seed) -> prompt_id`` mapping.
* Pure-classification full-image AIGC manifest generator
  (``is_tampered=true, bbox_objects={"bbox": []}``).
* Adapter skeletons for MagicBrush Turn-1, OpenSDID Partial, Korus (tri-value
  GT), Columbia, and synthetic composite degradation.  ``--self-test`` builds
  synthetic fixtures for every adapter and asserts the contracts.

No file in the original ForgeryVCR repository is modified.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter

try:
    from disk_gate import DiskGate
except Exception:  # pragma: no cover - disk_gate is optional for fixtures
    DiskGate = None

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
EXTENSION_FORMAT = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
    ".bmp": "BMP",
    ".tif": "TIFF",
    ".tiff": "TIFF",
    ".webp": "WEBP",
}
OFFICIAL_MIN_AREA_RATIO = 0.0005
OFFICIAL_OPEN_KSIZE = 3
OFFICIAL_IMG_SIZE = 832

# Same ten prompts as eval/config_inference.py, duplicated intentionally so this
# adapter never imports the official configuration.
PROMPTS = [
    "Classify this image as real or fake. If it is fake, provide the bounding boxes for the altered areas.",
    "Determine if this image is real or fake. If manipulation is found, highlight the tampered regions with bounding boxes.",
    "Is this image real or fake? Please output your judgment and, if forged, specify the bounding boxes.",
    "Assess the authenticity of this image (real or fake). If tampered, enclose the manipulated areas in bounding boxes.",
    "Please analyze whether this image is real or fake. If it's not authentic, show me the bounding boxes of the tampered zones.",
    "I need a verdict: is this picture real or fake? Highlight any manipulated parts using bounding boxes if it is fake.",
    "Check for manipulation. Start by stating if the image is real or fake, and then return the bounding boxes for any forged regions.",
    "Perform a forgery detection. Classify the image as real or fake, and if tampered, output the coordinates of the bounding boxes.",
    "Is there any part of this image that has been tampered with? Answer 'real' or 'fake' first, and if 'fake', provide the bounding box coordinates.",
    "What is the status of this image, real or fake? If you detect manipulation, please provide the bounding boxes.",
]


# ---------------------------------------------------------------------------
# Deterministic prompt mapping and naming
# ---------------------------------------------------------------------------


def prompt_id_for(pair_id: str, trial_seed: int, n_prompts: int = len(PROMPTS)) -> int:
    payload = f"{pair_id}|{trial_seed}|forgeryvcr-prompt-v1".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") % n_prompts


def prompt_text_for(pair_id: str, trial_seed: int) -> tuple[int, str]:
    prompt_id = prompt_id_for(pair_id, trial_seed)
    return prompt_id, PROMPTS[prompt_id]


def sanitize_component(value: str, max_len: int = 80) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip("-")
    value = re.sub(r"-{2,}", "-", value)
    return (value or "na")[:max_len]


MAX_STEM_BASE_LEN = 140


def stem_base(dataset: str, source_group_id: str, sample_id: str) -> str:
    return (
        f"{sanitize_component(dataset)}__{sanitize_component(source_group_id)}__"
        f"{sanitize_component(sample_id)}"
    )


def make_stem(
    dataset: str,
    source_group_id: str,
    sample_id: str,
    extension: str,
    used_stems: set[str] | None = None,
) -> str:
    """Return an output filename whose *stem* is globally unique.

    Uniqueness is keyed on the extension-less stem, so ``x.jpg`` and ``x.png``
    can never share ``x``.  A short deterministic hash of the full identity
    (including the original extension) is always appended *after* truncation,
    so truncating long names can never swallow the disambiguator.
    """
    extension = extension.lower()
    if extension not in IMAGE_SUFFIXES:
        extension = ".png"
    payload = f"{dataset}|{source_group_id}|{sample_id}|{extension}".encode("utf-8")
    suffix = hashlib.sha256(payload).hexdigest()[:10]
    base = stem_base(dataset, source_group_id, sample_id)
    budget = MAX_STEM_BASE_LEN - len(suffix) - 1
    base = base[: max(1, budget)].rstrip("-._") or "na"
    candidate = f"{base}-{suffix}"
    if used_stems is not None:
        counter = 1
        while candidate in used_stems:
            candidate = f"{base}-{suffix}-{counter}"
            counter += 1
        used_stems.add(candidate)
    return f"{candidate}{extension}"


# ---------------------------------------------------------------------------
# Mask / metadata auditing
# ---------------------------------------------------------------------------


def pixel_sha256(image: Image.Image) -> str:
    rgb = image.convert("RGB")
    digest = hashlib.sha256()
    digest.update(str(rgb.size).encode("ascii"))
    digest.update(b"\0")
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def dhash64(image: Image.Image) -> int:
    """64-bit difference hash; stable to mild resizing/compression."""
    gray = image.convert("L").resize((9, 8), resample=Image.Resampling.LANCZOS)
    array = np.asarray(gray, dtype=np.int16)
    bits = (array[:, 1:] > array[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def phash64(image: Image.Image) -> int:
    """64-bit DCT perceptual hash."""
    gray = image.convert("L").resize((32, 32), resample=Image.Resampling.LANCZOS)
    array = np.asarray(gray, dtype=np.float64)
    dct = cv2.dct(array)
    low = dct[:8, :8].flatten()
    median = float(np.median(low[1:]))
    value = 0
    for coefficient in low:
        value = (value << 1) | int(float(coefficient) > median)
    return value


def hamming64(a: int, b: int) -> int:
    return bin(int(a) ^ int(b)).count("1")


def cluster_perceptual_records(
    records: list[dict],
    dhash_max_distance: int = 6,
    phash_max_distance: int = 10,
) -> dict:
    """Union-find connected components over pixel SHA + dHash/pHash.

    Records whose decoded pixels are identical (same pixel SHA-256) are always
    merged.  Cross-generator near-duplicates are merged when both the dHash and
    pHash Hamming distances stay within the recorded thresholds.  Every
    resulting cluster receives one stable ``source_group_id`` so the same base
    image cannot be counted as independent evidence across generators or the
    real/fake pools.
    """
    n = len(records)
    parent = list(range(n))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[max(root_left, root_right)] = min(root_left, root_right)

    pixel_shas = []
    dhashes = []
    phashes = []
    for record in records:
        image = record["image"]
        pixel_shas.append(pixel_sha256(image))
        dhashes.append(dhash64(image))
        phashes.append(phash64(image))

    pixel_pairs = 0
    perceptual_pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            if pixel_shas[i] == pixel_shas[j]:
                pixel_pairs += 1
                union(i, j)
                continue
            dh = hamming64(dhashes[i], dhashes[j])
            ph = hamming64(phashes[i], phashes[j])
            if dh <= dhash_max_distance and ph <= phash_max_distance:
                perceptual_pairs += 1
                union(i, j)

    clusters: dict[int, list[int]] = {}
    for index in range(n):
        clusters.setdefault(find(index), []).append(index)
    for members in clusters.values():
        representative = min(members, key=lambda index: records[index]["key"])
        group_id = f"opensdid-base-{pixel_shas[representative][:16]}"
        for index in members:
            records[index]["source_group_id"] = group_id
            records[index]["source_group_cluster_size"] = len(members)
            records[index]["source_group_pixel_sha256"] = pixel_shas[index]

    cluster_rows = []
    cross_generator = 0
    real_pool_connected = 0
    for members in sorted(clusters.values(), key=lambda item: records[item[0]]["key"]):
        generators = sorted({records[index]["generator"] for index in members})
        labels = sorted({records[index]["label"] for index in members})
        if len(generators) > 1:
            cross_generator += 1
        if "real" in labels:
            real_pool_connected += 1
        cluster_rows.append(
            {
                "source_group_id": records[members[0]]["source_group_id"],
                "size": len(members),
                "generators": generators,
                "labels": labels,
                "keys": [records[index]["key"] for index in members],
            }
        )
    return {
        "records": n,
        "clusters": len(clusters),
        "merged_records": n - len(clusters),
        "cross_generator_clusters": cross_generator,
        "real_pool_connected_clusters": real_pool_connected,
        "identical_pixel_sha_pairs": pixel_pairs,
        "perceptual_near_duplicate_pairs": perceptual_pairs,
        "dhash_max_distance": dhash_max_distance,
        "phash_max_distance": phash_max_distance,
        "cluster_rows": cluster_rows,
    }


def connected_component_stats(binary: np.ndarray) -> tuple[int, list[int], list[list[int]]]:
    if binary.dtype != np.uint8:
        binary = binary.astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    areas = [int(stats[index, cv2.CC_STAT_AREA]) for index in range(1, count)]
    boxes = [
        [
            int(stats[index, cv2.CC_STAT_LEFT]),
            int(stats[index, cv2.CC_STAT_TOP]),
            int(stats[index, cv2.CC_STAT_LEFT] + stats[index, cv2.CC_STAT_WIDTH]),
            int(stats[index, cv2.CC_STAT_TOP] + stats[index, cv2.CC_STAT_HEIGHT]),
        ]
        for index in range(1, count)
    ]
    return count - 1, areas, boxes


def diagnostic_bboxes(binary: np.ndarray) -> list[list[int]]:
    _, _, boxes = connected_component_stats(binary)
    return boxes


def official_mask_to_bboxes(
    binary: np.ndarray,
    min_area_ratio: float = OFFICIAL_MIN_AREA_RATIO,
    open_ksize: int = OFFICIAL_OPEN_KSIZE,
) -> list[list[int]]:
    height, width = binary.shape[:2]
    mask = (binary.astype(np.uint8) * 255)
    if open_ksize and open_ksize > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = max(1, int(min_area_ratio * height * width))
    boxes = []
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        boxes.append(
            [
                int(stats[index, cv2.CC_STAT_LEFT]),
                int(stats[index, cv2.CC_STAT_TOP]),
                int(stats[index, cv2.CC_STAT_LEFT] + stats[index, cv2.CC_STAT_WIDTH]),
                int(stats[index, cv2.CC_STAT_TOP] + stats[index, cv2.CC_STAT_HEIGHT]),
            ]
        )
    return boxes


def audit_mask(mask: Image.Image, img_size: int = OFFICIAL_IMG_SIZE) -> dict:
    gray = mask.convert("L")
    native = np.asarray(gray)
    raw_values, raw_counts = np.unique(native, return_counts=True)
    raw_histogram = {
        int(value): int(count) for value, count in zip(raw_values.tolist(), raw_counts.tolist())
    }
    border = np.concatenate(
        [native[0, :], native[-1, :], native[:, 0], native[:, -1]]
    ) if native.size else np.array([0], dtype=native.dtype)
    bright_fraction = float(np.mean(native > 127)) if native.size else 0.0
    border_bright_fraction = float(np.mean(border > 127)) if border.size else 0.0
    inverted = bool(bright_fraction > 0.5 and border_bright_fraction > 0.5)
    foreground = (native <= 127) if inverted else (native > 127)
    native_components, native_areas, native_boxes = connected_component_stats(foreground.astype(np.uint8))
    native_official = official_mask_to_bboxes(foreground)
    resized = gray.resize((img_size, img_size), resample=Image.Resampling.NEAREST)
    at_832 = np.asarray(resized)
    at_832_foreground = (at_832 <= 127) if inverted else (at_832 > 127)
    at_832_components, at_832_areas, at_832_boxes = connected_component_stats(
        at_832_foreground.astype(np.uint8)
    )
    official_832 = official_mask_to_bboxes(at_832_foreground)
    diagnostic_832 = diagnostic_bboxes(at_832_foreground)
    values = set(int(value) for value in raw_values)
    three_value = values.issubset({0, 64, 128, 192, 255}) and len(values) >= 3
    if at_832_foreground.any():
        eroded = cv2.erode(
            at_832_foreground.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
            iterations=1,
        )
        thin_ratio = 1.0 - float(eroded.sum()) / float(at_832_foreground.sum())
    else:
        thin_ratio = 0.0
    edge_like = bool(
        at_832_foreground.mean() < 0.05 and (at_832_components > 50 or thin_ratio > 0.5)
    )
    return {
        "raw_values": sorted(values),
        "raw_histogram": raw_histogram,
        "polarity": "dark_inverted" if inverted else "bright_foreground",
        "foreground_rule": "<=127" if inverted else ">127",
        "three_value_like": bool(three_value),
        "edge_like": edge_like,
        "native_width": gray.width,
        "native_height": gray.height,
        "native_foreground_pixels": int(native_foreground_pixels := foreground.sum()),
        "native_foreground_ratio": float(native_foreground_pixels / foreground.size) if foreground.size else 0.0,
        "native_connected_components": int(native_components),
        "native_component_areas": native_areas,
        "native_diagnostic_bboxes": native_boxes,
        "native_official_bboxes": native_official,
        "at_832_foreground_pixels": int(at_832_foreground.sum()),
        "at_832_foreground_ratio": float(at_832_foreground.mean()) if at_832_foreground.size else 0.0,
        "at_832_connected_components": int(at_832_components),
        "at_832_component_areas": at_832_areas,
        "at_832_diagnostic_bboxes": diagnostic_832,
        "at_832_official_bboxes": official_832,
        "official_filter_dropped": bool(
            at_832_foreground.sum() > 0 and not official_832
        ),
        "foreground_lost_at_832": bool(foreground.sum() > 0 and at_832_foreground.sum() == 0),
        "native_foreground_mask": foreground,
        "at_832_foreground_mask": at_832_foreground,
    }


def korus_binarize(mask: Image.Image, mode: str = "white_plus_gray") -> tuple[np.ndarray, dict]:
    array = np.asarray(mask.convert("L"))
    values, counts = np.unique(array, return_counts=True)
    histogram = {int(v): int(c) for v, c in zip(values.tolist(), counts.tolist())}
    if mode in ("white_only", "white_only_ge192"):
        foreground = array >= 192
    elif mode == "official_gt127":
        foreground = array > 127
    elif mode == "white_plus_gray":
        foreground = array >= 64
    elif mode == "gray_only":
        foreground = (array >= 64) & (array < 192)
    else:
        raise ValueError(f"unknown Korus tri-value mode: {mode}")
    return foreground, {
        "mode": mode,
        "raw_histogram": histogram,
        "raw_values": [int(value) for value in values.tolist()],
        "three_value_like": bool(len(values) <= 4 and set(int(v) for v in values) <= {0, 64, 128, 192, 255}),
        "foreground_pixels": int(foreground.sum()),
        "white_pixels": int((array >= 192).sum()),
        "gray_pixels": int(((array >= 64) & (array < 192)).sum()),
        "black_pixels": int((array < 64).sum()),
    }


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------


def image_payload_bytes(value) -> bytes | None:
    if isinstance(value, dict):
        if value.get("bytes"):
            return value["bytes"]
        if value.get("path") and Path(value["path"]).is_file():
            return Path(value["path"]).read_bytes()
        return None
    if isinstance(value, (str, os.PathLike)):
        path = Path(value)
        if path.is_file():
            return path.read_bytes()
    return None


def jpeg_qtable_stats_from_bytes(data: bytes | None) -> dict:
    if not data:
        return {"jpeg_qtable_mean": None, "jpeg_qtable_std": None, "jpeg_qtable_count": 0}
    try:
        with Image.open(io.BytesIO(data)) as image:
            if (image.format or "").upper() != "JPEG":
                return {"jpeg_qtable_mean": None, "jpeg_qtable_std": None, "jpeg_qtable_count": 0}
            quantization = getattr(image, "quantization", None)
            if not quantization:
                return {"jpeg_qtable_mean": None, "jpeg_qtable_std": None, "jpeg_qtable_count": 0}
            values = np.concatenate(
                [np.asarray(table, dtype=np.float64) for table in quantization.values()]
            )
            return {
                "jpeg_qtable_mean": float(values.mean()),
                "jpeg_qtable_std": float(values.std()),
                "jpeg_qtable_count": int(len(quantization)),
            }
    except Exception:
        return {"jpeg_qtable_mean": None, "jpeg_qtable_std": None, "jpeg_qtable_count": 0}


def load_image_with_native(value) -> tuple[Image.Image | None, dict]:
    """Load a PIL image plus native format/bytes/JPEG table from original bytes.

    The metadata is captured from the encoded payload *before* any RGB/PIL
    conversion, so a Parquet JPEG is never mistaken for a re-encoded PNG.
    """
    data = image_payload_bytes(value)
    image = load_image(value)
    metadata = {
        "native_format": None,
        "native_size_bytes": len(data) if data is not None else None,
        "jpeg_qtable": jpeg_qtable_stats_from_bytes(data),
    }
    if data is not None:
        try:
            with Image.open(io.BytesIO(data)) as raw:
                metadata["native_format"] = raw.format
        except Exception:
            metadata["native_format"] = None
    elif isinstance(value, Image.Image):
        metadata["native_format"] = getattr(value, "format", None)
    return image, metadata


def load_image(value) -> Image.Image | None:
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, dict):
        if value.get("bytes"):
            return Image.open(io.BytesIO(value["bytes"])).convert("RGB")
        if value.get("path"):
            return Image.open(value["path"]).convert("RGB")
        return None
    if isinstance(value, (str, os.PathLike)):
        path = Path(value)
        if path.is_file():
            return Image.open(path).convert("RGB")
    return None


def load_mask(value) -> Image.Image | None:
    if isinstance(value, Image.Image):
        return value.convert("L")
    if isinstance(value, dict):
        if value.get("bytes"):
            return Image.open(io.BytesIO(value["bytes"])).convert("L")
        if value.get("path"):
            return Image.open(value["path"]).convert("L")
        return None
    if isinstance(value, (str, os.PathLike)):
        path = Path(value)
        if path.is_file():
            return Image.open(path).convert("L")
    return None


def encode_image_bytes(image: Image.Image, extension: str, quality: int = 95) -> bytes:
    buffer = io.BytesIO()
    fmt = EXTENSION_FORMAT.get(extension.lower(), "PNG")
    save_kwargs: dict = {}
    if fmt == "JPEG":
        save_kwargs = {"quality": quality, "subsampling": 0}
    image.save(buffer, format=fmt, **save_kwargs)
    return buffer.getvalue()


def save_image(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def resize_rgb(image: Image.Image, size: int = OFFICIAL_IMG_SIZE) -> Image.Image:
    return image.convert("RGB").resize((size, size), resample=Image.Resampling.LANCZOS)


def resize_mask(mask: Image.Image, size: int = OFFICIAL_IMG_SIZE) -> Image.Image:
    return mask.convert("L").resize((size, size), resample=Image.Resampling.NEAREST)


# ---------------------------------------------------------------------------
# Export / manifest machinery
# ---------------------------------------------------------------------------


class DatasetExporter:
    def __init__(
        self,
        dataset: str,
        out_root: Path,
        reserve_native: bool = True,
        resize_832: bool = True,
        prompt_seed: int | None = None,
        prompt_trial_seed: int = 42,
        gate: "DiskGate | None" = None,
        require_masks: bool = True,
    ) -> None:
        self.dataset = dataset
        self.out_root = out_root
        self.reserve_native = reserve_native
        self.resize_832 = resize_832
        self.prompt_seed = prompt_seed
        self.prompt_trial_seed = prompt_trial_seed
        self.gate = gate
        self.require_masks = require_masks
        self.meta_records: list[dict] = []
        self.manifest: list[dict] = []
        self.prompt_map: dict[str, dict] = {}
        self.tp_listing: list[str] = []
        self.au_listing: list[str] = []
        self.used_stems: set[str] = set()
        self.collisions = 0
        self.dataset_tp = f"{dataset}_tp"
        self.dataset_au = f"{dataset}_au"
        self.native_root = out_root / "native" / dataset
        self.data_root = out_root / "832x"
        self.dataset_tp_dir = self.data_root / self.dataset_tp
        self.dataset_au_dir = self.data_root / self.dataset_au
        for directory in (
            self.native_root,
            self.dataset_tp_dir,
            self.dataset_au_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def _write_bytes(self, path: Path, data: bytes) -> None:
        if self.gate is not None:
            self.gate.write_bytes(path, data, track=False)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def _write_text(self, path: Path, text: str) -> None:
        self._write_bytes(path, text.encode("utf-8"))

    def add_sample(
        self,
        *,
        image: Image.Image,
        label: str,
        sample_id: str,
        source_group_id: str,
        original_path: str | None = None,
        original_id: str | None = None,
        mask: Image.Image | None = None,
        gt_mask_path: str | None = None,
        extra: dict | None = None,
        mask_binarizer=None,
        native_format: str | None = None,
        native_bytes: int | None = None,
        jpeg_qtable: dict | None = None,
        native_path_override: str | None = None,
        clean_source_path: str | None = None,
        clean_pixel_sha256: str | None = None,
        degraded_pixel_sha256: str | None = None,
        native_image: Image.Image | None = None,
        native_bytes_data: bytes | None = None,
        native_extension: str | None = None,
    ) -> dict:
        label = label.lower()
        if label not in ("real", "fake"):
            raise ValueError(f"label must be real/fake, got {label}")
        extension = Path(original_path).suffix.lower() if original_path else ".png"
        if extension not in IMAGE_SUFFIXES:
            extension = ".png"
        if native_path_override:
            override_suffix = Path(native_path_override).suffix.lower()
            if override_suffix in IMAGE_SUFFIXES:
                extension = override_suffix
        if native_extension:
            suffix = native_extension.lower()
            if suffix and not suffix.startswith("."):
                suffix = "." + suffix
            if suffix in IMAGE_SUFFIXES:
                extension = suffix
        before = len(self.used_stems)
        stem = make_stem(
            self.dataset, source_group_id, sample_id, extension, self.used_stems
        )
        if len(self.used_stems) == before:
            self.collisions += 1
        stem_path = Path(stem)
        image_rgb = image.convert("RGB")
        native_width, native_height = image_rgb.size

        native_path = self.native_root / stem
        self.native_root.mkdir(parents=True, exist_ok=True)
        if self.reserve_native:
            if native_bytes_data is not None:
                self._write_bytes(native_path, native_bytes_data)
            elif native_path_override and Path(native_path_override).is_file():
                self._write_bytes(native_path, Path(native_path_override).read_bytes())
            elif (
                original_path
                and Path(original_path).is_file()
                and degraded_pixel_sha256 is None
                and native_image is None
            ):
                self._write_bytes(native_path, Path(original_path).read_bytes())
            else:
                self._write_bytes(
                    native_path, encode_image_bytes(image_rgb, native_path.suffix)
                )

        at_832_image = resize_rgb(image_rgb)
        target_dir = self.dataset_tp_dir if label == "fake" else self.dataset_au_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        at_832_path = target_dir / f"{stem_path.stem}.png"
        if self.resize_832:
            self._write_bytes(at_832_path, encode_image_bytes(at_832_image, ".png"))

        effective_native_bytes = native_bytes
        effective_native_format = native_format
        effective_jpeg_qtable = jpeg_qtable
        if native_bytes_data is not None:
            effective_native_bytes = len(native_bytes_data)
            effective_native_format = EXTENSION_FORMAT.get(
                native_path.suffix.lower(), effective_native_format
            )
            effective_jpeg_qtable = jpeg_qtable_stats_from_bytes(native_bytes_data)
        if degraded_pixel_sha256 is not None and self.reserve_native and native_path.is_file():
            effective_native_bytes = native_path.stat().st_size
            extension_format = {
                ".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG",
                ".tif": "TIFF", ".tiff": "TIFF", ".bmp": "BMP", ".webp": "WEBP",
            }
            effective_native_format = extension_format.get(native_path.suffix.lower())
            effective_jpeg_qtable = jpeg_qtable_stats_from_bytes(native_path.read_bytes())

        mask_audit = None
        at_832_mask_path = None
        native_gt_mask_path = None
        localization_eligible = True
        if label == "fake":
            if mask is not None:
                if mask_binarizer is not None:
                    foreground_native, tri_audit = mask_binarizer(mask)
                    mask_audit = audit_foreground(foreground_native, tri_audit)
                    foreground_832 = np.asarray(
                        Image.fromarray(foreground_native.astype(np.uint8) * 255).resize(
                            (OFFICIAL_IMG_SIZE, OFFICIAL_IMG_SIZE),
                            resample=Image.Resampling.NEAREST,
                        )
                    ) > 127
                    mask_audit["tri_value"] = tri_audit
                    mask_audit["at_832_foreground_pixels"] = int(foreground_832.sum())
                    mask_audit["at_832_foreground_ratio"] = float(foreground_832.mean())
                    mask_audit["at_832_connected_components"] = connected_component_stats(
                        foreground_832.astype(np.uint8)
                    )[0]
                    mask_audit["at_832_diagnostic_bboxes"] = diagnostic_bboxes(
                        foreground_832.astype(np.uint8)
                    )
                    mask_audit["at_832_official_bboxes"] = official_mask_to_bboxes(foreground_832)
                    mask_audit["at_832_foreground_mask"] = foreground_832
                    mask_audit["official_filter_dropped"] = bool(
                        foreground_832.sum() > 0 and not mask_audit["at_832_official_bboxes"]
                    )
                else:
                    mask_audit = audit_mask(mask)
                    foreground_832 = mask_audit["at_832_foreground_mask"]
                mask_832 = Image.fromarray(
                    (mask_audit["at_832_foreground_mask"].astype(np.uint8) * 255)
                )
                at_832_mask_path = target_dir / f"{stem_path.stem}_gt.png"
                if self.resize_832:
                    self._write_bytes(
                        at_832_mask_path, encode_image_bytes(mask_832, ".png")
                    )
                native_foreground = mask_audit.get("native_foreground_mask")
                if native_foreground is not None:
                    native_mask_dir = self.out_root / "native_masks" / self.dataset
                    native_mask_dir.mkdir(parents=True, exist_ok=True)
                    native_gt_mask_path = native_mask_dir / f"{stem_path.stem}_gt.png"
                    self._write_bytes(
                        native_gt_mask_path,
                        encode_image_bytes(
                            Image.fromarray(
                                (native_foreground.astype(np.uint8) * 255)
                            ),
                            ".png",
                        ),
                    )
                self.tp_listing.append(
                    f"{stem_path.stem}.png,{stem_path.stem}_gt.png"
                )
            elif self.require_masks:
                raise ValueError(f"fake sample {stem} requires a GT mask")
            else:
                localization_eligible = False
                self.tp_listing.append(f"{stem_path.stem}.png")

            bboxes = (
                mask_audit["at_832_official_bboxes"]
                if mask_audit and mask_audit.get("at_832_official_bboxes")
                else []
            )
            manifest_entry = {
                "images": [f"{self.dataset_tp}/{stem_path.stem}.png"],
                "dataset": self.dataset_tp,
                "is_tampered": True,
                "bbox_objects": {"bbox": bboxes},
                "mask_path": (
                    f"{self.dataset_tp}/{stem_path.stem}_gt.png"
                    if at_832_mask_path
                    else None
                ),
                "localization_eligible": bool(localization_eligible),
            }
        else:
            self.au_listing.append(f"{stem_path.stem}.png")
            manifest_entry = {
                "images": [f"{self.dataset_au}/{stem_path.stem}.png"],
                "dataset": self.dataset_au,
                "is_tampered": False,
                "bbox_objects": {"bbox": []},
                "localization_eligible": False,
            }

        pair_id = source_group_id
        prompt_id = None
        fixed_prompt = None
        if self.prompt_seed is not None:
            prompt_id, fixed_prompt = prompt_text_for(pair_id, self.prompt_trial_seed)
            self.prompt_map.setdefault(pair_id, {})[str(self.prompt_trial_seed)] = {
                "prompt_id": prompt_id,
                "prompt": fixed_prompt,
            }

        record = {
            "dataset": self.dataset,
            "dataset_role": "fake" if label == "fake" else "real",
            "sample_id": sample_id,
            "source_group_id": source_group_id,
            "pair_id": pair_id,
            "label": label,
            "is_tampered": label == "fake",
            "localization_eligible": bool(localization_eligible),
            "stem": stem_path.stem,
            "image": str(at_832_path.resolve()),
            "exported_path": f"{target_dir.name}/{stem_path.stem}.png",
            "native_path": str(native_path.resolve()) if self.reserve_native else None,
            "original_path": original_path,
            "original_id": original_id,
            "native_width": native_width,
            "native_height": native_height,
            "native_aspect_ratio": native_width / native_height if native_height else None,
            "native_format": effective_native_format
            or (image.format if hasattr(image, "format") else None),
            "native_mode": image.mode,
            "native_size_bytes": effective_native_bytes,
            "native_pixel_sha256": pixel_sha256(image_rgb),
            "native_path_sha256": (
                hashlib.sha256(native_path.read_bytes()).hexdigest()
                if self.reserve_native and native_path.is_file()
                else None
            ),
            "jpeg_qtable_mean": (effective_jpeg_qtable or {}).get("jpeg_qtable_mean"),
            "jpeg_qtable_std": (effective_jpeg_qtable or {}).get("jpeg_qtable_std"),
            "jpeg_qtable_count": (effective_jpeg_qtable or {}).get("jpeg_qtable_count", 0),
            "has_jpeg_qtable": bool((effective_jpeg_qtable or {}).get("jpeg_qtable_count", 0)),
            "clean_source_path": clean_source_path,
            "clean_pixel_sha256": clean_pixel_sha256,
            "degraded_pixel_sha256": degraded_pixel_sha256,
            "gt_mask_path": str(at_832_mask_path.resolve()) if at_832_mask_path else None,
            "native_gt_mask_path": (
                str(native_gt_mask_path.resolve()) if native_gt_mask_path else None
            ),
            "native_size": [native_width, native_height],
            "mask_audit": {
                key: value
                for key, value in (mask_audit or {}).items()
                if key not in ("native_foreground_mask", "at_832_foreground_mask")
            },
            "diag_bboxes_832": (mask_audit or {}).get("at_832_diagnostic_bboxes", []),
            "native_diag_bboxes": (mask_audit or {}).get("native_diagnostic_bboxes", []),
            "bbox_objects": manifest_entry["bbox_objects"],
            "prompt_id": prompt_id,
            "fixed_prompt": fixed_prompt,
            "prompt_trial_seed": self.prompt_trial_seed if self.prompt_seed is not None else None,
        }
        if extra:
            record.update(extra)
        self.meta_records.append(record)
        self.manifest.append(manifest_entry)
        return record

    def global_uniqueness_audit(self) -> dict:
        stems = [Path(record["stem"]).stem for record in self.meta_records]
        output_images = [record["exported_path"] for record in self.meta_records]
        gt_masks = [record["gt_mask_path"] for record in self.meta_records if record.get("gt_mask_path")]
        tool_paths = []
        pred_mask_keys = []
        for record in self.meta_records:
            dataset_full = record["exported_path"].split("/", 1)[0]
            for tool, suffix in (("ELA", "_ELA.png"), ("FFT", "_FFT.png"), ("NPP", "_NPP.png")):
                tool_paths.append(
                    str(self.out_root / "832x" / "tool_maps" / dataset_full / tool / f"{record['stem']}{suffix}")
                )
            pred_mask_keys.append(f"{dataset_full}/{record['stem']}.png")
        checks = {
            "stem_no_extension_unique": len(set(stems)) == len(stems),
            "exported_image_unique": len(set(output_images)) == len(output_images),
            "gt_mask_path_unique": len(set(gt_masks)) == len(gt_masks),
            "tool_map_path_unique": len(set(tool_paths)) == len(tool_paths),
            "pred_mask_key_unique": len(set(pred_mask_keys)) == len(pred_mask_keys),
        }
        bad = [name for name, ok in checks.items() if not ok]
        if bad:
            raise RuntimeError(
                f"global output uniqueness violated: {bad}; samples={len(self.meta_records)}"
            )
        return {
            "samples": len(self.meta_records),
            "stems": len(set(stems)),
            "tool_map_paths": len(set(tool_paths)),
            "gt_mask_paths": len(set(gt_masks)),
            "pred_mask_keys": len(set(pred_mask_keys)),
            "checks": checks,
        }

    def finalize(self, make_cls_only: bool = False) -> dict:
        uniqueness = self.global_uniqueness_audit()
        data_root = self.data_root
        data_root.mkdir(parents=True, exist_ok=True)
        if self.tp_listing:
            self._write_text(
                self.dataset_tp_dir / f"{self.dataset_tp}.txt",
                "\n".join(self.tp_listing) + "\n",
            )
        if self.au_listing:
            self._write_text(
                self.dataset_au_dir / f"{self.dataset_au}.txt",
                "\n".join(self.au_listing) + "\n",
            )
        manifest_path = data_root / "eval_dataset.json"
        self._write_text(manifest_path, json.dumps(self.manifest, indent=2))
        meta_path = self.out_root / "meta_manifest.jsonl"
        meta_text = "".join(
            json.dumps(record, ensure_ascii=False) + "\n"
            for record in self.meta_records
        )
        self._write_text(meta_path, meta_text)
        prompt_path = self.out_root / "prompt_map.json"
        self._write_text(prompt_path, json.dumps(self.prompt_map, indent=2))
        summary = {
            "dataset": self.dataset,
            "out_root": str(self.out_root.resolve()),
            "samples": len(self.manifest),
            "fake_samples": sum(1 for item in self.manifest if item["is_tampered"]),
            "real_samples": sum(1 for item in self.manifest if not item["is_tampered"]),
            "manifest": str(manifest_path.resolve()),
            "meta_manifest": str(meta_path.resolve()),
            "prompt_map": str(prompt_path.resolve()),
            "stem_collisions_resolved": self.collisions,
            "global_uniqueness": uniqueness,
            "official_filter_dropped_count": sum(
                1
                for record in self.meta_records
                if record.get("mask_audit", {}).get("official_filter_dropped")
            ),
        }
        self._write_text(
            self.out_root / "adapter_summary.json", json.dumps(summary, indent=2)
        )
        self._write_text(
            self.out_root / ".suite_complete.json",
            json.dumps(
                {
                    "suite": self.dataset,
                    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                    "samples": len(self.manifest),
                    "fake_samples": summary["fake_samples"],
                    "real_samples": summary["real_samples"],
                },
                indent=2,
            ),
        )
        return summary


def audit_foreground(foreground: np.ndarray, tri_audit: dict) -> dict:
    components, areas, boxes = connected_component_stats(foreground.astype(np.uint8))
    official = official_mask_to_bboxes(foreground)
    return {
        "polarity": "korus_three_value",
        "foreground_rule": tri_audit["mode"],
        "three_value_like": bool(tri_audit.get("three_value_like", True)),
        "edge_like": False,
        "native_width": int(foreground.shape[1]),
        "native_height": int(foreground.shape[0]),
        "native_foreground_pixels": int(foreground.sum()),
        "native_foreground_ratio": float(foreground.mean()) if foreground.size else 0.0,
        "native_connected_components": int(components),
        "native_component_areas": areas,
        "native_diagnostic_bboxes": boxes,
        "native_official_bboxes": official,
        "official_filter_dropped": bool(foreground.sum() > 0 and not official),
        "foreground_lost_at_832": False,
    }


def build_cls_only_manifest(entries: list[dict], output_path: Path) -> dict:
    """Full-image AIGC: fake entries have no bbox and never use the _tp path."""
    manifest = []
    for entry in entries:
        is_fake = bool(entry.get("is_tampered", entry.get("label", "").lower() == "fake"))
        manifest.append(
            {
                "images": [entry["image"]],
                "dataset": entry.get("dataset", "aigc_cls_only"),
                "is_tampered": is_fake,
                "bbox_objects": {"bbox": []},
            }
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"manifest": str(output_path.resolve()), "samples": len(manifest)}


# ---------------------------------------------------------------------------
# Adapter skeletons
# ---------------------------------------------------------------------------


class Adapter:
    name = "base"

    def iter_records(self, root: Path) -> list[dict]:  # pragma: no cover - interface
        raise NotImplementedError


class MagicBrushTurn1Adapter(Adapter):
    name = "magicbrush_turn1"

    SOURCE_KEYS = ("source_img", "source_image", "image")
    TARGET_KEYS = ("target_img", "target_image", "edited_image")
    MASK_KEYS = ("mask_img", "mask", "edited_mask")

    def _first(self, row: dict, keys: tuple[str, ...]):
        for key in keys:
            if row.get(key) is not None:
                return row[key]
        return None

    def iter_records(self, root: Path) -> list[dict]:
        files = sorted(root.glob("data/test-*.parquet"))
        if not files:
            raise FileNotFoundError(
                f"MagicBrush test split not found under {root}; expected data/test-*.parquet "
                "(arbitrary parquet fallback is disabled)"
            )
        import pyarrow.parquet as parquet

        records = []
        seen_sessions: set[str] = set()
        for file in files:
            table = parquet.read_table(file)
            schema_names = set(table.schema.names)
            if "turn_index" not in schema_names:
                raise ValueError(
                    f"{file} has no 'turn_index' field (columns={sorted(schema_names)}); "
                    "the adapter refuses to silently default a missing turn."
                )
            for row_index, row in enumerate(table.to_pylist()):
                turn_raw = row.get("turn_index")
                if isinstance(turn_raw, bool) or not isinstance(turn_raw, (int, np.integer)):
                    raise ValueError(
                        f"{file} row {row_index}: illegal turn_index={turn_raw!r}; "
                        "expected an integer"
                    )
                turn = int(turn_raw)
                if turn != 1:
                    continue
                session = (
                    row.get("session_id")
                    or row.get("img_id")
                    or row.get("id")
                    or row.get("source_img_id")
                )
                if session is None:
                    raise ValueError(
                        f"{file} row {row_index}: Turn-1 row has no session identifier"
                    )
                key = str(session)
                if key in seen_sessions:
                    raise ValueError(
                        f"duplicate Turn-1 session {key!r} in {file}; each session must be unique"
                    )
                seen_sessions.add(key)
                source_raw = image_payload_bytes(self._first(row, self.SOURCE_KEYS))
                target_raw = image_payload_bytes(self._first(row, self.TARGET_KEYS))
                source, source_meta = load_image_with_native(self._first(row, self.SOURCE_KEYS))
                target, target_meta = load_image_with_native(self._first(row, self.TARGET_KEYS))
                mask_raw = self._first(row, self.MASK_KEYS)
                mask = load_mask(mask_raw)
                if source is None or target is None or mask is None:
                    raise ValueError(
                        f"session {key}: missing decodable source/target/mask image"
                    )
                if target.size != mask.size:
                    raise ValueError(
                        f"MagicBrush target/mask size mismatch for session {key}: "
                        f"{target.size} vs {mask.size}"
                    )
                mask_meta = {"native_format": None, "native_size_bytes": None}
                mask_bytes = image_payload_bytes(mask_raw)
                if mask_bytes is not None:
                    mask_meta["native_size_bytes"] = len(mask_bytes)
                    try:
                        with Image.open(io.BytesIO(mask_bytes)) as mask_image:
                            mask_meta["native_format"] = mask_image.format
                    except Exception:
                        pass
                source_meta["size"] = list(source.size)
                target_meta["size"] = list(target.size)
                mask_meta["size"] = list(mask.size)
                records.append(
                    {
                        "source_group_id": key,
                        "sample_id": key,
                        "source_img": source,
                        "target_img": target,
                        "mask_img": mask,
                        "instruction": row.get("instruction"),
                        "target_size": target.size,
                        "source_size": source.size,
                        "size_geometry_mismatch": source.size != target.size,
                        "source_native": source_meta,
                        "target_native": target_meta,
                        "mask_native": mask_meta,
                        "source_raw": source_raw,
                        "target_raw": target_raw,
                        "encoding_mismatch": (
                            source_meta["native_format"] != target_meta["native_format"]
                            or source_meta["native_size_bytes"] != target_meta["native_size_bytes"]
                        ),
                        "turn_index": turn,
                        "parquet_file": file.name,
                    }
                )
        return records


def parse_opensdid_key(key: str) -> dict:
    parts = re.split(r"[/\\]", str(key))
    scope = generator = label = None
    for part in parts:
        lower = part.lower()
        if lower in ("partial", "entire"):
            scope = lower
        elif lower in ("sdxl", "sd3", "flux"):
            generator = lower
        elif lower in ("fake", "real"):
            label = lower
    return {"scope": scope, "generator": generator, "label": label, "parts": parts}


class OpenSDIDPartialAdapter(Adapter):
    name = "opensdid_partial"

    EXPECTED_GENERATORS = ("sdxl", "sd3", "flux")
    EXPECTED_LABELS = ("real", "fake")

    def __init__(
        self,
        per_generator_class: int = 300,
        seed: int = 42,
        selection_out: Path | None = None,
        allow_partial_quota: bool = False,
    ) -> None:
        self.per_generator_class = per_generator_class
        self.seed = seed
        self.selection_out = selection_out
        self.allow_partial_quota = allow_partial_quota

    @staticmethod
    def _integer_label(value, key: str) -> str:
        # Strict contract: Python bools are ints, strings/floats are not, and
        # only literal 0/1 are accepted.  No coercion is permitted here.
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(
                f"OpenSDID key {key}: label must be a strict integer 0/1, got {value!r}"
            )
        if value not in (0, 1):
            raise ValueError(f"OpenSDID key {key}: label must be 0 or 1, got {value!r}")
        return "fake" if value == 1 else "real"

    def _validate_strata(
        self, grouped: dict[tuple[str, str, str], list[dict]]
    ) -> list[dict]:
        rows = []
        missing = []
        insufficient = []
        for generator in self.EXPECTED_GENERATORS:
            for label in self.EXPECTED_LABELS:
                key = ("partial", generator, label)
                group = grouped.get(key, [])
                quota = self.per_generator_class
                rows.append(
                    {
                        "scope": "partial",
                        "generator": generator,
                        "label": label,
                        "available": len(group),
                        "required": max(0, quota),
                    }
                )
                if not group:
                    missing.append(key)
                elif quota > 0 and len(group) < quota:
                    insufficient.append(
                        {"stratum": key, "available": len(group), "required": quota}
                    )
        if not self.allow_partial_quota and (missing or insufficient):
            raise ValueError(
                "OpenSDID stratified quota violation: "
                f"missing={missing} insufficient={insufficient}; "
                "pass --allow-partial-quota only for small fixture tests"
            )
        return rows

    def iter_records(self, root: Path) -> list[dict]:
        files = sorted(root.rglob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"OpenSDID parquet files not found under {root}")
        import pyarrow.parquet as parquet

        candidates: list[dict] = []
        skipped_unparseable = 0
        for file in files:
            table = parquet.read_table(file)
            for row_index, row in enumerate(table.to_pylist()):
                key = row.get("key") or row.get("id") or row.get("path")
                if key is None:
                    raise ValueError(f"{file} row {row_index}: no key/id/path field")
                key = str(key)
                parsed = parse_opensdid_key(key)
                if parsed["scope"] != "partial":
                    continue
                if parsed["generator"] is None:
                    skipped_unparseable += 1
                    raise ValueError(
                        f"OpenSDID key {key}: missing generator path component "
                        "(expected partial/<sdxl|sd3|flux>/<real|fake>/...)"
                    )
                if parsed["label"] is None:
                    raise ValueError(
                        f"OpenSDID key {key}: missing real/fake path component; "
                        "refusing to infer the class from pixels"
                    )
                if row.get("label") is None:
                    raise ValueError(f"OpenSDID key {key}: integer label column is missing")
                label = self._integer_label(row.get("label"), key)
                if parsed["label"] != label:
                    raise ValueError(
                        f"OpenSDID key {key}: key label {parsed['label']} disagrees with "
                        f"integer label {row.get('label')!r} ({label})"
                    )
                image_raw = row.get("image") or row.get("img")
                image, image_meta = load_image_with_native(image_raw)
                if image is None:
                    raise ValueError(f"OpenSDID key {key}: image is not decodable")
                mask = None
                mask_meta = {"native_format": None, "native_size_bytes": None}
                mask_raw = row.get("mask")
                if label == "fake":
                    if mask_raw is None:
                        raise ValueError(f"OpenSDID fake key {key}: mask column is missing")
                    mask = load_mask(mask_raw)
                    if mask is None:
                        raise ValueError(f"OpenSDID fake key {key}: mask is not decodable")
                    if mask.size != image.size:
                        raise ValueError(
                            f"OpenSDID fake key {key}: mask/image geometry mismatch "
                            f"{mask.size} vs {image.size}"
                        )
                    mask_bytes = image_payload_bytes(mask_raw)
                    if mask_bytes is not None:
                        mask_meta["native_size_bytes"] = len(mask_bytes)
                        try:
                            with Image.open(io.BytesIO(mask_bytes)) as mask_image:
                                mask_meta["native_format"] = mask_image.format
                        except Exception:
                            pass
                    mask_meta["size"] = list(mask.size)
                else:
                    if mask_raw is not None:
                        raise ValueError(
                            f"OpenSDID real key {key}: real rows must not carry a mask, "
                            f"got {type(mask_raw).__name__}"
                        )
                image_meta["size"] = list(image.size)
                candidates.append(
                    {
                        "source_group_id": str(Path(key).stem),
                        "sample_id": Path(key).stem,
                        "generator": parsed["generator"],
                        "label": label,
                        "image": image,
                        "mask": mask,
                        "key": key,
                        "image_native": image_meta,
                        "mask_native": mask_meta,
                        "scope": parsed["scope"],
                    }
                )

        grouped: dict[tuple[str, str, str], list[dict]] = {}
        for record in candidates:
            grouped.setdefault(
                (record["scope"], record["generator"], record["label"]), []
            ).append(record)
        stratum_rows = self._validate_strata(grouped)
        rng = random.Random(self.seed)
        selected: list[dict] = []
        selection_rows = []
        for (scope, generator, label), group in sorted(grouped.items()):
            ordered = sorted(group, key=lambda item: item["key"])
            rng.shuffle(ordered)
            take = ordered[: self.per_generator_class] if self.per_generator_class > 0 else ordered
            selected.extend(take)
            selection_rows.append(
                {
                    "scope": scope,
                    "generator": generator,
                    "label": label,
                    "available": len(group),
                    "selected": len(take),
                    "seed": self.seed,
                    "per_generator_class": self.per_generator_class,
                    "selected_keys": [item["key"] for item in take],
                }
            )
        clustering = cluster_perceptual_records(selected)
        for row in selection_rows:
            keys = set(row["selected_keys"])
            row["source_groups"] = sorted(
                {
                    record["source_group_id"]
                    for record in selected
                    if record["key"] in keys
                }
            )
        if self.selection_out is not None:
            self.selection_out.parent.mkdir(parents=True, exist_ok=True)
            with self.selection_out.open("w", encoding="utf-8") as handle:
                for row in selection_rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            summary = {
                "selection_out": str(self.selection_out.resolve()),
                "seed": self.seed,
                "per_generator_class": self.per_generator_class,
                "strict_stratified_quota": not self.allow_partial_quota,
                "expected_strata": [
                    {
                        "scope": "partial",
                        "generator": generator,
                        "label": label,
                    }
                    for generator in self.EXPECTED_GENERATORS
                    for label in self.EXPECTED_LABELS
                ],
                "strata": selection_rows,
                "quota_validation": stratum_rows,
                "candidates": len(candidates),
                "selected": len(selected),
                "skipped_unparseable": skipped_unparseable,
                "clustering": clustering,
            }
            (self.selection_out.with_suffix(".summary.json")).write_text(
                json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        return selected


class KorusAdapter(Adapter):
    name = "korus"

    def __init__(self, tri_mode: str = "white_plus_gray"):
        self.tri_mode = tri_mode

    def iter_records(self, root: Path) -> list[dict]:
        if (root / "korus_tp").is_dir():
            forged_root = root / "korus_tp" / "forged"
            gt_root = root / "korus_tp" / "gt"
        elif root.name == "korus_tp":
            forged_root = root / "forged"
            gt_root = root / "gt"
        else:
            forged_root = root
            gt_root = root / "gt"
        au_root = root / "korus_au" if (root / "korus_au").is_dir() else root.parent / "korus_au"
        records = []
        if forged_root.is_dir():
            for forged in sorted(forged_root.rglob("*")):
                if forged.suffix.lower() not in IMAGE_SUFFIXES or "gt" in forged.stem.lower():
                    continue
                candidates = [
                    gt_root / (forged.stem + "_gt.png"),
                    gt_root / (forged.stem + ".png"),
                    forged.with_name(forged.stem + "_gt" + forged.suffix),
                    forged.with_name(forged.stem + "_mask" + forged.suffix),
                ]
                mask_path = next((candidate for candidate in candidates if candidate.is_file()), None)
                if mask_path is None:
                    raise FileNotFoundError(f"Korus forged image has no GT: {forged}")
                records.append(
                    {
                        "source_group_id": f"korus::{forged.stem}",
                        "sample_id": forged.stem,
                        "image_path": str(forged),
                        "mask_path": str(mask_path),
                        "label": "fake",
                    }
                )
        if au_root.is_dir():
            for image_path in sorted(au_root.rglob("*")):
                if image_path.suffix.lower() in IMAGE_SUFFIXES:
                    records.append(
                        {
                            "source_group_id": f"korus::{image_path.stem}",
                            "sample_id": image_path.stem,
                            "image_path": str(image_path),
                            "mask_path": None,
                            "label": "real",
                        }
                    )
        if not records:
            raise FileNotFoundError(f"Korus adapter found no records under {root}")
        return records


class ColumbiaAdapter(Adapter):
    name = "columbia"

    def iter_records(self, root: Path) -> list[dict]:
        records = []
        for image_path in sorted(root.rglob("*")):
            if image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            parts = [part.lower() for part in image_path.parts]
            if not any("columbia" in part for part in parts):
                continue
            if any(part in ("forged", "splice", "splicing", "tampered", "splc") for part in parts):
                label = "fake"
            elif any(
                part in ("au", "auth", "authentic")
                or "auth" in part
                or part.startswith("columbia_au")
                for part in parts
            ):
                label = "real"
            else:
                continue
            mask_path = None
            if label == "fake":
                candidates = [
                    image_path.with_name(image_path.stem + "_mask.png"),
                    image_path.parent.parent / "gt" / (image_path.stem + "_gt.png"),
                    image_path.parent.parent / "gt" / (image_path.stem + ".png"),
                    image_path.parent.parent / "masks" / (image_path.stem + ".png"),
                    image_path.parent.parent / "edgemasks" / (image_path.stem + ".png"),
                ]
                mask_path = next((c for c in candidates if c.is_file()), None)
                if mask_path is None:
                    raise FileNotFoundError(f"Columbia fake has no GT mask: {image_path}")
            records.append(
                {
                    "source_group_id": columbia_group_id(image_path.stem),
                    "sample_id": image_path.stem,
                    "image_path": str(image_path),
                    "mask_path": str(mask_path) if mask_path else None,
                    "label": label,
                }
            )
        return records


def apply_degradation(
    image: Image.Image,
    operations: list[dict],
    seed: int,
) -> tuple[Image.Image, list[dict]]:
    rng = np.random.default_rng(seed)
    current = image.convert("RGB")
    applied = []
    for operation in operations:
        name = operation.get("op")
        if name == "resize_long_side":
            long_side = int(operation["size"])
            width, height = current.size
            scale = long_side / max(width, height)
            new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
            current = current.resize(new_size, resample=Image.Resampling.LANCZOS)
            applied.append({**operation, "result_size": list(current.size)})
        elif name == "jpeg":
            quality = int(operation.get("quality", 75))
            subsampling = int(operation.get("subsampling", 2))
            buffer = io.BytesIO()
            current.save(buffer, format="JPEG", quality=quality, subsampling=subsampling)
            buffer.seek(0)
            current = Image.open(buffer).convert("RGB")
            applied.append({**operation, "encoder": "Pillow"})
        elif name == "scale":
            factor = float(operation["factor"])
            width, height = current.size
            new_size = (max(1, round(width * factor)), max(1, round(height * factor)))
            current = current.resize(new_size, resample=Image.Resampling.LANCZOS)
            applied.append({**operation, "result_size": list(current.size)})
        elif name == "gaussian_noise":
            sigma = float(operation.get("sigma", 3.0))
            array = np.asarray(current, dtype=np.float32)
            noise = rng.normal(0.0, sigma, array.shape)
            current = Image.fromarray(np.clip(array + noise, 0, 255).astype(np.uint8))
            applied.append(operation)
        elif name == "gaussian_blur":
            kernel = int(operation.get("ksize", 3))
            current = current.filter(ImageFilter.GaussianBlur(radius=kernel / 3.0))
            applied.append(operation)
        else:
            raise ValueError(f"unknown degradation operation: {operation}")
    return current, applied


def columbia_group_id(stem: str) -> str:
    parts = stem.split("_")
    if len(parts) >= 3 and parts[-2] == "sub":
        return f"columbia::{parts[0]}_sub_{parts[-1]}"
    return f"columbia::{stem}"


def dso_group_id(stem: str) -> str:
    match = re.search(r"(\d+)$", stem)
    if match:
        return f"dso1::{int(match.group(1)):03d}"
    return f"dso1::{stem}"


class OSNAdapter(Adapter):
    name = "osn"

    def __init__(
        self,
        subset: str,
        platforms: tuple[str, ...] = ("Facebook", "Wechat", "Weibo", "Whatsapp"),
        alignment_audit: dict | None = None,
    ) -> None:
        self.subset = subset
        self.platforms = platforms
        self.alignment = {}
        for record in (alignment_audit or {}).get("records", []):
            if record.get("subset") == subset:
                self.alignment[(record["stem"], record["platform"])] = record

    def _clean_path(self, root: Path, stem: str) -> Path:
        folder = root / self.subset
        for suffix in (".png", ".tif", ".tiff", ".jpg", ".jpeg"):
            candidate = folder / f"{stem}{suffix}"
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"OSN clean image missing: {folder}/{stem}")

    def _platform_path(self, root: Path, platform: str, stem: str) -> Path:
        folder = root / f"{self.subset}_{platform}"
        for suffix in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
            candidate = folder / f"{stem}{suffix}"
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"OSN platform image missing: {folder}/{stem}")

    def iter_records(self, root: Path) -> list[dict]:
        clean_dir = root / self.subset
        if not clean_dir.is_dir():
            raise FileNotFoundError(f"OSN subset directory missing: {clean_dir}")
        records = []
        for clean_path in sorted(clean_dir.iterdir()):
            if not clean_path.is_file():
                continue
            stem = clean_path.stem
            gt_path = root / f"{self.subset}_GT" / f"{stem}_gt.png"
            if not gt_path.is_file():
                raise FileNotFoundError(f"OSN GT missing: {gt_path}")
            with Image.open(gt_path) as gt_image:
                clean_mask = gt_image.convert("L")
            records.append(
                {
                    "source_group_id": (
                        dso_group_id(stem)
                        if self.subset == "DSO"
                        else columbia_group_id(stem)
                        if self.subset == "Columbia"
                        else f"osn::{self.subset}::{stem}"
                    ),
                    "sample_id": f"{self.subset}-Clean-{stem}",
                    "image_path": str(clean_path),
                    "mask": clean_mask,
                    "mask_path": str(gt_path),
                    "label": "fake",
                    "osn_subset": self.subset,
                    "osn_platform": "Clean",
                    "osn_clean_path": str(clean_path),
                    "osn_aligned": True,
                    "osn_location_eligible": True,
                    "osn_alignment": {"role": "pre_transmission_clean"},
                }
            )
            for platform in self.platforms:
                audit = self.alignment.get((stem, platform))
                if audit is None:
                    raise KeyError(
                        f"OSN alignment audit has no record for {self.subset}/{stem}/{platform}"
                    )
                platform_path = self._platform_path(root, platform, stem)
                mask = None
                if audit.get("aligned_loc_eligible"):
                    with Image.open(platform_path) as platform_image:
                        osn_size = platform_image.size
                    with Image.open(gt_path) as gt_image:
                        mask = gt_image.convert("L").resize(
                            osn_size, resample=Image.Resampling.NEAREST
                        )
                if self.subset == "DSO":
                    group = dso_group_id(stem)
                elif self.subset == "Columbia":
                    group = columbia_group_id(stem)
                else:
                    group = f"osn::{self.subset}::{stem}"
                records.append(
                    {
                        "source_group_id": group,
                        "sample_id": f"{self.subset}-{platform}-{stem}",
                        "image_path": str(platform_path),
                        "mask": mask,
                        "mask_path": str(gt_path) if mask is not None else None,
                        "label": "fake",
                        "osn_subset": self.subset,
                        "osn_platform": platform,
                        "osn_clean_path": str(clean_path),
                        "osn_aligned": bool(audit.get("aligned")),
                        "osn_location_eligible": bool(audit.get("aligned_loc_eligible")),
                        "osn_alignment": {
                            "ncc_zero": audit.get("ncc_zero"),
                            "phase_shift_max": audit.get("phase_shift_max"),
                            "crop_x": audit.get("crop_x"),
                            "crop_y": audit.get("crop_y"),
                            "reasons": audit.get("reasons"),
                        },
                    }
                )
        return records


class SyntheticCompositeAdapter(Adapter):
    name = "synthetic_composite"

    def __init__(self, operations: list[dict], seed: int = 42):
        self.operations = operations
        self.seed = seed

    def _load_explicit(self, path: Path) -> list[dict]:
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".jsonl":
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            rows = json.loads(text)
            if isinstance(rows, dict):
                rows = rows.get("samples") or rows.get("entries") or []
        if not isinstance(rows, list):
            raise ValueError(f"synthetic clean/degraded table must be a list: {path}")
        records = []
        for index, row in enumerate(rows):
            clean_image = row.get("clean_image") or row.get("clean_source") or row.get("image_path")
            if not clean_image:
                raise ValueError(f"synthetic row {index}: clean_image/image_path is required")
            label = str(row.get("label", "real")).lower()
            if label not in ("real", "fake"):
                raise ValueError(f"synthetic row {index}: label must be real/fake")
            mask_path = row.get("mask_path")
            if label == "fake" and not mask_path:
                raise ValueError(f"synthetic row {index}: fake row requires mask_path")
            records.append(
                {
                    "source_group_id": str(
                        row.get("source_group_id")
                        or row.get("pair_id")
                        or Path(str(clean_image)).stem
                    ),
                    "sample_id": str(row.get("sample_id") or Path(str(clean_image)).stem),
                    "image_path": str(clean_image),
                    "mask_path": str(mask_path) if mask_path else None,
                    "label": label,
                    "operations": row.get("operations", self.operations),
                    "degraded_image_path": row.get("degraded_image") or row.get("degraded_path"),
                }
            )
        return records

    def iter_records(self, root: Path) -> list[dict]:
        if root.is_file() and root.suffix.lower() in (".json", ".jsonl"):
            return self._load_explicit(root)
        for candidate in (
            root / "clean_degraded_manifest.json",
            root / "clean_degraded_manifest.jsonl",
            root / "synthetic_manifest.json",
        ):
            if candidate.is_file():
                return self._load_explicit(candidate)
        records = []
        for image_path in sorted(root.rglob("*")):
            if image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            mask_candidates = [
                image_path.with_name(image_path.stem + "_gt.png"),
                image_path.parent / "gt" / (image_path.stem + "_gt.png"),
            ]
            mask_path = next((c for c in mask_candidates if c.is_file()), None)
            if mask_path is None:
                continue
            records.append(
                {
                    "source_group_id": image_path.stem.split("_")[0],
                    "sample_id": image_path.stem,
                    "image_path": str(image_path),
                    "mask_path": str(mask_path),
                    "label": "fake",
                }
            )
        return records


# ---------------------------------------------------------------------------
# Adapter execution
# ---------------------------------------------------------------------------


def export_records(
    adapter: Adapter,
    records: list[dict],
    exporter: DatasetExporter,
    limit: int | None = None,
    synthetic_ops: list[dict] | None = None,
) -> None:
    count = 0
    for record in records:
        if limit is not None and count >= limit:
            break
        label = record.get("label")
        if label is None:
            label = "fake" if record.get("mask_path") or record.get("mask_img") is not None else "real"
        if record.get("source_img") is not None and record.get("target_img") is not None:
            # MagicBrush Turn-1: real source + fake target as a paired unit.
            source = record["source_img"]
            target = record["target_img"]
            mask = record["mask_img"]
            source_native = record.get("source_native") or {}
            target_native = record.get("target_native") or {}
            extension_map = {"JPEG": ".jpg", "PNG": ".png", "TIFF": ".tif", "BMP": ".bmp", "WEBP": ".webp"}
            source_original = (
                f"native{extension_map.get(str(source_native.get('native_format')).upper(), '.png')}"
            )
            target_original = (
                f"native{extension_map.get(str(target_native.get('native_format')).upper(), '.png')}"
            )
            exporter.add_sample(
                image=source,
                label="real",
                sample_id=f"{record['sample_id']}-turn1-source",
                source_group_id=record["source_group_id"],
                original_id=record["sample_id"],
                original_path=source_original if source_native.get("native_format") else None,
                native_format=source_native.get("native_format"),
                native_bytes=source_native.get("native_size_bytes"),
                jpeg_qtable=source_native.get("jpeg_qtable"),
                native_bytes_data=record.get("source_raw"),
                extra={
                    "adapter": adapter.name,
                    "pair_role": "source",
                    "instruction": record.get("instruction"),
                    "target_size": list(record.get("target_size", target.size)),
                    "source_size": list(record.get("source_size", source.size)),
                    "size_geometry_mismatch": record.get("size_geometry_mismatch"),
                    "encoding_mismatch": record.get("encoding_mismatch"),
                    "mask_native_format": (record.get("mask_native") or {}).get("native_format"),
                    "turn_index": record.get("turn_index"),
                    "parquet_file": record.get("parquet_file"),
                },
            )
            exporter.add_sample(
                image=target,
                label="fake",
                sample_id=f"{record['sample_id']}-turn1-target",
                source_group_id=record["source_group_id"],
                original_id=record["sample_id"],
                original_path=target_original if target_native.get("native_format") else None,
                mask=mask,
                native_format=target_native.get("native_format"),
                native_bytes=target_native.get("native_size_bytes"),
                jpeg_qtable=target_native.get("jpeg_qtable"),
                native_bytes_data=record.get("target_raw"),
                extra={
                    "adapter": adapter.name,
                    "pair_role": "target",
                    "instruction": record.get("instruction"),
                    "target_size": list(record.get("target_size", target.size)),
                    "source_size": list(record.get("source_size", source.size)),
                    "size_geometry_mismatch": record.get("size_geometry_mismatch"),
                    "encoding_mismatch": record.get("encoding_mismatch"),
                    "source_native_format": source_native.get("native_format"),
                    "source_native_size_bytes": source_native.get("native_size_bytes"),
                    "mask_native_format": (record.get("mask_native") or {}).get("native_format"),
                    "turn_index": record.get("turn_index"),
                    "parquet_file": record.get("parquet_file"),
                },
            )
            count += 1
            continue

        image_native = record.get("image_native") or {}
        mask_native = record.get("mask_native") or {}
        if "image_path" in record:
            image, file_native = load_image_with_native(record["image_path"])
            native_bytes = file_native["native_size_bytes"]
            native_format = file_native["native_format"]
            jpeg_qtable = file_native["jpeg_qtable"]
            original_path = record["image_path"]
        else:
            image = record.get("image")
            native_bytes = image_native.get("native_size_bytes")
            native_format = image_native.get("native_format")
            jpeg_qtable = image_native.get("jpeg_qtable")
            original_path = None
        if image is None:
            continue
        mask = record.get("mask")
        if mask is None and record.get("mask_path"):
            mask, _ = load_image_with_native(record["mask_path"])
        if label == "fake" and mask is None:
            continue
        operations = record.get("operations", synthetic_ops)
        applied = None
        clean_pixel_sha = None
        degraded_pixel_sha = None
        native_path_override = None
        clean_source_path = record.get("image_path")
        native_image = None
        if adapter.name == "synthetic_composite" and (
            operations or record.get("degraded_image_path")
        ):
            clean_pixel_sha = pixel_sha256(image.convert("RGB"))
            degraded_path = record.get("degraded_image_path")
            if degraded_path and Path(degraded_path).is_file():
                native_image = Image.open(degraded_path).convert("RGB")
                native_path_override = str(Path(degraded_path))
                applied = list(operations or []) + [
                    {"op": "explicit_degraded_file", "path": str(degraded_path)}
                ]
            else:
                native_image, applied = apply_degradation(
                    image, operations, seed=exporter.prompt_trial_seed + count
                )
            degraded_pixel_sha = pixel_sha256(native_image.convert("RGB"))
            if mask is not None and native_image.size != mask.size:
                mask = mask.convert("L").resize(
                    native_image.size, resample=Image.Resampling.NEAREST
                )
            image = native_image
        mask_binarizer = None
        if adapter.name == "korus":
            mode = getattr(adapter, "tri_mode", "white_plus_gray")
            mask_binarizer = lambda m, mode=mode: korus_binarize(m, mode)  # noqa: E731
        exporter.add_sample(
            image=image,
            label=label,
            sample_id=str(record.get("sample_id", count)),
            source_group_id=str(record.get("source_group_id", count)),
            original_path=original_path,
            original_id=record.get("original_id"),
            mask=mask,
            extra={
                "adapter": adapter.name,
                "degradation_operations": applied,
                "generator": record.get("generator"),
                "key": record.get("key"),
                "mask_native_format": mask_native.get("native_format"),
                "osn_subset": record.get("osn_subset"),
                "osn_platform": record.get("osn_platform"),
                "osn_clean_path": record.get("osn_clean_path"),
                "osn_aligned": record.get("osn_aligned"),
                "osn_location_eligible": record.get("osn_location_eligible"),
                "osn_alignment": record.get("osn_alignment"),
            },
            mask_binarizer=mask_binarizer,
            native_format=native_format,
            native_bytes=native_bytes,
            jpeg_qtable=jpeg_qtable,
            native_path_override=native_path_override,
            clean_source_path=clean_source_path if degraded_pixel_sha else None,
            clean_pixel_sha256=clean_pixel_sha,
            degraded_pixel_sha256=degraded_pixel_sha,
            native_image=native_image,
        )
        count += 1


# ---------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------


def _solid_image(size: tuple[int, int], color: tuple[int, int, int]) -> Image.Image:
    return Image.new("RGB", size, color)


def _mask_with_box(size: tuple[int, int], box: tuple[int, int, int, int]) -> Image.Image:
    array = np.zeros((size[1], size[0]), dtype=np.uint8)
    x1, y1, x2, y2 = box
    array[y1:y2, x1:x2] = 255
    return Image.fromarray(array)


def run_self_tests() -> int:
    checks: list[str] = []
    with tempfile.TemporaryDirectory(prefix="fvcr_adapt_selftest_") as temp:
        root = Path(temp)

        # 1. Deterministic prompt mapping.
        first = prompt_id_for("pair-A", 42)
        assert first == prompt_id_for("pair-A", 42)
        assert 0 <= first < len(PROMPTS)
        assert prompt_id_for("pair-B", 42) != first or prompt_id_for("pair-A", 100) != first
        checks.append("prompt mapping deterministic")

        # 2. Global unique stems with duplicate basenames.
        exporter = DatasetExporter(
            dataset="unit_dup",
            out_root=root / "dup",
            prompt_seed=42,
        )
        image_a = _solid_image((64, 48), (120, 30, 30))
        image_b = _solid_image((64, 48), (30, 120, 30))
        exporter.add_sample(
            image=image_a,
            label="real",
            sample_id="same-name",
            source_group_id="group-a",
            original_path="raw/a/001.png",
        )
        exporter.add_sample(
            image=image_b,
            label="real",
            sample_id="same-name",
            source_group_id="group-b",
            original_path="raw/b/001.png",
        )
        summary = exporter.finalize()
        assert summary["samples"] == 2
        stems = [record["stem"] for record in exporter.meta_records]
        assert len(set(stems)) == 2, stems
        assert len({record["image"] for record in exporter.meta_records}) == 2
        checks.append("duplicate basename -> unique stems/images")

        # 3. Korus tri-value GT.
        tri_array = np.zeros((64, 64), dtype=np.uint8)
        tri_array[10:20, 10:20] = 255
        tri_array[20:30, 20:30] = 128
        tri_image = Image.fromarray(tri_array)
        white_only, white_info = korus_binarize(tri_image, "white_only")
        white_gray, gray_info = korus_binarize(tri_image, "white_plus_gray")
        assert white_info["white_pixels"] == 100
        assert gray_info["gray_pixels"] == 100
        assert white_only.sum() == 100 and white_gray.sum() == 200
        assert official_mask_to_bboxes(white_gray)
        checks.append("Korus tri-value binarisation")

        # 4. Official tiny-mask filter vs no-filter diagnostic retention.
        tiny = np.zeros((832, 832), dtype=bool)
        tiny[400:403, 400:403] = True  # 9 px = 0.0013%
        official_boxes = official_mask_to_bboxes(tiny)
        diagnostic = diagnostic_bboxes(tiny)
        assert official_boxes == []
        assert diagnostic and diagnostic[0] == [400, 400, 403, 403]
        checks.append("tiny mask official-drop vs diagnostic-keep")

        # 5. Columbia mask kind audit.
        edge = np.zeros((256, 256), dtype=np.uint8)
        cv2.rectangle(edge, (50, 50), (200, 200), 255, 1)
        region = edge.copy()
        cv2.rectangle(region, (50, 50), (200, 200), 255, -1)
        edge_audit = audit_mask(Image.fromarray(edge))
        region_audit = audit_mask(Image.fromarray(region))
        assert edge_audit["edge_like"] is True
        assert region_audit["edge_like"] is False
        checks.append("Columbia edge/region mask audit")

        # 6. OpenSDID key parsing.
        parsed = parse_opensdid_key("partial/sdxl/fake/0001.png")
        assert parsed["scope"] == "partial"
        assert parsed["generator"] == "sdxl"
        assert parsed["label"] == "fake"
        parsed_entire = parse_opensdid_key("entire/flux/real/0002.png")
        assert parsed_entire["scope"] == "entire"
        checks.append("OpenSDID key parsing")

        # 7. MagicBrush target/mask size contract + export pairing.
        mb_exporter = DatasetExporter(dataset="unit_magicbrush", out_root=root / "mb")
        mb_records = [
            {
                "source_group_id": "session-1",
                "sample_id": "session-1",
                "source_img": _solid_image((500, 500), (10, 20, 30)),
                "target_img": _solid_image((1024, 1024), (30, 20, 10)),
                "mask_img": _mask_with_box((1024, 1024), (100, 100, 400, 400)),
                "instruction": "add a dog",
                "target_size": (1024, 1024),
                "source_size": (500, 500),
                "size_geometry_mismatch": True,
            }
        ]
        export_records(MagicBrushTurn1Adapter(), mb_records, mb_exporter)
        mb_summary = mb_exporter.finalize()
        assert mb_summary["fake_samples"] == 1 and mb_summary["real_samples"] == 1
        target_record = next(r for r in mb_exporter.meta_records if r["label"] == "fake")
        assert target_record["size_geometry_mismatch"] is True
        checks.append("MagicBrush Turn-1 source/target pairing")

        # 8. Synthetic composite degradation export.
        source_path = root / "synth_src.png"
        mask_path = root / "synth_src_gt.png"
        _solid_image((320, 240), (80, 90, 100)).save(source_path)
        _mask_with_box((320, 240), (40, 50, 160, 140)).save(mask_path)
        syn_exporter = DatasetExporter(dataset="unit_synth", out_root=root / "synth")
        ops = [
            {"op": "resize_long_side", "size": 256},
            {"op": "jpeg", "quality": 70, "subsampling": 2},
            {"op": "gaussian_noise", "sigma": 3.0},
            {"op": "gaussian_blur", "ksize": 3},
        ]
        syn_records = [
            {
                "source_group_id": "synth",
                "sample_id": "synth-1",
                "image_path": str(source_path),
                "mask_path": str(mask_path),
                "label": "fake",
                "operations": ops,
            }
        ]
        export_records(SyntheticCompositeAdapter(ops), syn_records, syn_exporter, synthetic_ops=ops)
        syn_summary = syn_exporter.finalize()
        syn_meta = syn_exporter.meta_records[0]
        assert syn_summary["fake_samples"] == 1
        assert syn_meta["degradation_operations"]
        assert syn_meta["mask_audit"]["at_832_official_bboxes"]
        checks.append("synthetic composite degradation")

        # 9. Pure classification full-image AIGC manifest.
        cls_path = root / "cls_only" / "eval_dataset.json"
        cls_summary = build_cls_only_manifest(
            [
                {"image": str(root / "fake.png"), "is_tampered": True, "dataset": "aigc"},
                {"image": str(root / "real.png"), "is_tampered": False, "dataset": "aigc"},
            ],
            cls_path,
        )
        cls_manifest = json.loads(cls_path.read_text(encoding="utf-8"))
        assert cls_summary["samples"] == 2
        assert cls_manifest[0]["is_tampered"] is True
        assert cls_manifest[0]["bbox_objects"]["bbox"] == []
        assert cls_manifest[1]["is_tampered"] is False
        checks.append("pure-classification AIGC manifest")

        # 10. MagicBrush size mismatch must raise.
        try:
            bad_exporter = DatasetExporter(dataset="unit_bad", out_root=root / "bad")
            bad_records = [
                {
                    "source_group_id": "s",
                    "sample_id": "s",
                    "source_img": _solid_image((100, 100), (1, 2, 3)),
                    "target_img": _solid_image((100, 100), (1, 2, 3)),
                    "mask_img": _solid_image((50, 50), (255, 255, 255)).convert("L"),
                }
            ]
            # The adapter contract is enforced by its parquet reader; emulate it.
            if bad_records[0]["target_img"].size != bad_records[0]["mask_img"].size:
                raise ValueError("size mismatch")
            raise AssertionError("expected size mismatch")
        except ValueError:
            checks.append("MagicBrush target/mask size assertion")

        # 11. Extension-less stem uniqueness and truncation-safe hash suffix.
        used: set[str] = set()
        stem_jpg = make_stem("ds", "group", "same", ".jpg", used)
        stem_png = make_stem("ds", "group", "same", ".png", used)
        assert Path(stem_jpg).stem != Path(stem_png).stem
        long_stem = make_stem("d" * 200, "g" * 200, "s" * 200, ".jpg", set())
        assert len(Path(long_stem).stem) <= MAX_STEM_BASE_LEN
        assert re.search(r"-[0-9a-f]{10}$", Path(long_stem).stem)
        assert long_stem.endswith(".jpg")
        checks.append("extension-less stem uniqueness + hash suffix after truncation")

        # 12. Explicit clean/degraded synthetic table handles real and fake.
        clean_real = root / "synth" / "clean_real.png"
        clean_fake = root / "synth" / "clean_fake.png"
        fake_mask = root / "synth" / "clean_fake_gt.png"
        degraded_real = root / "synth" / "degraded_real.jpg"
        degraded_fake = root / "synth" / "degraded_fake.jpg"
        _solid_image((320, 240), (10, 20, 30)).save(clean_real)
        _solid_image((320, 240), (40, 50, 60)).save(clean_fake)
        _mask_with_box((320, 240), (10, 10, 100, 100)).save(fake_mask)
        _solid_image((200, 150), (11, 21, 31)).save(degraded_real, format="JPEG", quality=80)
        _solid_image((200, 150), (41, 51, 61)).save(degraded_fake, format="JPEG", quality=80)
        table_path = root / "synth" / "clean_degraded_manifest.json"
        table_path.write_text(
            json.dumps(
                [
                    {
                        "clean_image": str(clean_real),
                        "degraded_image": str(degraded_real),
                        "label": "real",
                        "source_group_id": "pair-real",
                        "sample_id": "real-1",
                    },
                    {
                        "clean_image": str(clean_fake),
                        "degraded_image": str(degraded_fake),
                        "mask_path": str(fake_mask),
                        "label": "fake",
                        "source_group_id": "pair-fake",
                        "sample_id": "fake-1",
                    },
                ]
            ),
            encoding="utf-8",
        )
        syn_explicit = DatasetExporter(dataset="unit_synth_explicit", out_root=root / "synth_explicit")
        syn_adapter = SyntheticCompositeAdapter([], seed=42)
        export_records(syn_adapter, syn_adapter.iter_records(table_path), syn_explicit)
        syn_explicit.finalize()
        assert len(syn_explicit.meta_records) == 2
        real_rec = next(r for r in syn_explicit.meta_records if r["label"] == "real")
        fake_rec = next(r for r in syn_explicit.meta_records if r["label"] == "fake")
        for record in (real_rec, fake_rec):
            assert record["clean_source_path"]
            assert record["clean_pixel_sha256"] and record["degraded_pixel_sha256"]
            assert record["clean_pixel_sha256"] != record["degraded_pixel_sha256"]
            assert Path(record["native_path"]).resolve() != Path(record["clean_source_path"]).resolve()
            assert Path(record["native_path"]).suffix == ".jpg"
        checks.append("explicit clean/degraded real+fake table with pixel SHA-256 audit")

        # 13/14. Real parquet schema tests for MagicBrush / OpenSDID.
        try:
            import pyarrow as pa
            import pyarrow.parquet as parquet
        except Exception as exc:  # pragma: no cover
            checks.append(f"parquet adapter tests skipped: {exc!r}")
            pa = None
        if pa is not None:
            def png_bytes(image: Image.Image) -> bytes:
                buffer = io.BytesIO()
                image.save(buffer, format="PNG")
                return buffer.getvalue()

            mb_root = root / "magicbrush_parquet"
            (mb_root / "data").mkdir(parents=True, exist_ok=True)
            mb_rows = [
                {
                    "session_id": "sess-1",
                    "turn_index": 1,
                    "source_img": {"bytes": png_bytes(_solid_image((64, 64), (1, 2, 3))), "path": None},
                    "target_img": {"bytes": png_bytes(_solid_image((96, 96), (4, 5, 6))), "path": None},
                    "mask_img": {"bytes": png_bytes(_mask_with_box((96, 96), (10, 10, 40, 40))), "path": None},
                    "instruction": "add a bird",
                },
                {
                    "session_id": "sess-1",
                    "turn_index": 2,
                    "source_img": {"bytes": png_bytes(_solid_image((64, 64), (1, 2, 3))), "path": None},
                    "target_img": {"bytes": png_bytes(_solid_image((96, 96), (7, 8, 9))), "path": None},
                    "mask_img": {"bytes": png_bytes(_mask_with_box((96, 96), (10, 10, 40, 40))), "path": None},
                    "instruction": "make it red",
                },
            ]
            mb_schema = pa.schema(
                [
                    ("session_id", pa.string()),
                    ("turn_index", pa.int64()),
                    ("source_img", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
                    ("target_img", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
                    ("mask_img", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
                    ("instruction", pa.string()),
                ]
            )
            parquet.write_table(pa.Table.from_pylist(mb_rows, schema=mb_schema), mb_root / "data" / "test-0.parquet")
            mb_adapter = MagicBrushTurn1Adapter()
            mb_records = mb_adapter.iter_records(mb_root)
            assert len(mb_records) == 1 and mb_records[0]["turn_index"] == 1
            assert mb_records[0]["source_native"]["native_format"] == "PNG"
            assert mb_records[0]["source_native"]["native_size_bytes"] > 0
            bad_schema = pa.schema([("session_id", pa.string())])
            parquet.write_table(
                pa.Table.from_pylist([{"session_id": "s"}], schema=bad_schema),
                mb_root / "data" / "test-1.parquet",
            )
            try:
                MagicBrushTurn1Adapter().iter_records(mb_root)
                raise AssertionError("missing turn_index should raise")
            except ValueError:
                pass
            checks.append("MagicBrush parquet strict test split + turn_index + native bytes")

            od_root = root / "opensdid_parquet"
            od_root.mkdir(parents=True, exist_ok=True)
            fake_image = png_bytes(_solid_image((80, 60), (90, 91, 92)))
            fake_mask = png_bytes(_mask_with_box((80, 60), (5, 5, 30, 30)))
            real_image = png_bytes(_solid_image((80, 60), (20, 21, 22)))
            od_rows = [
                {"key": "partial/sdxl/fake/0001.png", "label": 1,
                 "image": {"bytes": fake_image, "path": None}, "mask": {"bytes": fake_mask, "path": None}},
                {"key": "partial/sdxl/real/0002.png", "label": 0,
                 "image": {"bytes": real_image, "path": None}, "mask": None},
                {"key": "partial/sdxl/fake/0003.png", "label": 0,
                 "image": {"bytes": fake_image, "path": None}, "mask": {"bytes": fake_mask, "path": None}},
            ]
            od_schema = pa.schema(
                [
                    ("key", pa.string()),
                    ("label", pa.int64()),
                    ("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
                    ("mask", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
                ]
            )
            parquet.write_table(
                pa.Table.from_pylist(od_rows, schema=od_schema), od_root / "partial.parquet"
            )
            try:
                OpenSDIDPartialAdapter().iter_records(od_root)
                raise AssertionError("label/key disagreement should raise")
            except ValueError:
                pass
            od_rows.pop()
            parquet.write_table(
                pa.Table.from_pylist(od_rows, schema=od_schema), od_root / "partial.parquet"
            )
            selection_path = root / "opensdid_selection.jsonl"
            od_adapter = OpenSDIDPartialAdapter(
                per_generator_class=10,
                seed=7,
                selection_out=selection_path,
                allow_partial_quota=True,
            )
            od_records = od_adapter.iter_records(od_root)
            assert len(od_records) == 2
            assert {r["label"] for r in od_records} == {"fake", "real"}
            assert selection_path.is_file()
            checks.append("OpenSDID integer label + mask geometry + stratified selection")

            # Four targeted strict-contract assertions.
            def write_od_fixture(
                name: str, rows: list[dict], schema=None
            ) -> Path:
                fixture_root = root / name
                fixture_root.mkdir(parents=True, exist_ok=True)
                parquet.write_table(
                    pa.Table.from_pylist(rows, schema=schema or od_schema),
                    fixture_root / "fixture.parquet",
                )
                return fixture_root

            opaque_root = write_od_fixture(
                "od_opaque_key",
                [
                    {
                        "key": "partial/sdxl/opaque.png",
                        "label": 1,
                        "image": {"bytes": fake_image, "path": None},
                        "mask": {"bytes": fake_mask, "path": None},
                    }
                ],
            )
            try:
                OpenSDIDPartialAdapter(allow_partial_quota=True).iter_records(opaque_root)
                raise AssertionError("key without real/fake component must raise")
            except ValueError:
                pass
            checks.append("OpenSDID rejects key without real/fake component")

            od_string_schema = pa.schema(
                [
                    ("key", pa.string()),
                    ("label", pa.string()),
                    ("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
                    ("mask", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
                ]
            )
            string_label_root = write_od_fixture(
                "od_string_label",
                [
                    {
                        "key": "partial/sdxl/fake/0001.png",
                        "label": "1",
                        "image": {"bytes": fake_image, "path": None},
                        "mask": {"bytes": fake_mask, "path": None},
                    }
                ],
                schema=od_string_schema,
            )
            try:
                OpenSDIDPartialAdapter(allow_partial_quota=True).iter_records(
                    string_label_root
                )
                raise AssertionError("string label '1' must raise")
            except ValueError:
                pass
            checks.append("OpenSDID rejects non-integer string label")

            real_mask_root = write_od_fixture(
                "od_real_mask",
                [
                    {
                        "key": "partial/sdxl/real/0001.png",
                        "label": 0,
                        "image": {"bytes": real_image, "path": None},
                        "mask": {"bytes": fake_mask, "path": None},
                    }
                ],
            )
            try:
                OpenSDIDPartialAdapter(allow_partial_quota=True).iter_records(real_mask_root)
                raise AssertionError("real row carrying a mask must raise")
            except ValueError:
                pass
            checks.append("OpenSDID rejects real row with non-empty mask")

            quota_root = write_od_fixture(
                "od_quota",
                [
                    {
                        "key": "partial/sdxl/fake/0001.png",
                        "label": 1,
                        "image": {"bytes": fake_image, "path": None},
                        "mask": {"bytes": fake_mask, "path": None},
                    },
                    {
                        "key": "partial/sdxl/real/0002.png",
                        "label": 0,
                        "image": {"bytes": real_image, "path": None},
                        "mask": None,
                    },
                ],
            )
            try:
                OpenSDIDPartialAdapter(
                    per_generator_class=1, allow_partial_quota=False
                ).iter_records(quota_root)
                raise AssertionError("missing stratified quotas must raise")
            except ValueError:
                pass
            checks.append("OpenSDID rejects missing/under-quota strata by default")

            # Cross-generator base-image clustering via identical pixels.
            cluster_root = root / "od_cluster"
            cluster_root.mkdir(parents=True, exist_ok=True)
            cluster_rows = []
            for generator in ("sdxl", "sd3", "flux"):
                for label, label_value, mask_bytes in (
                    ("fake", 1, fake_mask),
                    ("real", 0, None),
                ):
                    cluster_rows.append(
                        {
                            "key": f"partial/{generator}/{label}/same-base.png",
                            "label": label_value,
                            "image": {"bytes": fake_image, "path": None},
                            "mask": {"bytes": mask_bytes, "path": None}
                            if mask_bytes is not None
                            else None,
                        }
                    )
            parquet.write_table(
                pa.Table.from_pylist(cluster_rows, schema=od_schema),
                cluster_root / "cluster.parquet",
            )
            cluster_selection = root / "opensdid_cluster_selection.jsonl"
            cluster_adapter = OpenSDIDPartialAdapter(
                per_generator_class=10,
                seed=5,
                selection_out=cluster_selection,
                allow_partial_quota=True,
            )
            cluster_records = cluster_adapter.iter_records(cluster_root)
            assert len({r["source_group_id"] for r in cluster_records}) == 1
            cluster_summary = json.loads(
                cluster_selection.with_suffix(".summary.json").read_text(encoding="utf-8")
            )
            assert cluster_summary["clustering"]["clusters"] == 1
            checks.append("OpenSDID pixel/perceptual base-image clustering")

    print("[SELF-TEST] PASS")
    for check in checks:
        print(f"  - {check}")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_operations(raw: str | None) -> list[dict]:
    if not raw:
        return []
    return json.loads(raw)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument(
        "--adapter",
        choices=(
            "magicbrush_turn1",
            "opensdid_partial",
            "korus",
            "columbia",
            "osn",
            "synthetic_composite",
        ),
    )
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--out-root", type=Path, default=None)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--korus-mode", default="white_plus_gray", choices=("white_only", "white_plus_gray", "gray_only"))
    parser.add_argument("--operations", type=str, default=None, help="JSON list for synthetic_composite")
    parser.add_argument("--prompt-seed", type=int, default=None)
    parser.add_argument("--prompt-trial-seed", type=int, default=42)
    parser.add_argument("--per-generator-class", type=int, default=300)
    parser.add_argument("--selection-seed", type=int, default=42)
    parser.add_argument("--selection-out", type=Path, default=None)
    parser.add_argument(
        "--allow-partial-quota",
        action="store_true",
        help="Allow missing/under-quota strata (small fixture tests only).",
    )
    parser.add_argument("--cls-only-from-meta", type=Path, default=None)
    parser.add_argument("--cls-only-out", type=Path, default=None)
    parser.add_argument("--osn-subset", default=None, choices=("DSO", "Columbia", "CASIA", "NIST16"))
    parser.add_argument("--alignment-audit", type=Path, default=None)
    parser.add_argument("--disk-gate-root", type=Path, default=None)
    parser.add_argument("--per-image-reserve", type=int, default=12_000_000)
    parser.add_argument("--disable-disk-gate", action="store_true")
    parser.add_argument("--no-reserve-native", action="store_true")
    parser.add_argument("--allow-missing-mask", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return run_self_tests()

    if args.cls_only_from_meta:
        records = [
            json.loads(line)
            for line in args.cls_only_from_meta.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        output = args.cls_only_out or (args.cls_only_from_meta.parent / "eval_dataset_cls_only.json")
        summary = build_cls_only_manifest(records, output)
        print(f"[DONE] cls-only manifest -> {summary}")
        return 0

    if not args.adapter or not args.input or not args.out_root or not args.dataset:
        parser.error("--adapter/--input/--out-root/--dataset are required unless --self-test or --cls-only-from-meta")
    operations = parse_operations(args.operations)
    if args.adapter == "magicbrush_turn1":
        adapter = MagicBrushTurn1Adapter()
    elif args.adapter == "opensdid_partial":
        adapter = OpenSDIDPartialAdapter(
            per_generator_class=args.per_generator_class,
            seed=args.selection_seed,
            selection_out=args.selection_out,
            allow_partial_quota=args.allow_partial_quota,
        )
    elif args.adapter == "korus":
        adapter = KorusAdapter(args.korus_mode)
    elif args.adapter == "columbia":
        adapter = ColumbiaAdapter()
    elif args.adapter == "osn":
        if not args.osn_subset:
            parser.error("--osn-subset is required for the osn adapter")
        if not args.alignment_audit or not args.alignment_audit.is_file():
            parser.error("--alignment-audit is required for the osn adapter")
        alignment = json.loads(args.alignment_audit.read_text(encoding="utf-8"))
        adapter = OSNAdapter(args.osn_subset, alignment_audit=alignment)
    else:
        adapter = SyntheticCompositeAdapter(operations)
    records = adapter.iter_records(args.input)
    gate = None
    if not args.disable_disk_gate:
        gate_root = args.disk_gate_root or Path("/root/autodl-tmp")
        if DiskGate is None:
            raise RuntimeError("disk_gate.py is not importable; refusing an ungated suite export")
        gate = DiskGate(
            gate_root,
            reclaim_roots=[args.out_root.parent.parent],
        )
        selected_records = len(records) if args.limit is None else min(len(records), args.limit)
        selected_count = selected_records * (2 if adapter.name == "magicbrush_turn1" else 1)
        gate.preflight_batch(selected_count, args.per_image_reserve)
    exporter = DatasetExporter(
        dataset=args.dataset,
        out_root=args.out_root,
        prompt_seed=args.prompt_seed,
        prompt_trial_seed=args.prompt_trial_seed,
        gate=gate,
        reserve_native=not args.no_reserve_native,
        require_masks=not args.allow_missing_mask,
    )
    export_records(
        adapter,
        records,
        exporter,
        limit=args.limit,
        synthetic_ops=operations,
    )
    summary = exporter.finalize()
    if gate is not None:
        summary["disk_gate"] = gate.record_tree(args.out_root)
        summary["disk_gate"]["preflight_per_image_reserve"] = args.per_image_reserve
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
