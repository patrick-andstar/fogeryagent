#!/usr/bin/env python3
"""Run paired Stage 2 diagnostics on the frozen Stage 1 samples."""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "datasets/fast_probe"
STAGE1 = REPO / "results/fast_probe"
OUT = REPO / "results/fast_probe_stage2"
SEED = 2026
DECODE_SEED = 42
OPENSDID = "opensdid_partial"
MAGIC = "magicbrush_turn1"
ARMS = {
    "rgb": (),
    "ela": ("ELA",),
    "ela_npp": ("ELA", "NPP"),
    "ela_npp_fft": ("ELA", "NPP", "FFT"),
}


def jsonl(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle]


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def stage1_agent(suite):
    rows = []
    for path in sorted((STAGE1 / suite / "forgeryvcr").glob(f"{suite}_*.json")):
        rows.extend(json.loads(path.read_text()))
    records = {Path(item["images"][0]).stem: item for item in rows}
    assert len(records) == len(rows) and records
    return records


def stage1_eval(suite):
    path = STAGE1 / suite / "forgeryvcr/extended_eval/per_sample_eval.jsonl"
    return {row["stem"]: row["extended"] for row in jsonl(path)}


def map_path(suite, record, tool):
    folder = Path(record["exported_path"]).parent
    return DATA / suite / "832x/tool_maps" / folder / tool / f"{record['stem']}_{tool}.png"


def select_opensdid():
    rng = random.Random(SEED)
    strata = defaultdict(list)
    for row in jsonl(DATA / OPENSDID / "meta_manifest.jsonl"):
        strata[row["generator"], row["label"]].append(row)
    assert len(strata) == 6 and all(len(rows) == 50 for rows in strata.values())
    return [row for key in sorted(strata) for row in
            rng.sample(sorted(strata[key], key=lambda row: row["stem"]), 25)]


def opensdid_inference():
    import torch
    from swift.llm import InferRequest, RequestConfig, VllmEngine
    from swift.plugin import agent_templates

    meta = select_opensdid()
    agent = stage1_agent(OPENSDID)
    manifest = []
    for row in meta:
        stage1 = agent[row["stem"]]
        assert row["image"] == stage1["images"][0] and row["is_tampered"] == stage1["is_tampered"]
        for name in ARMS["ela_npp_fft"]:
            assert map_path(OPENSDID, row, name).is_file(), (row["stem"], name)
        entry = {key: value for key, value in stage1.items() if key != "messages"}
        if row["gt_mask_path"]:
            entry["mask_path"] = row["gt_mask_path"]
        manifest.append(entry)
    root = OUT / OPENSDID
    write_json(root / "manifest.json", manifest)
    write_json(root / "selection.json", {
        "seed": SEED, "decode_seed": DECODE_SEED, "strata_size": 25,
        "samples": [{"stem": row["stem"], "generator": row["generator"], "label": row["label"]} for row in meta],
    })
    pending = {
        arm: tools for arm, tools in ARMS.items()
        if not all((root / arm / f"{dataset}.json").is_file()
                   for dataset in ("opensdid_partial_au", "opensdid_partial_tp"))
    }
    if not pending:
        return
    torch.manual_seed(DECODE_SEED)
    engine = VllmEngine(
        model_id_or_path=str(REPO / "weights/ForgeryVCR/GRPO"),
        tensor_parallel_size=1, max_model_len=8192, gpu_memory_utilization=0.9,
        limit_mm_per_prompt={"image": 5}, seed=DECODE_SEED,
    )
    if hasattr(engine.default_template, "agent_template"):
        engine.default_template.agent_template = agent_templates["hermes"]()
    config = RequestConfig(max_tokens=3072, temperature=1.0, stop=[], seed=DECODE_SEED)
    for arm, tools in pending.items():
        records = defaultdict(list)
        for start in range(0, len(meta), 32):
            requests = []
            batch = zip(meta[start:start + 32], manifest[start:start + 32])
            for row, entry in batch:
                prompt = agent[row["stem"]]["messages"][0]["content"]
                maps = "".join(f"\n{tool}: <image>" for tool in tools)
                map_section = f"\n\nForensic maps of this image:{maps}" if tools else ""
                content = (
                    f"<image>{prompt}{map_section}\n"
                    "Use the supplied evidence and return a final answer inside <answer>...</answer>. "
                    "If fake, format each bounding box as <|box_start|>(x1,y1),(x2,y2)<|box_end|> "
                    "using coordinates normalized to 0–1000."
                )
                images = [entry["images"][0], *(str(map_path(OPENSDID, row, tool)) for tool in tools)]
                requests.append(InferRequest(messages=[{"role": "user", "content": content}], images=images))
            responses = engine.infer(requests, config)
            assert len(responses) == len(requests)
            for entry, request, response in zip(manifest[start:start + 32], requests, responses):
                answer = response.choices[0].message.content or ""
                records[entry["dataset"]].append({
                    **entry, "messages": [*request.messages, {"role": "assistant", "content": answer}],
                    "input_forensic_maps": request.images[1:],
                })
            print(arm, min(start + 32, len(meta)), "/", len(meta), flush=True)
        assert sum(map(len, records.values())) == 150
        for dataset, items in records.items():
            write_json(root / arm / f"{dataset}.json", items)


def load_mask(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L")) > 127


def box_heatmap(ela, npp, box):
    import cv2

    x1, y1, x2, y2 = box
    ela = ela[y1:y2, x1:x2]
    npp = npp[y1:y2, x1:x2]
    npp = np.abs(npp - cv2.GaussianBlur(npp, (0, 0), 5))
    maps = []
    for raw in (ela, npp):
        smooth = cv2.GaussianBlur(raw, (0, 0), 3)
        low, high = np.percentile(smooth, (5, 95))
        maps.append(np.clip((smooth - low) / max(high - low, 1e-6), 0, 1))
    return np.mean(maps, axis=0)


def heatmap_points(heatmap, box, grid):
    x1, y1, x2, y2 = box
    if min(x2 - x1, y2 - y1) < 8 or not np.ptp(heatmap):
        return grid
    edges_x = np.linspace(0, x2 - x1, 3, dtype=int)
    edges_y = np.linspace(0, y2 - y1, 3, dtype=int)
    points = []
    for col in range(2):
        for row in range(2):
            left, right = edges_x[col:col + 2]
            top, bottom = edges_y[row:row + 2]
            inset_x = (right - left) // 6
            inset_y = (bottom - top) // 6
            left, right = left + inset_x, right - inset_x
            top, bottom = top + inset_y, bottom - inset_y
            tile = heatmap[top:bottom, left:right]
            yp, xp = np.unravel_index(tile.argmax(), tile.shape)
            points.append([x1 + left + xp + 0.5, y1 + top + yp + 0.5])
    return np.asarray(points)


def safe_boxes(raw, width, height):
    boxes = []
    for x1, y1, x2, y2 in raw:
        box = [max(0, x1), max(0, y1), min(width, x2), min(height, y2)]
        if box[2] > box[0] and box[3] > box[1]:
            boxes.append(box)
    return boxes


def sam2_ablation():
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    sys.path.insert(0, str(REPO / "eval"))
    from inference import cfg, get_grid_points, parse_bbox_from_answer
    from fast_probe_trufor import prf

    metadata = {r["stem"]: r for r in jsonl(DATA / MAGIC / "meta_manifest.jsonl")}
    agent = stage1_agent(MAGIC)
    selected = [r for r in stage1_eval(MAGIC).values()
                if r["gt_is_tampered"] and r["valid_response"] and r["pred_is_fake"] and r["pred_bboxes"]]
    assert len(selected) == 93 and set(metadata) == set(agent)
    predictor = SAM2ImagePredictor(build_sam2(cfg.SAM2_CONFIG_NAME, cfg.SAM2_CHECKPOINT, device="cuda:0"))
    results = []
    out = OUT / MAGIC
    modes = ("grid", "box_only", "heatmap", "gt_box_grid")
    for idx, entry in enumerate(selected, 1):
        stem = entry["stem"]
        row = metadata[stem]
        assert row["mask_encoding"] == "transparent_rgba_edit_region"
        target = load_mask(row["gt_mask_path"])
        with Image.open(row["image"]) as image:
            inp = image.convert("RGB")
        w, h = inp.size
        answer = next(msg["content"] for msg in reversed(agent[stem]["messages"]) if msg["role"] == "assistant")
        boxes = safe_boxes(parse_bbox_from_answer(answer), w, h)
        assert boxes and target.shape == (h, w)
        yy, xx = np.nonzero(target)
        gt_box = [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1]
        evidence = []
        for name in ("ELA", "NPP"):
            with Image.open(map_path(MAGIC, row, name)) as image:
                gray = image.convert("L").resize((w, h), Image.Resampling.BILINEAR)
                evidence.append(np.asarray(gray, dtype=np.float32))
        predicted = {mode: np.zeros((h, w), dtype=bool) for mode in modes}
        chosen = []
        with torch.inference_mode():
            predictor.set_image(inp)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for box in boxes:
                    grid, labels = get_grid_points(box, grid_size=2)
                    guided = heatmap_points(box_heatmap(*evidence, box), box, grid)
                    chosen.append(guided.tolist())
                    for mode, points in (("grid", grid), ("box_only", None), ("heatmap", guided)):
                        masks, _, _ = predictor.predict(
                            point_coords=points, point_labels=labels if points is not None else None,
                            box=np.asarray(box), multimask_output=False,
                        )
                        predicted[mode] |= masks[0].astype(bool)
                points, labels = get_grid_points(gt_box, grid_size=2)
                masks, _, _ = predictor.predict(point_coords=points, point_labels=labels,
                                                box=np.asarray(gt_box), multimask_output=False)
                predicted["gt_box_grid"] = masks[0].astype(bool)
        original = load_mask(entry["pred_mask_path"])
        scores = {mode: prf(mask, target)["Pixel_F1"] for mode, mask in predicted.items()}
        for mode, mask in predicted.items():
            path = out / "pred_masks" / mode / f"{stem}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mask.astype(np.uint8) * 255).save(path)
        results.append({
            "stem": stem, "edit_category": row["edit_category"], "pred_boxes": boxes, "gt_box": gt_box,
            "box_iou": entry["bbox_iou"], "guided_points": chosen, "pixel_f1": scores,
            "original_grid_f1": prf(original, target)["Pixel_F1"],
            "grid_pixel_agreement": float(np.mean(original == predicted["grid"])),
        })
        if idx % 20 == 0 or idx == len(selected):
            print("SAM2", idx, "/", len(selected), flush=True)
    write_json(out / "samples.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("opensdid", "sam2"))
    args = parser.parse_args()
    {"opensdid": opensdid_inference, "sam2": sam2_ablation}[args.step]()
