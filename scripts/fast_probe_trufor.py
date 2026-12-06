#!/usr/bin/env python3
"""Run the frozen TruFor baseline over the exact Stage 1 manifests."""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "datasets/fast_probe"
RESULTS = REPO / "results/fast_probe"


def prf(pred: np.ndarray, gt: np.ndarray) -> dict:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {"Pixel_F1": f1, "Pixel_IoU": iou, "TP": tp, "FP": fp, "FN": fn, "GT_positive": int(gt.sum())}


def load_gt(path: Path, size: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L").resize(size, Image.Resampling.NEAREST)) > 127


def build_model(repo: Path, weight: Path, device: str):
    from types import SimpleNamespace

    previous = Path.cwd()
    os.chdir(repo)
    try:
        sys.path.insert(0, str(repo))
        from lib.config import config, update_config
        from lib.utils import get_model
        import torch

        args = SimpleNamespace(experiment="trufor_ph3", gpu=(int(device.split(":")[1]) if ":" in device else -1,), opts=None)
        update_config(config, args)
        config.defrost()
        config.TEST.MODEL_FILE = str(weight)
        config.freeze()
        checkpoint = torch.load(weight, map_location="cpu", weights_only=False)
        model = get_model(config)
        model.load_state_dict(checkpoint["state_dict"])
        model = model.to(device)
        model.eval()
    finally:
        os.chdir(previous)
    return model, config, torch


def infer_one(model, torch, device: str, path: Path) -> tuple[float, np.ndarray, dict]:
    with Image.open(path) as image:
        rgb = np.array(image.convert("RGB"), dtype=np.float32)
    tensor = torch.tensor(rgb.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0) / 256.0
    tensor = tensor.to(device)
    with torch.no_grad():
        pred, conf, det, _ = model(tensor)
    if det is None:
        raise RuntimeError("TruFor returned det=None; classification score unavailable")
    score = float(torch.sigmoid(det).item())
    logits = torch.squeeze(pred, 0)
    probability = torch.softmax(logits, dim=0)[1].cpu().numpy().astype(np.float32)
    info = {
        "input_size": [int(rgb.shape[1]), int(rgb.shape[0])],
        "map_shape": [int(probability.shape[1]), int(probability.shape[0])],
    }
    return score, probability, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suites", nargs="+")
    args = parser.parse_args()
    model_root = REPO.parent / "third_party_trufor/TruFor_train_test"
    weight = REPO.parent / "trufor_weights/weights/trufor.pth.tar"
    lock = REPO / "results/trufor_weights_lock.json"
    if not lock.is_file():
        lock = REPO / "results/phase1/trufor_weights_lock.json"
    expected = json.loads(lock.read_text())
    with weight.open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == expected["unpacked_weight"]["sha256"]
    model, _, torch = build_model(model_root, weight, "cuda:0")
    for suite in args.suites:
        print(f"TruFor {suite}", flush=True)
        out = RESULTS / suite / "trufor"
        masks = out / "pred_masks"
        masks.mkdir(parents=True, exist_ok=True)
        records = [json.loads(line) for line in (DATA / suite / "meta_manifest.jsonl").read_text().splitlines()]
        result = out / "per_sample.jsonl"
        tmp = result.with_suffix(".tmp")
        with tmp.open("w") as handle:
            for index, record in enumerate(records, 1):
                path = Path(record["native_path"])
                score, probability, info = infer_one(model, torch, "cuda:0", path)
                width, height = record["native_size"]
                assert info["input_size"] == [width, height]
                assert math.isfinite(score) and np.isfinite(probability).all(), path
                pred = np.asarray(
                    Image.fromarray(probability).resize((832, 832), Image.Resampling.BILINEAR)
                ) >= 0.5
                mask_path = masks / f"{record['stem']}.png"
                Image.fromarray(pred.astype(np.uint8) * 255).save(mask_path)
                gt_path = record["gt_mask_path"]
                loc = prf(pred, load_gt(Path(gt_path), (832, 832))) if gt_path else None
                f1 = loc["Pixel_F1"] if loc else None
                handle.write(json.dumps({
                    "stem": record["stem"], "label": record["label"], "score": score,
                    "pred_is_fake": score >= 0.5,
                    "pixel_f1": (f1 if score >= 0.5 else 0.0) if loc else None,
                    "pixel_f1_ungated": f1,
                    "pred_mask_path": str(mask_path), "input_size": info["input_size"],
                }) + "\n")
                if index % 25 == 0 or index == len(records):
                    print(f"{suite}: {index}/{len(records)}", flush=True)
        os.replace(tmp, result)


if __name__ == "__main__":
    main()
