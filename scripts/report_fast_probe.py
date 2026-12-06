#!/usr/bin/env python3
"""Join Stage 1 predictions to the frozen manifests and render the report."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "datasets/fast_probe"
RESULTS = REPO / "results/fast_probe"
SUITES = {
    "columbia": "Columbia", "korus": "Korus", "magicbrush_turn1": "MagicBrush T1",
    "opensdid_partial": "OpenSDID Partial", "autosplice_q75": "AutoSplice Q75", "osn_dso": "OSN-DSO",
}
BUCKETS = {"B1": "执行或解析异常", "B2": "漏检", "B3": "误报", "B5": "缺有效框",
           "B6": "低框 IoU", "B7": "中等框 IoU", "B8": "框对、掩码偏"}


def load_rows(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    mapping = {row["stem"]: row for row in rows}
    assert len(mapping) == len(rows), path
    return mapping


def join(suite):
    out = RESULTS / suite
    assert (out / "forgeryvcr.done").is_file(), suite
    fv_dir = out / "forgeryvcr/extended_eval"
    report = json.loads((fv_dir / "diag_report.json").read_text())
    assert not report["execution_fault_blocking"]["blocked_on_execution_faults"], suite
    meta = load_rows(DATA / suite / "meta_manifest.jsonl")
    fvcr = load_rows(fv_dir / "per_sample_eval.jsonl")
    tru = load_rows(out / "trufor/per_sample.jsonl")
    assert meta.keys() == fvcr.keys() == tru.keys(), suite
    for stem, image in meta.items():
        a, b = fvcr[stem], tru[stem]
        assert image["is_tampered"] == a["gt_is_tampered"] == (b["label"] == "fake")
        assert Path(image["image"]) == Path(a["image"])
        assert image["native_size"] == b["input_size"]
        yield image, a["extended"], a["tool_audit"], b


def metrics(rows):
    positives = [row for row in rows if row[0]["is_tampered"]]
    negatives = [row for row in rows if not row[0]["is_tampered"]]
    loc = [row for row in positives if row[0]["gt_mask_path"]]
    fvcr = {
        "recall": mean(a["valid_response"] and a["pred_is_fake"] is True for _, a, _, _ in positives),
        "pixf1": mean(a["pixel_f1"] or 0 for _, a, _, _ in loc),
        "boxiou": mean((a["diag_bbox_iou"] if a["diag_scored"] else a["bbox_iou"]) or 0
                       for _, a, _, _ in loc),
    }
    tru = {
        "recall": mean(b["pred_is_fake"] for _, _, _, b in positives),
        "pixf1": mean(b["pixel_f1"] for _, _, _, b in loc),
        "pixf1_ungated": mean(b["pixel_f1_ungated"] for _, _, _, b in loc),
    }
    if negatives:
        fvcr["fpr"] = mean(a["valid_response"] and a["pred_is_fake"] is True for _, a, _, _ in negatives)
        specificity = mean(a["valid_response"] and a["pred_is_fake"] is False for _, a, _, _ in negatives)
        fvcr["balacc"] = (fvcr["recall"] + specificity) / 2
        tru["fpr"] = mean(b["pred_is_fake"] for _, _, _, b in negatives)
        tru["balacc"] = (tru["recall"] + 1 - tru["fpr"]) / 2
    tools = Counter()
    for _, _, audit, _ in rows:
        tools.update(audit["tool_counts"])
    buckets = Counter(a["bucket"].split("_")[0] for _, a, _, _ in rows)
    return {
        "real": len(negatives), "fake": len(positives), "localization_n": len(loc),
        "base_groups": len({m["source_group_id"] for m, _, _, _ in rows}),
        "fvcr": fvcr, "trufor": tru, "tools": {k: tools[k] for k in ("ELA", "NPP", "FFT", "zoom_in")},
        "multi_tool_rate": mean(audit["multi_tool_cooperation"] for _, _, audit, _ in rows),
        "single_tool_rate": mean(audit["distinct_forensic_tools"] == 1 for _, _, audit, _ in rows),
        "buckets": dict(buckets),
    }


def score(value):
    return "—" if value is None else f"{100 * value:.1f}"


def signed(value):
    return f"{100 * value:+.1f}"


def cells(values, *names):
    return " / ".join(score(values.get(name)) for name in names)


def tool_cells(row):
    return " / ".join([*(str(v) for v in row["tools"].values()), f"{score(row['multi_tool_rate'])}%"])


def failures(row):
    counts = Counter({k: v for k, v in row["buckets"].items() if k in BUCKETS})
    return "、".join(f"{k} {BUCKETS[k]} {n}" for k, n in counts.most_common(2)) or "—"


def draw_cases(joined, output):
    preferred = {"columbia": "B6", "korus": "B2", "magicbrush_turn1": "B8",
                 "opensdid_partial": "B2", "autosplice_q75": "B2", "osn_dso": "B8"}
    cases = []
    for key, rows in joined.items():
        eligible = [r for r in rows if r[0]["gt_mask_path"] and r[1]["bucket"].split("_")[0] in BUCKETS]
        if eligible:
            case = max(eligible, key=lambda r: (r[1]["bucket"].startswith(preferred[key]),
                       r[3]["pixel_f1"] - (r[1]["pixel_f1"] or 0)))
            cases.append((key, case))
    if not cases:
        return
    titles = ("Input and Agent boxes", "Ground truth", "SAM2", "TruFor end-to-end", "NPP")
    w, h, margin, label_h = 180, 152, 10, 29
    canvas = Image.new("RGB", (len(titles) * (w + margin) + margin, (h + label_h) * len(cases) + 40), "white")
    font = ImageFont.truetype("DejaVuSans.ttf", 13)
    draw = ImageDraw.Draw(canvas)
    for j, title in enumerate(titles):
        draw.text((margin + j * (w + margin), 8), title, font=font, fill="#202830")
    for i, (suite, (meta, agent, _, tru)) in enumerate(cases):
        y = 32 + i * (h + label_h)
        with Image.open(meta["image"]) as img:
            orig = img.convert("RGB")
        for box in agent["pred_bboxes"]:
            ImageDraw.Draw(orig).rectangle(box, outline="#ffad22", width=7)
        npp = DATA / suite / "832x/tool_maps" / Path(meta["exported_path"]).parent / "NPP" / f"{meta['stem']}_NPP.png"
        paths = [meta["gt_mask_path"], agent["pred_mask_path"],
                 tru["pred_mask_path"] if tru["pred_is_fake"] else None, npp]
        panels = [orig]
        for path in paths:
            if path:
                with Image.open(path) as img:
                    panels.append(img.convert("RGB"))
            else:
                panels.append(Image.new("RGB", (832, 832)))
        for j, panel in enumerate(panels):
            thumb = ImageOps.contain(panel, (w, h), Image.Resampling.LANCZOS)
            canvas.paste(thumb, (margin + j * (w + margin) + (w - thumb.width) // 2, y))
        detail = meta.get("generator") or meta.get("edit_category") or meta.get("osn_platform") or ""
        draw.text((margin, y + h + 3), f"{SUITES[suite]} {detail}  |  {meta['sample_id']}  |  {agent['bucket'].split('_')[0]}",
                  font=font, fill="#202830")
    canvas.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    selected = [
        s for s in SUITES if not args.partial or
        ((RESULTS / s / "trufor/per_sample.jsonl").is_file() and (RESULTS / s / "forgeryvcr.done").is_file())
    ]
    joined = {s: list(join(s)) for s in selected}
    assert joined
    totals = {s: metrics(rows) for s, rows in joined.items()}
    parts = {}
    for s, field in (("opensdid_partial", "generator"), ("osn_dso", "osn_platform"),
                     ("magicbrush_turn1", "edit_category")):
        if s in joined:
            parts[s] = {group: metrics([r for r in joined[s] if r[0][field] == group])
                        for group in sorted({r[0][field] for r in joined[s]})}
    count = sum(len(rows) for rows in joined.values())
    if not args.partial:
        assert count == 1400 and [len(joined[s]) for s in SUITES] == [200, 200, 200, 300, 200, 300]
    suffix = "_partial" if args.partial else ""
    lines = [
        "# ForgeryVCR 跨数据集快速摸底",
        "",
        f"固定种子 2026，双模型同一批 **{count:,} 张**。分类及定位分数以 0–100 表示，差值为百分点。",
        "",
        "| 数据集 | 真/假 | ForgeryVCR BalACC / Recall / FPR / PixF1 / BoxIoU | TruFor BalACC / Recall / PixF1 | Δ BalACC / PixF1 | ELA / NPP / FFT / Zoom / 双探针 | 主要失分桶 |",
        "| --- | ---: | --- | --- | --- | --- | --- |",
    ]
    for suite, r in totals.items():
        f, t = r["fvcr"], r["trufor"]
        delta_acc = signed(f["balacc"] - t["balacc"]) if r["real"] else "—"
        lines.append(
            f"| {SUITES[suite]} | {r['real']}/{r['fake']} | {cells(f, 'balacc', 'recall', 'fpr', 'pixf1', 'boxiou')} | "
            f"{cells(t, 'balacc', 'recall', 'pixf1')} | {delta_acc} / {signed(f['pixf1'] - t['pixf1'])} | "
            f"{tool_cells(r)} | {failures(r)} |"
        )
    if "osn_dso" in parts:
        groups = parts["osn_dso"]
        ids = {p: {r[0]["source_group_id"] for r in joined["osn_dso"] if r[0]["osn_platform"] == p}
               for p in groups}
        assert ids["Clean"] == ids["Wechat"] == ids["Weibo"] and len(ids["Clean"]) == 100
        lines += ["", "| OSN-DSO | 假图/定位 | FVCR Recall / PixF1 / BoxIoU | TruFor Recall / PixF1 | ΔClean Recall / PixF1（FVCR，TruFor） | ELA / NPP / FFT / Zoom / 双探针 |",
                  "| --- | ---: | --- | --- | --- | --- |"]
        clean = groups["Clean"]
        for platform in ("Clean", "Wechat", "Weibo"):
            r = groups[platform]
            f, t = r["fvcr"], r["trufor"]
            changes = "；".join(" / ".join(signed(r[model][key] - clean[model][key]) for key in ("recall", "pixf1"))
                                for model in ("fvcr", "trufor")) if platform != "Clean" else "—"
            assert r["fake"] == r["localization_n"] == clean["fake"]
            lines.append(f"| {platform} | {r['fake']}/{r['localization_n']} | "
                         f"{cells(f, 'recall', 'pixf1', 'boxiou')} | "
                         f"{cells(t, 'recall', 'pixf1')} | {changes} | {tool_cells(r)} |")
    for suite in ("opensdid_partial", "magicbrush_turn1"):
        if suite not in parts:
            continue
        lines += ["", f"| {SUITES[suite]} 分组 | 真/假 | FVCR Recall / PixF1 | TruFor Recall / PixF1 | 主要失分桶 |",
                  "| --- | ---: | --- | --- | --- |"]
        for part, r in parts[suite].items():
            lines.append(f"| {part} | {r['real']}/{r['fake']} | {cells(r['fvcr'], 'recall', 'pixf1')} | "
                         f"{cells(r['trufor'], 'recall', 'pixf1')} | {failures(r)} |")
    lines += [
        "",
        "PixF1 在有 GT 的假图上逐图平均，分类漏检或无法解析计零。TruFor 按源图尺寸推理，图级和像素阈值均为 0.5。仅套用像素阈值的结果记为 pixf1_ungated。BoxIoU 使用无面积过滤的诊断框。工具列为执行次数，双探针为每图调用至少两种取证工具的比例。",
        "",
        "Columbia 真图以不同发布裁片计数，部分裁片共享相机和拍摄帧。OSN 三版共享 100 个底图，平台差值以同底图的 Clean 为参照。[Columbia 数据说明](https://www.ee.columbia.edu/ln/dvmm/downloads/authsplcuncmp/)",
        "",
        "MagicBrush 掩码以原始 RGBA 的透明区域为编辑区，类别按指令文本分组。100 张假图原始尺寸均为 1024×1024，98 张真图为 500×500，尺寸及其重采样痕迹可能影响分类。TruFor 在该域作参考。[MagicBrush 数据说明](https://huggingface.co/datasets/osunlp/MagicBrush)",
        "",
        "OpenSDID 每个生成器从一个含 Partial 真假图的固定分片内抽样。Korus 按四种相机各抽 25 对，使用 1920×1080 TIFF，掩码合并灰白区域。[OpenSDID 数据说明](https://huggingface.co/datasets/nebula/OpenSDI_test) · [Korus 数据说明](https://www.pkorus.pl/downloads/dataset-realistic-tampering)",
        "",
        f"[典型错例拼图](failure_cases{suffix}.png) · [完整指标与分桶](summary_metrics{suffix}.json)",
    ]
    (RESULTS / f"summary_report{suffix}.md").write_text("\n".join(lines) + "\n")
    (RESULTS / f"summary_metrics{suffix}.json").write_text(json.dumps(
        {"samples": count, "suites": totals, "breakdowns": parts}, indent=2) + "\n")
    draw_cases(joined, RESULTS / f"failure_cases{suffix}.png")


if __name__ == "__main__":
    main()
