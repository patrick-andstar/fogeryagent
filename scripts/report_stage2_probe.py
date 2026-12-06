#!/usr/bin/env python3
"""Summarize the paired probe and SAM2 interventions."""
import json
from collections import defaultdict

import numpy as np

from run_stage2_probe import ARMS, MAGIC, OPENSDID, OUT, SEED, jsonl, stage1_eval, write_json

FIXED_LABELS = {"native": "Native Agent", "rgb": "单轮 RGB", "ela": "固定 ELA",
                "ela_npp": "固定 ELA + NPP", "ela_npp_fft": "固定 ELA + NPP + FFT"}
SAM_LABELS = {"grid": "预测框 + 网格点", "box_only": "仅预测框",
              "heatmap": "预测框 + 热力图点", "gt_box_grid": "标注外接框 + 网格点"}


def percent(value):
    return f"{100 * value:.1f}"


def signed(value):
    return f"{round(100 * value, 1) + 0.0:+.1f}"


def paired_delta(new, old, strata):
    difference = np.asarray(new, dtype=float) - np.asarray(old, dtype=float)
    assert len(difference) and sum(map(len, strata)) == len(difference)
    rng = np.random.default_rng(SEED)
    means = sum(difference[rng.choice(group, size=(3000, len(group)))].sum(axis=1)
                for group in strata) / len(difference)
    return {"mean": float(difference.mean()), "ci95": np.quantile(means, [0.025, 0.975]).tolist()}


def format_delta(result):
    return f"{signed(result['mean'])} [{signed(result['ci95'][0])}, {signed(result['ci95'][1])}]"


def summarize_opensdid():
    root = OUT / OPENSDID
    cohort = json.loads((root / "selection.json").read_text())["samples"]
    stems = {row["stem"] for row in cohort}
    assert len(cohort) == len(stems) == 150
    evaluations = {"native": stage1_eval(OPENSDID)}
    for arm in ARMS:
        path = root / arm / "extended_eval"
        diag = json.loads((path / "diag_report.json").read_text())
        assert not diag["execution_fault_blocking"]["blocked_on_execution_faults"], arm
        rows = jsonl(path / "per_sample_eval.jsonl")
        evaluations[arm] = {r["stem"]: r["extended"] for r in rows}
        assert len(rows) == len(evaluations[arm]) and stems == evaluations[arm].keys(), arm
    tables = {"all": {}, "per_generator": defaultdict(dict)}
    outcomes = {}
    for arm, evaluation in evaluations.items():
        groups = defaultdict(list)
        for sample in cohort:
            result = evaluation[sample["stem"]]
            expected = sample["label"] == "fake"
            assert result["gt_is_tampered"] == expected
            groups[sample["generator"], sample["label"]].append(result)
        assert all(len(rows) == 25 for rows in groups.values())
        outcomes[arm] = groups
        for name in ("all", "flux", "sd3", "sdxl"):
            fake = [r for (g, label), rows in groups.items() if label == "fake" and name in ("all", g) for r in rows]
            real = [r for (g, label), rows in groups.items() if label == "real" and name in ("all", g) for r in rows]
            recall = np.mean([r["valid_response"] and r["pred_is_fake"] is True for r in fake])
            specificity = np.mean([r["valid_response"] and r["pred_is_fake"] is False for r in real])
            fpr = np.mean([r["valid_response"] and r["pred_is_fake"] is True for r in real])
            stats = {
                "real": len(real), "fake": len(fake), "balanced_accuracy": (recall + specificity) / 2,
                "recall": recall, "fpr": fpr, "pixel_f1": np.mean([r["pixel_f1"] or 0 for r in fake]),
                "invalid": sum(not r["valid_response"] for r in fake + real),
            }
            if name == "all":
                tables["all"][arm] = stats
            else:
                tables["per_generator"][name][arm] = stats

    deltas = {}
    for base, new in (("native", "ela_npp_fft"), ("rgb", "ela"), ("ela", "ela_npp"), ("ela_npp", "ela_npp_fft")):
        trial = {}
        for metric, labels in (("balanced_accuracy", ("real", "fake")), ("recall", ("fake",)),
                               ("fpr", ("real",)), ("pixel_f1", ("fake",))):
            groups = outcomes[base]
            keys = [key for key in sorted(groups) if key[1] in labels]
            strata = [np.arange(i * 25, (i + 1) * 25) for i in range(len(keys))]
            values = {}
            for arm in (new, base):
                observations = []
                for key in keys:
                    for r in outcomes[arm][key]:
                        if metric == "pixel_f1":
                            score = r["pixel_f1"] or 0
                        else:
                            target = metric != "balanced_accuracy" or key[1] == "fake"
                            score = r["valid_response"] and r["pred_is_fake"] is target
                        observations.append(score)
                values[arm] = observations
            trial[metric] = paired_delta(values[new], values[base], strata)
        deltas[f"{new}_vs_{base}"] = trial
    return {**tables, "paired_deltas": deltas}


def summarize_sam2():
    rows = json.loads((OUT / MAGIC / "samples.json").read_text())
    assert len(rows) == len({r["stem"] for r in rows}) == 93
    agreement = np.asarray([row["grid_pixel_agreement"] for row in rows])
    groups = {
        "全部预测为假的真阳性": rows,
        "框 IoU ≥ 0.5": [r for r in rows if r["box_iou"] >= 0.5],
        "框 IoU < 0.5": [r for r in rows if r["box_iou"] < 0.5],
        "移除与属性": [r for r in rows if r["edit_category"] in ("Remove", "Attribute")],
    }
    summaries = {}
    for name, samples in groups.items():
        scores = {arm: [r["pixel_f1"][arm] for r in samples] for arm in SAM_LABELS}
        deltas = {arm: paired_delta(values, scores["grid"], [np.arange(len(samples))])
                  for arm, values in scores.items() if arm != "grid"}
        summaries[name] = {"n": len(samples), "mean": {arm: np.mean(values) for arm, values in scores.items()},
                           "paired_deltas": deltas}
    return {"groups": summaries, "grid_agreement_mean": agreement.mean(),
            "exact_grid_reproductions": int(np.sum(agreement == 1))}


def main():
    probes = summarize_opensdid()
    sam2 = summarize_sam2()
    write_json(OUT / "summary_metrics.json", {"opensdid": probes, "magicbrush": sam2})
    lines = [
        "# ForgeryVCR Stage 2 定向诊断",
        "",
        "## OpenSDID 固定探针对照",
        "",
        "对 Stage 1 的 150 张图做配对复测。SDXL、SD3、Flux 各 25 真和 25 假，抽样种子 2026。固定探针使用同一条原始用户问题，通过单轮视觉输入提供指定的工具图，解码种子 42。Native Agent 使用对应样本原有的多轮结果。",
        "",
        "| 条件 | 平衡准确率 | 假图召回率 | 误报率 | 像素 F1 | 解析失败 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, result in probes["all"].items():
        values = " | ".join(percent(result[key]) for key in ("balanced_accuracy", "recall", "fpr", "pixel_f1"))
        lines.append(f"| {FIXED_LABELS[arm]} | {values} | {result['invalid']} / 150 |")
    lines += [
        "",
        "| 对照 | Δ 平衡准确率 | Δ 召回率 | Δ 误报率 | Δ 像素 F1 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    titles = {"ela_npp_fft_vs_native": "固定三探针减 Native Agent", "ela_vs_rgb": "增加 ELA",
              "ela_npp_vs_ela": "增加 NPP", "ela_npp_fft_vs_ela_npp": "增加 FFT"}
    for name, result in probes["paired_deltas"].items():
        values = " | ".join(format_delta(result[key]) for key in ("balanced_accuracy", "recall", "fpr", "pixel_f1"))
        lines.append(f"| {titles[name]} | {values} |")
    lines += [
        "",
        "分数为百分比，差值为百分点。方括号为按生成器和类别分层的配对 bootstrap 95% 区间。像素 F1 在全部假图上平均，漏检和解析失败计零。固定探针与原 Agent 的差值同时包含证据输入和交互方式的变化。单轮 RGB 及逐个加入探针的三组比较使用同一答复格式。",
        "",
        "## MagicBrush SAM2 解码",
        "",
        "使用 Stage 1 的 93 个有预测框的真阳性，包括框偏移样本。每张图共享 SAM2 图像特征，热力图由 ELA 强度和 NPP 局部残差合成，按预测框四个象限各取一个点。另用编辑掩码的紧外接框估计给定更准框后的表现。",
        "",
        "| 子集 | 张数 | 预测框 + 网格点 | 仅预测框 | 预测框 + 热力图点 | 标注外接框 + 网格点 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, group in sam2["groups"].items():
        values = " | ".join(percent(group["mean"][mode]) for mode in SAM_LABELS)
        lines.append(f"| {name} | {group['n']} | {values} |")
    overall = sam2["groups"]["全部预测为假的真阳性"]["paired_deltas"]
    lines += [
        "",
        f"相对预测框加网格点，去掉点的 F1 差值为 {format_delta(overall['box_only'])}，热力图点为 {format_delta(overall['heatmap'])}，标注外接框为 {format_delta(overall['gt_box_grid'])} 个百分点。方括号为配对 bootstrap 95% 区间。",
        "",
        f"重新生成的网格点掩码与 Stage 1 逐像素一致的有 {sam2['exact_grid_reproductions']} / 93 个，平均像素一致率 {percent(sam2['grid_agreement_mean'])}%。",
        "",
        "[完整指标、分生成器结果和配对区间](summary_metrics.json)",
    ]
    (OUT / "summary_report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
