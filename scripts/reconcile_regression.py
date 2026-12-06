#!/usr/bin/env python3
"""1,720-sample CASIA v1 regression reconciliation.

Runs the untouched official ``eval/evaluate.py`` and the extended evaluator in
``official_compat`` + ``extended`` modes on the existing
``inference_outputs/forgeryvcr_grpo_v023_casia`` trajectory, compares all five
official metrics, lists every per-sample extended-vs-official difference, and
embeds the full baseline 9-bucket / tool-policy / zoom audit plus the clean
(non-CASIA-v2-overlapping) subset metrics produced by
``casia_overlap_audit.py``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_extended_eval as extended_eval  # noqa: E402

METRIC_COLUMNS = ("Class_F1", "ACC", "Pixel_F1", "Pixel_IoU", "BBox_IoU")


def run_command(cmd: list[str], cwd: Path, env: dict, log_path: Path) -> dict:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        process = subprocess.run(
            cmd, cwd=str(cwd), env=env, stdout=handle, stderr=subprocess.STDOUT, text=True
        )
    return {
        "cmd": cmd,
        "returncode": process.returncode,
        "log": str(log_path),
        "log_tail": log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:],
    }


def read_tsv(path: Path) -> dict:
    frame = pd.read_csv(path, sep="\t")
    rows = {}
    for _, row in frame.iterrows():
        rows[str(row["Dataset"])] = {
            column: (None if pd.isna(row[column]) else float(row[column]))
            for column in METRIC_COLUMNS
        }
    return rows


def load_official_evaluate(repo: Path):
    """Import the untouched official ``eval/evaluate.py`` as a module."""
    eval_dir = (repo / "eval").resolve()
    if str(eval_dir) not in sys.path:
        sys.path.insert(0, str(eval_dir))
    spec = importlib.util.spec_from_file_location(
        "official_evaluate_for_reconcile", eval_dir / "evaluate.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load official evaluate.py from {eval_dir}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_official_gt_lookup(official) -> dict[str, str]:
    """Replicate official evaluate.py's GT lookup over cfg.TARGET_DATASETS."""
    cfg = official.cfg
    lookup: dict[str, str] = {}

    def resolve(value):
        if not value or os.path.isabs(value):
            return value
        return os.path.abspath(value)

    for dataset in cfg.TARGET_DATASETS:
        json_file = os.path.join(cfg.BASE_DATA_DIR, dataset, f"{dataset}.json")
        if dataset in cfg.SPECIAL_GT_PATHS:
            json_file = cfg.SPECIAL_GT_PATHS[dataset]
        if not os.path.exists(json_file):
            continue
        try:
            data = json.loads(Path(json_file).read_text(encoding="utf-8"))
        except Exception:
            continue
        json_dir = os.path.dirname(os.path.abspath(json_file))
        for item in data:
            image_value = (
                item.get("forged_path")
                or item.get("image_path")
                or (item.get("images")[0] if item.get("images") else None)
            )
            if not image_value:
                continue
            mask_value = item.get("mask_path") or item.get("mask")
            image_abs = resolve(
                image_value
                if os.path.isabs(str(image_value))
                else os.path.join(json_dir, str(image_value))
            )
            mask_abs = (
                resolve(mask_value)
                if mask_value and os.path.isabs(str(mask_value))
                else (
                    os.path.abspath(os.path.join(json_dir, str(mask_value)))
                    if mask_value
                    else None
                )
            )
            if image_abs:
                lookup[image_abs] = mask_abs
    return lookup


def recompute_official_per_sample(
    repo: Path,
    results_dir: Path,
    mask_dir: Path,
    per_sample_records: list[dict],
) -> dict:
    """Independently recompute every official decision/score.

    Classification and bbox/pixel scores are computed exclusively with the
    official module's own functions, then compared sample-by-sample against the
    extended evaluator's ``per_sample_eval.jsonl`` official block.
    """
    official = load_official_evaluate(repo)
    gt_lookup = build_official_gt_lookup(official)
    samples: list[dict] = []
    for path in sorted(results_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(payload, list):
            samples.extend(item for item in payload if isinstance(item, dict))
    by_image = {}
    for sample in samples:
        images = sample.get("images") or []
        image = images[0] if images else sample.get("image_path")
        if image:
            by_image[os.path.realpath(str(image))] = sample

    classification_checked = 0
    localization_checked = 0
    pixel_checked = 0
    classification_mismatches = []
    bbox_mismatches = []
    pixel_mismatches = []
    missing_sample = []
    for record in per_sample_records:
        image = os.path.realpath(str(record["image"]))
        sample = by_image.get(image)
        official_block = record.get("official") or {}
        if sample is None:
            missing_sample.append(record["stem"])
            continue
        last_msg = next(
            (msg for msg in reversed(sample.get("messages", [])) if msg.get("role") == "assistant"),
            None,
        )
        content = last_msg.get("content", "") if last_msg else ""
        pred_fake, pred_boxes_raw = official.parse_model_response_strict(content)
        pred_boxes = [official.normalize_bbox(box, official.cfg.IMG_SIZE) for box in pred_boxes_raw]
        classification_checked += 1
        if bool(pred_fake) != bool(official_block.get("pred_is_fake")):
            classification_mismatches.append(
                {
                    "stem": record["stem"],
                    "official_recompute": bool(pred_fake),
                    "extended_official_block": official_block.get("pred_is_fake"),
                }
            )
        if record.get("gt_is_tampered"):
            sample_gt_boxes = (sample.get("bbox_objects") or {}).get("bbox", [])
            recomputed_bbox = (
                official.calculate_bbox_miou(sample_gt_boxes, pred_boxes)
                if pred_fake
                else 0.0
            )
            localization_checked += 1
            recorded_bbox = official_block.get("bbox_iou")
            if recorded_bbox is None or abs(float(recomputed_bbox) - float(recorded_bbox)) > 1e-12:
                bbox_mismatches.append(
                    {
                        "stem": record["stem"],
                        "official_recompute": float(recomputed_bbox),
                        "extended_official_block": recorded_bbox,
                    }
                )
            gt_mask_path = gt_lookup.get(str(sample.get("images", [""])[0]))
            dataset_full = record["dataset_full"]
            mask_path = (
                mask_dir
                / dataset_full
                / (Path(str(sample.get("images", [""])[0])).stem + ".png")
            )
            if gt_mask_path and os.path.isfile(gt_mask_path):
                # Missing prediction masks are intentionally passed through:
                # the official function treats them as an all-black prediction.
                recomputed_iou, recomputed_f1 = official.calculate_pixel_metrics(
                    str(mask_path), gt_mask_path, official.cfg.IMG_SIZE
                )
                pixel_checked += 1
                recorded_iou = official_block.get("pixel_iou")
                recorded_f1 = official_block.get("pixel_f1")
                if (
                    recorded_iou is None
                    or recorded_f1 is None
                    or abs(float(recomputed_iou) - float(recorded_iou)) > 1e-12
                    or abs(float(recomputed_f1) - float(recorded_f1)) > 1e-12
                ):
                    pixel_mismatches.append(
                        {
                            "stem": record["stem"],
                            "official_recompute": {
                                "pixel_iou": float(recomputed_iou),
                                "pixel_f1": float(recomputed_f1),
                            },
                            "extended_official_block": {
                                "pixel_iou": recorded_iou,
                                "pixel_f1": recorded_f1,
                            },
                        }
                    )
    return {
        "official_module": str((repo / "eval" / "evaluate.py").resolve()),
        "classification_checked": classification_checked,
        "localization_checked": localization_checked,
        "pixel_checked": pixel_checked,
        "missing_sample_count": len(missing_sample),
        "classification_mismatch_count": len(classification_mismatches),
        "bbox_mismatch_count": len(bbox_mismatches),
        "pixel_mismatch_count": len(pixel_mismatches),
        "mismatches": {
            "classification": classification_mismatches[:20],
            "bbox": bbox_mismatches[:20],
            "pixel": pixel_mismatches[:20],
        },
        "zero_difference": (
            not classification_mismatches
            and not bbox_mismatches
            and not pixel_mismatches
            and not missing_sample
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("/root/autodl-tmp/ForgeryVCR"))
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("/root/autodl-tmp/ForgeryVCR/inference_outputs/forgeryvcr_grpo_v023_casia"),
    )
    parser.add_argument(
        "--mask-dir",
        type=Path,
        default=Path(
            "/root/autodl-tmp/ForgeryVCR/inference_outputs/forgeryvcr_grpo_v023_casia/pred_masks"
        ),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("/root/autodl-tmp/ForgeryVCR/datasets/test/832x/eval_dataset.json"),
    )
    parser.add_argument(
        "--audit-json",
        type=Path,
        default=Path(
            "/root/autodl-tmp/ForgeryVCR/results/phase0/casia_v2_overlap_audit_summary.json"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/root/autodl-tmp/ForgeryVCR/results/phase0/casia1_regression_reconciliation.json"),
    )
    parser.add_argument("--bootstrap-n", type=int, default=1000)
    args = parser.parse_args()

    repo = args.repo.resolve()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    workdir = output.parent / "_regression_eval"
    workdir.mkdir(parents=True, exist_ok=True)
    official_dir = workdir / "official_evaluate"
    official_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["EVAL_DATA_ROOT"] = str((repo / "datasets" / "test" / "832x").resolve())
    env["CONSOLIDATED_DATASET_PATH"] = str(args.manifest.resolve())

    official_cmd = [
        sys.executable,
        str(repo / "eval" / "evaluate.py"),
        "--results_dir",
        str(args.results_dir),
        "--mask_dir",
        str(args.mask_dir),
        "--output_dir",
        str(official_dir),
    ]
    official_run = run_command(official_cmd, repo, env, workdir / "official_evaluate.log")
    official_tsv = official_dir / "eval_metrics.tsv"
    if official_run["returncode"] != 0 or not official_tsv.is_file():
        raise RuntimeError(f"official evaluate.py failed: {official_run}")
    official_rows = read_tsv(official_tsv)

    report = extended_eval.evaluate(
        results_dir=args.results_dir,
        manifest_path=args.manifest,
        mask_dir=args.mask_dir,
        meta_manifest_path=None,
        output_dir=workdir / "extended_eval",
        mode="localization",
        bootstrap_n=args.bootstrap_n,
        bootstrap_seed=42,
        strict_exec_errors=False,
    )
    extended_official_tsv = workdir / "extended_eval" / "eval_metrics_official.tsv"
    extended_official_rows = read_tsv(extended_official_tsv)
    extended_table = {
        row["dataset"]: row for row in report["extended"]["per_dataset"].values()
    }
    total_extended = report["extended"]["total"]

    comparison = {}
    max_diff = 0.0
    for dataset in sorted(set(official_rows) & set(extended_official_rows)):
        comparison[dataset] = {}
        for metric in METRIC_COLUMNS:
            official_value = official_rows[dataset][metric]
            ours = extended_official_rows[dataset][metric]
            if official_value is None and ours is None:
                diff = 0.0
                match = True
            elif official_value is None or ours is None:
                diff = None
                match = False
            else:
                diff = abs(round(official_value, 4) - round(ours, 4))
                max_diff = max(max_diff, diff)
                match = diff < 1e-6
            comparison[dataset][metric] = {
                "official_cli_4dp": official_value,
                "official_compat_4dp": ours,
                "official_compat_full_precision": report["official_compat"]["table"][
                    next(
                        index
                        for index, row in enumerate(report["official_compat"]["table"])
                        if row["Dataset"] == dataset
                    )
                ][metric],
                "abs_diff_after_4dp_rounding": diff,
                "match_lt_1e_6": match,
            }

    audit = None
    if args.audit_json.is_file():
        audit = json.loads(args.audit_json.read_text(encoding="utf-8"))
    trajectory = (audit or {}).get("trajectory_metrics")

    manifest_entries = json.loads(args.manifest.read_text(encoding="utf-8"))
    per_sample_path = workdir / "extended_eval" / "per_sample_eval.jsonl"
    per_sample_records = []
    if per_sample_path.is_file():
        for line in per_sample_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                per_sample_records.append(json.loads(line))
    official_recompute = recompute_official_per_sample(
        repo, args.results_dir, args.mask_dir, per_sample_records
    )
    localization_scores = [
        {
            "stem": record["stem"],
            "dataset": record["dataset_full"],
            "source_group_id": record["source_group_id"],
            "gt_is_tampered": record["gt_is_tampered"],
            "bucket": record["extended"]["bucket"],
            "loc_scored": record["extended"]["loc_scored"],
            "pixel_iou": record["extended"]["pixel_iou"],
            "pixel_f1": record["extended"]["pixel_f1"],
            "bbox_iou": record["extended"]["bbox_iou"],
            "diag_bbox_iou": record["extended"].get("diag_bbox_iou"),
            "pred_is_fake": record["extended"]["pred_is_fake"],
            "valid_response": record["extended"]["valid_response"],
        }
        for record in per_sample_records
    ]
    bucket_sum = report["extended"]["bucket_sum"]
    manifest_count = len(manifest_entries)
    coverage = {
        "manifest_samples": manifest_count,
        "official_compat_samples": report["official_compat"]["total"]["Samples"],
        "matched_results": report["counts"]["matched_results"],
        "missing_results": report["counts"]["missing_results"],
        "per_sample_records": len(per_sample_records),
        "loc_scored_records": sum(1 for record in localization_scores if record["loc_scored"]),
        "per_sample_equals_manifest": len(per_sample_records) == manifest_count,
        "official_compat_equals_manifest": report["official_compat"]["total"]["Samples"]
        == manifest_count,
        "no_missing_results": report["counts"]["missing_results"] == 0,
    }
    bucket_conservation = {
        "bucket_sum": bucket_sum,
        "manifest_samples": manifest_count,
        "matches": bucket_sum == manifest_count,
        "bucket_sum_matches_total": report["extended"]["bucket_sum_matches_total"],
        "buckets": {
            key: value["count"] for key, value in report["extended"]["buckets"].items()
        },
        "classification_outcomes": report["extended"].get("classification_outcomes"),
        "classification_sum": report["extended"].get("classification_sum"),
        "classification_sum_matches_total": report["extended"].get(
            "classification_sum_matches_total"
        ),
    }
    bootstrap = report["extended"]["bootstrap"]
    expected_groups = 800 if manifest_count == 1720 else None
    group_check = {
        "n_groups": bootstrap.get("n_groups"),
        "expected_groups": expected_groups,
        "matches_expected_800": (
            bootstrap.get("n_groups") == expected_groups
            if expected_groups is not None
            else None
        ),
        "estimable": bootstrap.get("estimable"),
        "reason": bootstrap.get("reason"),
        "metrics_with_valid_resamples": {
            name: entity.get("valid_resamples")
            for name, entity in (bootstrap.get("metrics") or {}).items()
            if entity
        },
    }
    checks = {
        "all_five_metrics_match": False,  # filled after max_diff/all_five_metrics_match computed below
        "sample_coverage_complete": all(
            coverage[key]
            for key in (
                "per_sample_equals_manifest",
                "official_compat_equals_manifest",
                "no_missing_results",
            )
        ),
        "bucket_conservation": bucket_conservation["matches"]
        and bucket_conservation["bucket_sum_matches_total"],
        "classification_conservation": bucket_conservation[
            "classification_sum_matches_total"
        ],
        "bootstrap_group_fix": group_check["matches_expected_800"] in (True, None),
        "bootstrap_estimable": group_check["estimable"] in (True, None),
        "localization_scores_present": len(localization_scores) == manifest_count,
        "official_function_per_sample_zero_diff": bool(
            official_recompute["zero_difference"]
        ),
        "official_function_sample_counts": bool(
            official_recompute["classification_checked"] == manifest_count
            and official_recompute["localization_checked"] == 920
            and official_recompute["pixel_checked"] == 920
        ),
    }

    document = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "metadata": {
            "repo": str(repo),
            "results_dir": str(args.results_dir),
            "mask_dir": str(args.mask_dir),
            "manifest": str(args.manifest),
            "official_output_dir": str(official_dir),
            "extended_output_dir": str(workdir / "extended_eval"),
            "audit_json": str(args.audit_json) if audit is not None else None,
            "bootstrap_n": args.bootstrap_n,
        },
        "official_cli_run": official_run,
        "official_cli_table": official_rows,
        "official_compat_table": report["official_compat"]["table"],
        "comparison": comparison,
        "max_abs_diff_after_4dp_rounding": max_diff,
        "all_five_metrics_match": bool(
            max_diff < 1e-6
            and all(
                metric_result["match_lt_1e_6"]
                for dataset_result in comparison.values()
                for metric_result in dataset_result.values()
            )
        ),
        "per_sample_extended_vs_official": report["differences_extended_vs_official"],
        "official_function_recompute": official_recompute,
        "extended_baseline": {
            "total": total_extended,
            "per_dataset": report["extended"]["per_dataset"],
            "buckets": report["extended"]["buckets"],
            "bucket_sum": report["extended"]["bucket_sum"],
            "bucket_sum_matches_total": report["extended"]["bucket_sum_matches_total"],
            "tool_policy": report["extended"]["tool_policy"],
            "fault_counts": report["extended"]["fault_counts"],
            "bootstrap": report["extended"]["bootstrap"],
        },
        "official_compat_diagnostics": {
            "counts": report["counts"],
            "official_missing_gt_skipped": report["counts"]["official_missing_gt_skipped"],
            "official_both_black_iou_1_count": report["counts"]["official_both_black_iou_1_count"],
        },
        "sample_coverage": coverage,
        "localization_scores": localization_scores,
        "bucket_conservation": bucket_conservation,
        "bootstrap_group_check": group_check,
        "checks": checks,
        "clean_subset_metrics": trajectory,
        "reference_values_from_plan": {
            "Class_F1": 0.9161,
            "ACC": 0.9110,
            "Pixel_F1": 0.7378,
            "Pixel_IoU": 0.6775,
            "BBox_IoU": 0.7184,
        },
    }
    checks["all_five_metrics_match"] = bool(document["all_five_metrics_match"])
    checks["per_sample_extended_equals_official"] = (
        report["differences_extended_vs_official"]["count"] == 0
    )
    document["checks"] = checks
    document["all_checks_passed"] = all(bool(value) for value in checks.values())
    output.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[DONE] regression reconciliation -> {output}")
    print(f"       all_five_metrics_match={document['all_five_metrics_match']} max_diff={max_diff}")
    print(f"       extended-vs-official per-sample differences={report['differences_extended_vs_official']['count']}")
    print(
        f"       coverage={coverage['matched_results']}/{manifest_count} "
        f"buckets={bucket_sum}/{manifest_count} "
        f"bootstrap_groups={bootstrap.get('n_groups')} checks={checks}"
    )
    return 0 if document["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
