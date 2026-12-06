#!/usr/bin/env python3
"""64-image end-to-end localisation capacity gate (PNG + fixed prompt + SAM2).

Builds 32 real + 32 fake samples through the real external-dataset adapter
(PNG inputs + GT masks + locked prompts), then runs the full serial pipeline:

    Stage 1 Tools -> Stage 2 fixed-prompt Agent (batch_size=64)
    -> Stage 3 SAM2 -> Stage 4 strict extended evaluator

Every stage boundary is asserted to be ``nvidia-smi``-queryable with
``memory_used <= 10 MiB`` and no compute apps.  The report is written to
``results/phase0/batch64_loc_pipeline_benchmark.json`` with the raw log at
``results/phase0/batch64_loc_pipeline.log``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import adapt_external_datasets as adapt  # noqa: E402
from PIL import Image  # noqa: E402

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
GPU_TOTAL_FALLBACK_MIB = 24564


def load_listing(path: Path) -> list[tuple[Path, Path]]:
    pairs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        forged, mask = [part.strip() for part in line.split(",", 1)]
        pairs.append((path.parent / forged, path.parent / mask))
    return pairs


def choose_spaced(paths: list, count: int) -> list:
    if count >= len(paths):
        return paths[:count]
    step = len(paths) / count
    return [paths[int(index * step)] for index in range(count)]


def build_suite(repo: Path, work_root: Path) -> dict:
    if work_root.exists():
        shutil.rmtree(work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    raw_root = work_root / "raw_png"
    raw_root.mkdir(parents=True, exist_ok=True)
    au_dir = repo / "datasets" / "raw" / "test" / "casia1_au"
    tp_dir = repo / "datasets" / "raw" / "test" / "casia1_tp"
    au_paths = sorted(
        path for path in au_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
    )
    tp_pairs = load_listing(tp_dir / "casia1_tp.txt")
    if len(au_paths) < 32 or len(tp_pairs) < 32:
        raise RuntimeError(
            f"not enough raw CASIA images: au={len(au_paths)} tp={len(tp_pairs)}"
        )
    exporter = adapt.DatasetExporter(
        dataset="batch64loc",
        out_root=work_root,
        prompt_seed=42,
        prompt_trial_seed=42,
    )
    for index, source_path in enumerate(choose_spaced(au_paths, 32)):
        image = Image.open(source_path).convert("RGB").resize(
            (832, 832), resample=Image.Resampling.LANCZOS
        )
        raw_path = raw_root / f"real_{index:02d}.png"
        image.save(raw_path, format="PNG")
        exporter.add_sample(
            image=image,
            label="real",
            sample_id=f"real-{index:02d}",
            source_group_id=f"batch64loc-real-{index:02d}",
            original_path=str(raw_path),
            native_format="PNG",
            native_bytes=raw_path.stat().st_size,
        )
    for index, (forged_path, mask_path) in enumerate(choose_spaced(tp_pairs, 32)):
        image = Image.open(forged_path).convert("RGB").resize(
            (832, 832), resample=Image.Resampling.LANCZOS
        )
        mask = Image.open(mask_path).convert("L").resize(
            (832, 832), resample=Image.Resampling.NEAREST
        )
        raw_path = raw_root / f"fake_{index:02d}.png"
        image.save(raw_path, format="PNG")
        exporter.add_sample(
            image=image,
            label="fake",
            sample_id=f"fake-{index:02d}",
            source_group_id=f"batch64loc-fake-{index:02d}",
            original_path=str(raw_path),
            mask=mask,
            native_format="PNG",
            native_bytes=raw_path.stat().st_size,
        )
    summary = exporter.finalize()
    manifest = json.loads(Path(summary["manifest"]).read_text(encoding="utf-8"))
    png_inputs = all(
        Path(item["images"][0]).suffix.lower() == ".png" for item in manifest
    )
    png_masks = all(
        Path(record["gt_mask_path"]).suffix.lower() == ".png"
        for record in exporter.meta_records
        if record.get("gt_mask_path")
    )
    formats = sorted(
        {record.get("native_format") for record in exporter.meta_records if record.get("native_format")}
    )
    return {
        "summary": summary,
        "samples": len(exporter.meta_records),
        "real": sum(1 for record in exporter.meta_records if record["label"] == "real"),
        "fake": sum(1 for record in exporter.meta_records if record["label"] == "fake"),
        "png_inputs": png_inputs,
        "png_masks": png_masks,
        "native_formats": formats,
    }


def query_gpu_total_mib() -> dict:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if result.returncode == 0:
            values = [line.strip() for line in result.stdout.splitlines() if line.strip()]
            if values:
                return {"total_mib": int(values[0]), "query_ok": True, "errors": []}
        return {
            "total_mib": None,
            "query_ok": False,
            "errors": [f"exit={result.returncode}: {(result.stderr or '').strip()[:300]}"],
        }
    except Exception as exc:
        return {"total_mib": None, "query_ok": False, "errors": [repr(exc)]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("/root/autodl-tmp/ForgeryVCR"))
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("/root/autodl-tmp/ForgeryVCR/results/phase0"),
    )
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()
    repo = args.repo.resolve()
    results_root = args.results_root.resolve()
    results_root.mkdir(parents=True, exist_ok=True)
    work_root = results_root / "faults" / "batch64_loc_suite"
    output_dir = results_root / "faults" / "batch64_loc_output"
    log_path = results_root / "batch64_loc_pipeline.log"
    benchmark_path = results_root / "batch64_loc_pipeline_benchmark.json"

    started = time.time()
    design = build_suite(repo, work_root)
    command = [
        sys.executable,
        str(Path(__file__).resolve().parent / "run_suite_pipeline.py"),
        "--repo",
        str(repo),
        "--suite-root",
        str(work_root / "832x"),
        "--datasets",
        "batch64loc_tp",
        "batch64loc_au",
        "--exp-name",
        "batch64_loc_pipeline",
        "--output-dir",
        str(output_dir),
        "--mode",
        "localization",
        "--use-sam2",
        "--latency-probe",
        "0",
        "--batch-size",
        "64",
        "--bootstrap-n",
        "100",
        "--benchmark-json",
        str(benchmark_path),
        "--eval-strict",
    ]
    env = dict(os.environ)
    env["INFERENCE_USE_SAM2"] = "1"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.run(
            command,
            cwd=str(repo),
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    pipeline_run = {
        "cmd": command,
        "returncode": process.returncode,
        "seconds": time.time() - started,
        "log": str(log_path),
        "log_tail": log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:],
    }
    benchmark = (
        json.loads(benchmark_path.read_text(encoding="utf-8"))
        if benchmark_path.is_file()
        else {}
    )
    total = query_gpu_total_mib()
    total_mib = total.get("total_mib") or GPU_TOTAL_FALLBACK_MIB
    stages = benchmark.get("stages", {})
    gpu_checks = benchmark.get("gpu_checks", {})
    stage_check_keys = {
        "tool_maps": "after_tool_maps",
        "agent": "after_agent",
        "sam2": "after_sam2",
        "extended_eval": "after_extended_eval",
    }
    stage_summary = {}
    for stage_name in ("tool_maps", "agent", "sam2", "extended_eval"):
        stage = stages.get(stage_name, {})
        peak = stage.get("peak_vram_mib")
        stage_summary[stage_name] = {
            "status": stage.get("status"),
            "seconds": stage.get("seconds"),
            "peak_vram_mib": peak,
            "headroom_mib": (total_mib - peak) if isinstance(peak, int) else None,
            "gpu_check": gpu_checks.get(stage_check_keys[stage_name]),
        }
    # Four required stage boundaries, each including the post-Stage-4 real query.
    stage_gpu_checks = {
        stage_name: gpu_checks.get(check_key)
        for stage_name, check_key in stage_check_keys.items()
    }

    def gpu_check_passes(check) -> bool:
        if not isinstance(check, dict):
            return False
        memory = check.get("memory_mib")
        return bool(
            check.get("query_ok") is True
            and isinstance(memory, (int, float))
            and memory <= 10
            and not check.get("apps")
        )

    failed_stage_gpu_checks = [
        stage_name
        for stage_name, check in stage_gpu_checks.items()
        if not gpu_check_passes(check)
    ]
    all_gpu_idle = not failed_stage_gpu_checks
    prompt_info = benchmark.get("metadata", {}).get("prompt_injection", {})
    agent = stages.get("agent", {})
    sam2 = stages.get("sam2", {})
    extended = stages.get("extended_eval", {})
    audit = {
        "design": design,
        "batch_size": 64,
        "strict_mode": True,
        "INFERENCE_USE_SAM2": env["INFERENCE_USE_SAM2"],
        "gpu_total_mib": total_mib,
        "gpu_total_query": total,
        "stage_summary": stage_summary,
        "stage_gpu_checks": stage_gpu_checks,
        "failed_stage_gpu_checks": failed_stage_gpu_checks,
        "all_stage_gpu_idle_le_10mib_zero_apps_query_ok": bool(all_gpu_idle),
        "agent_peak_vram_mib": agent.get("peak_vram_mib"),
        "agent_headroom_mib": (
            total_mib - agent["peak_vram_mib"]
            if isinstance(agent.get("peak_vram_mib"), int)
            else None
        ),
        "sam2_peak_vram_mib": sam2.get("peak_vram_mib"),
        "sam2_headroom_mib": (
            total_mib - sam2["peak_vram_mib"]
            if isinstance(sam2.get("peak_vram_mib"), int)
            else None
        ),
        "tools_peak_vram_mib": stages.get("tool_maps", {}).get("peak_vram_mib"),
        "prompt_injection": prompt_info,
        "fixed_prompt_coverage": prompt_info.get("injected") == design["samples"],
        "agent_result_counts": agent.get("result_counts"),
        "agent_batch_size_declared": 64,
        "sam2_status": sam2.get("status"),
        "sam2_pred_mask_files": sam2.get("pred_mask_files"),
        "extended_eval_status": extended.get("status"),
        "extended_eval_returncode": (extended.get("command") or {}).get("returncode"),
        "pipeline_returncode": pipeline_run["returncode"],
    }
    passed = (
        pipeline_run["returncode"] == 0
        and design["samples"] == 64
        and design["real"] == 32
        and design["fake"] == 32
        and design["png_inputs"] is True
        and design["png_masks"] is True
        and design["native_formats"] == ["PNG"]
        and audit["fixed_prompt_coverage"] is True
        and agent.get("status") == "ok"
        and isinstance(agent.get("peak_vram_mib"), int)
        and sam2.get("status") == "ok"
        and isinstance(sam2.get("peak_vram_mib"), int)
        and (sam2.get("pred_mask_files") or 0) > 0
        and extended.get("status") == "ok"
        and audit["extended_eval_returncode"] == 0
        and audit["all_stage_gpu_idle_le_10mib_zero_apps_query_ok"] is True
        and sum((agent.get("result_counts") or {}).values()) == 64
    )
    document = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "repo": str(repo),
            "suite_root": str(work_root / "832x"),
            "output_dir": str(output_dir),
            "gpu_total_mib": total_mib,
            "gate": "Phase 1 localization full pipeline (PNG + fixed prompt + batch_size=64 + SAM2)",
        },
        "pipeline_run": pipeline_run,
        "pipeline_benchmark": benchmark,
        "capacity_audit": audit,
        "passed": passed,
        "cleanup": {},
    }
    if not args.keep_work:
        for path in (work_root, output_dir):
            if path.exists():
                shutil.rmtree(path)
        document["cleanup"] = {"removed": [str(work_root), str(output_dir)]}
    benchmark_path.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(
            "\n[CAPACITY-AUDIT] passed=%s agent_peak=%s sam2_peak=%s tools_peak=%s "
            "headroom_agent=%s all_gpu_idle=%s\n"
            % (
                passed,
                audit["agent_peak_vram_mib"],
                audit["sam2_peak_vram_mib"],
                audit["tools_peak_vram_mib"],
                audit["agent_headroom_mib"],
                audit["all_stage_gpu_idle_le_10mib_zero_apps_query_ok"],
            )
        )
    print(f"[DONE] 64-image localisation capacity gate -> {benchmark_path}")
    print(
        f"       passed={passed} agent_peak={audit['agent_peak_vram_mib']} "
        f"sam2_peak={audit['sam2_peak_vram_mib']} "
        f"gpu_idle={audit['all_stage_gpu_idle_le_10mib_zero_apps_query_ok']}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
