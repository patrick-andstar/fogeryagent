#!/usr/bin/env python3
"""Fixed-prompt inference entry point for ForgeryVCR.

Official ``eval/inference.py`` unconditionally replaces every sample's
``_eval_user_prompt`` with ``random.choice(cfg.USER_PROMPTS)`` right before it
starts the worker processes (``run_agent_inference`` lines 467-471).  That makes
a manifest-locked prompt impossible through the official CLI.

This script does **not** modify any official file.  It imports the official
``agent_worker_process`` / ``run_batch_agent_inference`` / ``run_sam2_generation``
helpers and runs the manifest exactly as written, then byte-compares the first
user turn in every saved trajectory against the locked prompt.

Exit codes
----------
0  inference + prompt verification succeeded
2  a sample is missing from the results or its first user turn differs
1  configuration / worker failure
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue
import random
import sys
import traceback
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from termcolor import cprint

import prompt_contract


def load_manifest(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise TypeError(f"manifest must be a JSON list: {path}")
    base = path.parent
    for item in data:
        item["images"] = [
            p if os.path.isabs(str(p)) else str((base / str(p)).resolve())
            for p in item.get("images", [])
        ]
    return data


def filter_datasets(manifest: list[dict], datasets: list[str] | None) -> list[dict]:
    if not datasets:
        return list(manifest)
    if any(name.lower() == "all" for name in datasets):
        raise SystemExit("[ERROR] --datasets all is forbidden; pass explicit names")
    return [item for item in manifest if item.get("dataset") in set(datasets)]


def validate_locked_prompts(items: list[dict]) -> None:
    missing = [
        {"index": index, "image": (item.get("images") or [None])[0]}
        for index, item in enumerate(items)
        if not isinstance(item.get("_eval_user_prompt"), str)
        or not item["_eval_user_prompt"].strip()
    ]
    if missing:
        raise SystemExit(
            "[ERROR] fixed-prompt mode requires _eval_user_prompt on every "
            f"sample; {len(missing)} missing (first: {missing[:5]})"
        )


def load_prompt_map_strict(path: Path) -> dict:
    try:
        return prompt_contract.load_prompt_map_strict(path)
    except prompt_contract.PromptContractError as exc:
        raise SystemExit(f"[ERROR] {exc}") from exc


def load_meta_records(path: Path | None) -> dict[str, dict]:
    if path is None or not path.is_file():
        return {}
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("stem"):
            records[record["stem"]] = record
    return records


def validate_prompt_map_coverage(
    prompt_map: dict,
    items: list[dict],
    meta_records: dict[str, dict],
    default_trial_seed: int,
) -> dict:
    """Strict shared contract: every sample must map to a non-empty string."""
    try:
        return prompt_contract.validate_prompt_map_for_manifest(
            prompt_map,
            items,
            meta_records,
            default_trial_seed,
            source="--prompt-map",
        )
    except prompt_contract.PromptContractError as exc:
        raise SystemExit(f"[ERROR] {exc}") from exc


def run_agent(
    inference_module,
    items: list[dict],
    output_dir: Path,
    model_path: str,
    batch_size: int,
    seed: int,
) -> None:
    num_gpus = torch.cuda.device_count()
    if num_gpus < 1:
        raise RuntimeError("no visible accelerator for agent inference")
    chunk_size = (len(items) + num_gpus - 1) // num_gpus
    chunks = [items[i: i + chunk_size] for i in range(0, len(items), chunk_size)]
    output_queue = mp.Queue()
    processes = []
    for gpu_id, chunk in enumerate(chunks[:num_gpus]):
        process = mp.Process(
            target=inference_module.agent_worker_process,
            args=(gpu_id, chunk, output_queue, model_path, batch_size, seed),
        )
        process.start()
        processes.append(process)

    all_results: list[dict] = []
    worker_failures: list[dict] = []
    finished = 0
    while finished < len(processes):
        try:
            result = output_queue.get(timeout=5)
            if result is None:
                finished += 1
            elif isinstance(result, dict) and "_worker_fatal" in result:
                worker_failures.append(result)
            else:
                all_results.extend(result)
        except queue.Empty:
            if not any(process.is_alive() for process in processes):
                break
    for process in processes:
        process.join()

    crashed = [process.exitcode for process in processes if process.exitcode != 0]
    inference_errors = [item for item in all_results if item.get("inference_error")]
    if (
        worker_failures
        or crashed
        or inference_errors
        or len(all_results) != len(items)
    ):
        raise RuntimeError(
            "agent inference incomplete: "
            f"results={len(all_results)}/{len(items)}, "
            f"sample_errors={len(inference_errors)}, "
            f"worker_failures={worker_failures}, worker_exitcodes={crashed}"
        )

    results_by_dataset: dict[str, list[dict]] = defaultdict(list)
    for item in all_results:
        results_by_dataset[item.get("dataset", "unknown")].append(item)
    output_dir.mkdir(parents=True, exist_ok=True)
    for dataset, records in results_by_dataset.items():
        (output_dir / f"{dataset}.json").write_text(
            json.dumps(records, indent=4, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    cprint("[Fixed Prompt Agent] results saved.", "green")


def verify_prompt_lock(
    items: list[dict],
    output_dir: Path,
    report_path: Path,
) -> dict:
    expected_by_image = {}
    for item in items:
        images = item.get("images") or []
        if not images:
            raise RuntimeError("manifest item without images")
        key = os.path.realpath(str(images[0]))
        if key in expected_by_image:
            raise RuntimeError(f"duplicate manifest image path: {key}")
        expected_prompt = item.get("_eval_user_prompt")
        if not isinstance(expected_prompt, str) or not expected_prompt.strip():
            raise RuntimeError(
                f"manifest-locked prompt for {key} is not a non-empty string"
            )
        expected_by_image[key] = {
            "prompt": expected_prompt,
            "dataset": item.get("dataset"),
        }

    datasets = sorted({item.get("dataset") for item in items})
    checked = 0
    mismatches = []
    missing = []
    extra_results = []
    seen = set()
    per_dataset = {}
    for dataset in datasets:
        result_path = output_dir / f"{dataset}.json"
        if not result_path.is_file():
            missing.extend(
                {
                    "image": key,
                    "dataset": dataset,
                    "reason": "missing_dataset_result_file",
                }
                for key, expected in expected_by_image.items()
                if expected["dataset"] == dataset
            )
            per_dataset[dataset] = {"expected": 0, "checked": 0, "mismatches": 0}
            continue
        records = json.loads(result_path.read_text(encoding="utf-8"))
        dataset_checked = 0
        dataset_mismatches = 0
        for record in records:
            images = record.get("images") or []
            image = os.path.realpath(str(images[0])) if images else ""
            expected = expected_by_image.get(image)
            if expected is None:
                extra_results.append({"image": image, "dataset": dataset})
                continue
            seen.add(image)
            messages = record.get("messages") or []
            first_user = next(
                (message for message in messages if message.get("role") == "user"),
                None,
            )
            actual = first_user.get("content") if first_user else None
            expected_prompt = expected["prompt"]
            checked += 1
            dataset_checked += 1
            actual_is_valid = isinstance(actual, str) and actual.strip() != ""
            if not actual_is_valid or actual.encode("utf-8") != expected_prompt.encode("utf-8"):
                dataset_mismatches += 1
                mismatches.append(
                    {
                        "image": image,
                        "dataset": dataset,
                        "reason": (
                            "actual_prompt_not_nonempty_string"
                            if not actual_is_valid
                            else "prompt_bytes_differ"
                        ),
                        "expected_sha256": __import__("hashlib").sha256(
                            expected_prompt.encode("utf-8")
                        ).hexdigest(),
                        "actual_sha256": (
                            __import__("hashlib").sha256(actual.encode("utf-8")).hexdigest()
                            if isinstance(actual, str)
                            else None
                        ),
                        "expected_prefix": expected_prompt[:120],
                        "actual_prefix": (actual or "")[:120] if isinstance(actual, str) else repr(actual),
                    }
                )
        per_dataset[dataset] = {
            "expected": sum(
                1 for expected in expected_by_image.values() if expected["dataset"] == dataset
            ),
            "checked": dataset_checked,
            "mismatches": dataset_mismatches,
        }
    for image, expected in expected_by_image.items():
        if image not in seen and not any(item["image"] == image for item in missing):
            missing.append(
                {
                    "image": image,
                    "dataset": expected["dataset"],
                    "reason": "missing_result",
                }
            )
    report = {
        "contract": "first role=user trajectory content must equal the manifest-locked prompt byte-for-byte",
        "expected_samples": len(items),
        "checked_samples": checked,
        "mismatch_count": len(mismatches),
        "missing_count": len(missing),
        "extra_result_count": len(extra_results),
        "per_dataset": per_dataset,
        "mismatches": mismatches,
        "missing": missing,
        "extra_results": extra_results,
        "passed": not mismatches and not missing and not extra_results and checked == len(items),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("/root/autodl-tmp/ForgeryVCR"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", default=[])
    parser.add_argument("--model_path", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--skip-agent", action="store_true")
    parser.add_argument("--use-sam2", action="store_true")
    parser.add_argument("--require-locked-prompts", action="store_true", default=True)
    parser.add_argument("--allow-unlocked-prompts", dest="require_locked_prompts", action="store_false")
    parser.add_argument("--prompt-map", type=Path, default=None)
    parser.add_argument("--prompt-trial-seed", type=int, default=42)
    parser.add_argument("--meta-manifest", type=Path, default=None)
    parser.add_argument(
        "--prompt-lock-report",
        type=Path,
        default=None,
        help="Default: <output_dir>/prompt_lock_verification.json",
    )
    args = parser.parse_args()

    repo = args.repo.resolve()
    manifest_path = args.manifest.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = str(
        (args.model_path or (repo / "weights" / "ForgeryVCR" / "GRPO")).resolve()
    )

    os.environ.setdefault("EVAL_DATA_ROOT", str(manifest_path.parent))
    os.environ["CONSOLIDATED_DATASET_PATH"] = str(manifest_path)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    sys.path.insert(0, str(repo / "eval"))
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    import inference as official_inference  # noqa: WPS433

    items = filter_datasets(load_manifest(manifest_path), args.datasets)
    if not items:
        raise SystemExit("[ERROR] no samples selected")

    if args.prompt_map:
        prompt_map = load_prompt_map_strict(args.prompt_map)
        meta_records = load_meta_records(args.meta_manifest)
        validate_prompt_map_coverage(
            prompt_map, items, meta_records, default_trial_seed=args.prompt_trial_seed
        )

    if args.require_locked_prompts:
        validate_locked_prompts(items)

    if not args.skip_agent:
        run_agent(
            official_inference,
            items,
            output_dir,
            model_path,
            args.batch_size,
            args.seed,
        )
    else:
        cprint("[Fixed Prompt Agent] skipped", "yellow")

    sam2_args = SimpleNamespace(
        model_path=model_path,
        output_dir=str(output_dir),
        datasets=list(args.datasets),
        seed=args.seed,
    )
    if args.use_sam2:
        official_inference.run_sam2_generation(sam2_args)

    if args.require_locked_prompts and not args.skip_agent:
        report = verify_prompt_lock(
            items,
            output_dir,
            args.prompt_lock_report or (output_dir / "prompt_lock_verification.json"),
        )
        if not report["passed"]:
            print(
                f"[BLOCKED] prompt lock verification failed: "
                f"mismatches={report['mismatch_count']} missing={report['missing_count']} "
                f"extra={report['extra_result_count']}",
                file=sys.stderr,
            )
            return 2
        print(
            f"[Fixed Prompt Agent] prompt lock verified: {report['checked_samples']} samples "
            "byte-identical"
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
