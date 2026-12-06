#!/usr/bin/env python3
"""Warm-engine single-image latency probe using the official inference functions.

Loads ``eval/inference.py`` as a module (no source modification), builds one
vLLM engine, and runs the official agent loop one image at a time so the
reported p50/p95 are real per-image agent latencies rather than batch averages.
Runs in its own process so the 24 GB GPU is fully released on exit.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--suite-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n", type=int, default=0, help="Number of samples; 0 means all.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=3072)
    args = parser.parse_args()

    os.environ["EVAL_DATA_ROOT"] = str(args.suite_root.resolve())
    os.environ["CONSOLIDATED_DATASET_PATH"] = str(args.manifest.resolve())
    sys.path.insert(0, str((args.repo / "eval").resolve()))

    import torch
    from swift.llm import InferRequest, RequestConfig, VllmEngine  # noqa: F401
    from swift.plugin import agent_templates

    import config_inference as cfg
    import inference as official_inference

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    items = []
    manifest_dir = args.manifest.resolve().parent
    for item in manifest:
        item = dict(item)
        images = item.get("images") or []
        if not images:
            continue
        image = images[0]
        if not os.path.isabs(image):
            image = str((manifest_dir / image).resolve())
        item["images"] = [image]
        if not item.get("_eval_user_prompt"):
            rng = random.Random(args.seed)
            item["_eval_user_prompt"] = rng.choice(cfg.USER_PROMPTS)
        items.append(item)
    if args.n and args.n > 0:
        items = items[: args.n]
    if not items:
        raise SystemExit("no manifest items for latency probe")

    engine = VllmEngine(
        model_id_or_path=str(args.model_path),
        tensor_parallel_size=1,
        max_model_len=8192,
        gpu_memory_utilization=0.9,
        limit_mm_per_prompt={"image": 5},
        seed=args.seed,
    )
    if hasattr(engine.default_template, "agent_template"):
        engine.default_template.agent_template = agent_templates["hermes"]()
    tool_map_loader = official_inference.ToolMapLoader(cfg.TOOL_MAP_JSON_PATHS)
    request_config = RequestConfig(
        max_tokens=args.max_tokens,
        temperature=1.0,
        stop=[],
        seed=args.seed,
    )
    tools = json.loads(cfg.TOOLS_JSON_STRING)

    latencies = []
    records = []
    for index, item in enumerate(items):
        start = time.perf_counter()
        result = official_inference.run_batch_agent_inference(
            engine, [item], request_config, tools, tool_map_loader
        )
        elapsed = time.perf_counter() - start
        latencies.append(elapsed)
        answer = ""
        for message in reversed(result[0].get("messages", [])):
            if message.get("role") == "assistant":
                answer = message.get("content", "")
                break
        records.append(
            {
                "index": index,
                "image": item["images"][0],
                "seconds": elapsed,
                "answer": answer[:500],
                "error": result[0].get("inference_error"),
            }
        )
        print(f"[latency] {index + 1}/{len(items)} {elapsed:.3f}s", flush=True)

    latencies_array = np.asarray(latencies, dtype=np.float64)
    document = {
        "n": len(latencies),
        "latency_seconds": {
            "mean": float(latencies_array.mean()),
            "p50": float(np.percentile(latencies_array, 50)),
            "p90": float(np.percentile(latencies_array, 90)),
            "p95": float(np.percentile(latencies_array, 95)),
            "min": float(latencies_array.min()),
            "max": float(latencies_array.max()),
            "sum": float(latencies_array.sum()),
        },
        "samples_per_second": 1.0 / float(latencies_array.mean()),
        "records": records,
        "seed": args.seed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] latency probe -> {args.output}")
    print(
        f"       p50={document['latency_seconds']['p50']:.3f}s "
        f"p95={document['latency_seconds']['p95']:.3f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
