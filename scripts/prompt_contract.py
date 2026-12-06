#!/usr/bin/env python3
"""Shared strict fixed-prompt contract for both evaluation entry points.

The manifest-locked prompt must never be silently replaced, guessed, or
accepted with a non-string value.  Both ``run_suite_pipeline.py`` and
``run_fixed_prompt_inference.py`` call the functions here *before* any model
worker starts:

* every manifest sample must resolve to a key present in ``--prompt-map``;
* the mapped prompt must be a real non-whitespace string (numbers, ``None``,
  empty strings, whitespace-only strings and non-dict containers are fatal);
* when the manifest already carries ``_eval_user_prompt``, the mapped text must
  equal it byte-for-byte.
"""

from __future__ import annotations

import json
from pathlib import Path


class PromptContractError(RuntimeError):
    """Raised when a fixed-prompt mapping violates the strict contract."""


def load_prompt_map_strict(path: Path) -> dict:
    if not path.is_file():
        raise PromptContractError(f"--prompt-map not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - surface the parse failure verbatim
        raise PromptContractError(
            f"--prompt-map is not valid JSON ({path}): {exc!r}"
        ) from exc
    if not isinstance(payload, dict) or not payload:
        raise PromptContractError(
            f"--prompt-map must be a non-empty JSON object keyed by pair_id: {path}"
        )
    return payload


def first_image(item: dict) -> str | None:
    images = item.get("images") or []
    if not images:
        return None
    return str(images[0])


def resolve_prompt_key(
    item: dict,
    meta_records: dict[str, dict] | None,
    default_trial_seed: int,
) -> dict:
    """Resolve the prompt-map key/trial seed for one manifest sample.

    ``meta_records`` is keyed by image stem.  Without a meta manifest the
    manifest item itself may carry ``pair_id`` / ``source_group_id``; if it
    carries neither, the image stem is the only honest key and is used.
    """
    image = first_image(item)
    if image is None:
        return {
            "image": None,
            "stem": None,
            "pair_id": "",
            "key": "",
            "trial_seed": str(default_trial_seed),
            "reason": "missing_images",
        }
    stem = Path(image).stem
    meta = (meta_records or {}).get(stem) or {}
    pair_id = str(
        meta.get("pair_id")
        or meta.get("source_group_id")
        or item.get("pair_id")
        or item.get("source_group_id")
        or ""
    )
    trial_seed = meta.get(
        "prompt_trial_seed", item.get("prompt_trial_seed", default_trial_seed)
    )
    return {
        "image": image,
        "stem": stem,
        "pair_id": pair_id,
        "key": pair_id or stem,
        "trial_seed": str(trial_seed),
        "reason": None,
    }


def prompt_for_item(
    prompt_map: dict,
    item: dict,
    meta_records: dict[str, dict] | None,
    default_trial_seed: int,
) -> tuple[str | None, dict]:
    resolution = resolve_prompt_key(item, meta_records, default_trial_seed)
    if resolution["reason"]:
        return None, resolution
    entry = prompt_map.get(resolution["key"])
    if not isinstance(entry, dict):
        return None, resolution
    trial = entry.get(resolution["trial_seed"])
    if not isinstance(trial, dict):
        return None, resolution
    prompt = trial.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return None, resolution
    return prompt, resolution


def validate_prompt_map_for_manifest(
    prompt_map: dict,
    manifest: list[dict],
    meta_records: dict[str, dict] | None = None,
    default_trial_seed: int = 42,
    *,
    source: str = "--prompt-map",
) -> dict:
    """Strictly validate a prompt map against *every* manifest sample."""
    if not isinstance(prompt_map, dict) or not prompt_map:
        raise PromptContractError(
            f"{source} must be a non-empty JSON object keyed by pair_id"
        )
    if not isinstance(manifest, list) or not manifest:
        raise PromptContractError("manifest must be a non-empty JSON list")

    errors: list[dict] = []
    checked = 0
    manifest_locked = 0
    for index, item in enumerate(manifest):
        if not isinstance(item, dict):
            errors.append({"index": index, "reason": "manifest_item_not_dict"})
            continue
        resolution = resolve_prompt_key(item, meta_records, default_trial_seed)
        if resolution["reason"]:
            errors.append({"index": index, **resolution})
            continue
        key = resolution["key"]
        entry = prompt_map.get(key)
        if not isinstance(entry, dict):
            errors.append(
                {
                    "index": index,
                    "stem": resolution["stem"],
                    "pair_id": resolution["pair_id"],
                    "key": key,
                    "trial_seed": resolution["trial_seed"],
                    "reason": "mapping_key_missing_or_not_dict",
                }
            )
            continue
        trial = entry.get(resolution["trial_seed"])
        if not isinstance(trial, dict):
            errors.append(
                {
                    "index": index,
                    "stem": resolution["stem"],
                    "pair_id": resolution["pair_id"],
                    "key": key,
                    "trial_seed": resolution["trial_seed"],
                    "reason": "trial_mapping_missing_or_not_dict",
                    "value_type": type(trial).__name__,
                }
            )
            continue
        prompt = trial.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            errors.append(
                {
                    "index": index,
                    "stem": resolution["stem"],
                    "pair_id": resolution["pair_id"],
                    "key": key,
                    "trial_seed": resolution["trial_seed"],
                    "reason": "prompt_not_nonempty_string",
                    "value_type": type(prompt).__name__,
                    "value": prompt if isinstance(prompt, (str, int, float, bool)) or prompt is None else repr(prompt),
                }
            )
            continue
        locked = item.get("_eval_user_prompt")
        if locked is not None:
            if not isinstance(locked, str) or not locked.strip():
                errors.append(
                    {
                        "index": index,
                        "stem": resolution["stem"],
                        "reason": "manifest_locked_prompt_not_nonempty_string",
                        "value_type": type(locked).__name__,
                    }
                )
                continue
            manifest_locked += 1
            if prompt.encode("utf-8") != locked.encode("utf-8"):
                errors.append(
                    {
                        "index": index,
                        "stem": resolution["stem"],
                        "pair_id": resolution["pair_id"],
                        "key": key,
                        "trial_seed": resolution["trial_seed"],
                        "reason": "mapped_prompt_conflicts_with_manifest_lock",
                        "mapped_sha256": _sha256_text(prompt),
                        "manifest_sha256": _sha256_text(locked),
                    }
                )
                continue
        checked += 1

    if errors:
        raise PromptContractError(
            f"{source} failed strict validation for {len(errors)} of "
            f"{len(manifest)} manifest samples; first: {errors[:5]}"
        )
    return {
        "validated": True,
        "source": source,
        "checked_samples": checked,
        "manifest_locked_samples": manifest_locked,
        "unique_keys": len({resolve_prompt_key(item, meta_records, default_trial_seed)["key"] for item in manifest}),
    }


def _sha256_text(value: str) -> str:
    import hashlib

    return hashlib.sha256(value.encode("utf-8")).hexdigest()
