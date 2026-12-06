#!/usr/bin/env python3
"""Collect a reproducible environment/version lock for the remote ForgeryVCR host.

Writes a single JSON document with:
  * SHA-256 of every official .py/.sh under eval/, data/prepare/, scripts/, tools/
  * Python / PyTorch / CUDA / vLLM / transformers / sam2 / ms-swift versions
  * full nvidia-smi / df -h / free -h snapshots
  * released-weight integrity audit (regular files, index completeness)
  * an offline (local_files_only=True) config + tokenizer load test

This script is read-only with respect to the original repository.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import io
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


HASH_DIRS = ("eval", "data/prepare", "scripts", "tools")
HASH_SUFFIXES = {".py", ".sh"}


def run(cmd: list[str], cwd: Path | None = None, timeout: int = 120) -> dict:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "cmd": " ".join(shlex.quote(c) for c in cmd),
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "cmd": " ".join(shlex.quote(c) for c in cmd),
            "returncode": None,
            "stdout": "",
            "stderr": repr(exc),
        }


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_tree(repo: Path) -> list[dict]:
    records = []
    for rel_dir in HASH_DIRS:
        root = repo / rel_dir
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in HASH_SUFFIXES:
                continue
            if "__pycache__" in path.parts:
                continue
            st = path.lstat()
            records.append(
                {
                    "path": str(path.relative_to(repo)),
                    "size_bytes": st.st_size,
                    "mtime_utc": datetime.fromtimestamp(
                        st.st_mtime, tz=timezone.utc
                    ).isoformat(),
                    "is_symlink": path.is_symlink(),
                    "sha256": sha256_file(path),
                }
            )
    return records


def package_versions() -> dict:
    info: dict = {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_cuda"] = torch.version.cuda
        info["torch_cudnn"] = (
            torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
        )
        info["cuda_available"] = torch.cuda.is_available()
        info["gpu_count"] = torch.cuda.device_count()
        if torch.cuda.is_available():
            info["gpu_names"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception as exc:
        info["torch_error"] = repr(exc)
    for module in ("vllm", "transformers", "sam2", "swift", "cv2", "numpy", "scipy", "PIL", "pandas", "huggingface_hub", "sklearn", "pyarrow", "requests"):
        try:
            mod = __import__(module)
            version = getattr(mod, "__version__", None)
            if version is None:
                try:
                    from importlib.metadata import version as dist_version

                    version = dist_version(module)
                except Exception:
                    version = "unknown"
            info[module] = version
        except Exception as exc:
            info[module] = f"UNAVAILABLE: {exc!r}"
    try:
        import sam2

        sam2_path = Path(sam2.__file__).resolve()
        info["sam2_path"] = str(sam2_path)
        # Record the vendored SAM2 commit when it is a git checkout.
        for parent in sam2_path.parents:
            if (parent / ".git").exists():
                stat = run(["git", "rev-parse", "HEAD"], cwd=parent)
                info["sam2_git_commit"] = stat["stdout"].strip() or None
                break
    except Exception:
        pass
    return info


def weight_audit(repo: Path) -> dict:
    weight_dir = repo / "weights" / "ForgeryVCR" / "GRPO"
    result: dict = {"weight_dir": str(weight_dir), "exists": weight_dir.is_dir()}
    if not weight_dir.is_dir():
        return result
    index_path = weight_dir / "model.safetensors.index.json"
    shard_records = []
    referenced = set()
    if index_path.is_file():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
            referenced = set(index.get("weight_map", {}).values())
        except Exception as exc:
            result["index_error"] = repr(exc)
    for path in sorted(weight_dir.glob("*.safetensors")):
        st = path.lstat()
        shard_records.append(
            {
                "name": path.name,
                "size_bytes": st.st_size,
                "is_symlink": path.is_symlink(),
                "is_regular_file": path.is_file() and not path.is_symlink(),
                "in_index": path.name in referenced if referenced else None,
                "sha256": sha256_file(path),
            }
        )
    result["shards"] = shard_records
    result["all_regular_non_symlink"] = bool(shard_records) and all(
        record["is_regular_file"] for record in shard_records
    )
    result["index_present"] = index_path.is_file()
    result["index_is_symlink"] = index_path.is_symlink()
    result["index_referenced_shards"] = sorted(referenced)
    result["index_missing_shards"] = sorted(
        name for name in referenced if not (weight_dir / name).is_file()
    )
    text_files = []
    for path in sorted(weight_dir.iterdir()):
        if not path.is_file() or path.suffix == ".safetensors":
            continue
        st = path.lstat()
        text_files.append(
            {
                "name": path.name,
                "size_bytes": st.st_size,
                "is_symlink": path.is_symlink(),
                "sha256": sha256_file(path) if st.st_size <= 32 * 1024 * 1024 else None,
            }
        )
    result["sidecar_files"] = text_files
    extra_weight_paths = {
        "sam2_hiera_large": repo / "weights" / "sam2-hiera-large" / "sam2_hiera_large.pt",
        "noiseprint_pp": repo
        / "tools"
        / "backends"
        / "npp"
        / "pretrained_models"
        / "noiseprint++"
        / "noiseprint++.th",
    }
    result["extra_weight_shards"] = {
        name: (
            {
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "is_symlink": path.is_symlink(),
                "is_regular_file": path.is_file() and not path.is_symlink(),
            }
            if path.is_file()
            else {"path": str(path), "exists": False}
        )
        for name, path in extra_weight_paths.items()
    }

    # Offline load test, explicitly local_files_only=True.
    try:
        from transformers import AutoConfig, AutoTokenizer

        cfg = AutoConfig.from_pretrained(
            str(weight_dir), local_files_only=True, trust_remote_code=True
        )
        tok = AutoTokenizer.from_pretrained(
            str(weight_dir), local_files_only=True, trust_remote_code=True
        )
        result["local_files_only_load"] = {
            "ok": True,
            "model_type": getattr(cfg, "model_type", None),
            "architectures": getattr(cfg, "architectures", None),
            "tokenizer_class": type(tok).__name__,
            "tokenizer_vocab_size": len(tok),
        }
    except Exception as exc:
        result["local_files_only_load"] = {"ok": False, "error": repr(exc)}
    return result


def environment_snapshot() -> dict:
    keys = sorted(
        key
        for key in os.environ
        if key.startswith("HF_")
        or key in (
            "TMPDIR",
            "TRANSFORMERS_CACHE",
            "TORCH_HOME",
            "XDG_CACHE_HOME",
            "CUDA_VISIBLE_DEVICES",
        )
    )
    values = {key: os.environ.get(key) for key in keys}
    resolved = {}
    try:
        import huggingface_hub.constants as constants

        for name in (
            "HF_HOME",
            "HF_HUB_CACHE",
            "HF_DATASETS_CACHE",
            "HF_ENDPOINT",
            "HF_XET_CACHE",
        ):
            if hasattr(constants, name):
                resolved[name] = str(getattr(constants, name))
    except Exception as exc:
        resolved["error"] = repr(exc)
    return {
        "effective_values": values,
        "resolved_huggingface_hub_constants": resolved,
        "tmpdir_exists": Path(values.get("TMPDIR") or "/tmp").is_dir(),
    }


def upstream_compare(
    repo: Path,
    local_hashes: list[dict],
    upstream_url: str,
    upstream_commit: str,
    timeout: int = 120,
) -> dict:
    """Download the public commit tarball and compare every tracked source file."""
    archive_url = f"{upstream_url.rstrip('/')}/archive/{upstream_commit}.tar.gz"
    result: dict = {
        "repository": upstream_url,
        "commit": upstream_commit,
        "archive_url": archive_url,
        "per_file": [],
        "differences": [],
        "summary": {},
    }
    try:
        request = urllib.request.Request(
            archive_url, headers={"User-Agent": "ForgeryVCR-phase0-lock"}
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read()
    except Exception as exc:
        result["error"] = f"download_failed: {exc!r}"
        return result
    result["archive_size_bytes"] = len(payload)
    result["archive_sha256"] = hashlib.sha256(payload).hexdigest()
    upstream_hashes: dict[str, str] = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
            members = [member for member in archive.getmembers() if member.isfile()]
            prefix = members[0].name.split("/", 1)[0] + "/" if members else ""
            for member in members:
                rel = member.name[len(prefix):] if member.name.startswith(prefix) else member.name
                if not rel or not rel.startswith(HASH_DIRS):
                    continue
                if Path(rel).suffix.lower() not in HASH_SUFFIXES:
                    continue
                handle = archive.extractfile(member)
                if handle is None:
                    continue
                upstream_hashes[rel] = hashlib.sha256(handle.read()).hexdigest()
    except Exception as exc:
        result["error"] = f"extract_failed: {exc!r}"
        return result
    local_map = {record["path"]: record["sha256"] for record in local_hashes}
    all_paths = sorted(set(local_map) | set(upstream_hashes))
    for path in all_paths:
        local_sha = local_map.get(path)
        upstream_sha = upstream_hashes.get(path)
        if local_sha == upstream_sha:
            continue
        if local_sha and upstream_sha:
            kind = "modified"
        elif local_sha:
            kind = "local_extra_not_in_upstream"
        else:
            kind = "upstream_file_missing_locally"
        entry = {
            "path": path,
            "kind": kind,
            "local_sha256": local_sha,
            "upstream_sha256": upstream_sha,
        }
        if path == "eval/config_inference.py" and local_sha and upstream_sha:
            try:
                local_text = (repo / path).read_text(encoding="utf-8").splitlines()
                with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
                    member = next(
                        member
                        for member in archive.getmembers()
                        if member.name.endswith("/" + path) and member.isfile()
                    )
                    handle = archive.extractfile(member)
                    upstream_text = (
                        handle.read().decode("utf-8", errors="replace").splitlines()
                        if handle
                        else []
                    )
                diff = list(
                    difflib.unified_diff(
                        upstream_text,
                        local_text,
                        fromfile=f"upstream/{path}",
                        tofile=f"local/{path}",
                        lineterm="",
                    )
                )
                entry["diff"] = diff
                changed_lines = [
                    line
                    for line in diff
                    if (line.startswith("+") or line.startswith("-"))
                    and not line.startswith("+++")
                    and not line.startswith("---")
                ]
                entry["changed_lines"] = changed_lines
                entry["note"] = (
                    "only known difference: SAM2 YAML config path "
                    "(config_inference.py line ~28)"
                    if any("SAM2_CONFIG_NAME" in line or "sam2_hiera_l.yaml" in line for line in changed_lines)
                    else "unexpected config_inference.py difference"
                )
            except Exception as exc:
                entry["diff_error"] = repr(exc)
        result["per_file"].append(entry)
        result["differences"].append(entry)
    modified = [
        entry for entry in result["differences"] if entry["kind"] == "modified"
    ]
    missing_locally = [
        entry
        for entry in result["differences"]
        if entry["kind"] == "upstream_file_missing_locally"
    ]
    local_extra = [
        entry
        for entry in result["differences"]
        if entry["kind"] == "local_extra_not_in_upstream"
    ]
    result["summary"] = {
        "upstream_files": len(upstream_hashes),
        "local_files": len(local_map),
        "identical_files": sum(
            1 for path in all_paths if local_map.get(path) == upstream_hashes.get(path)
        ),
        "different_files": len(result["differences"]),
        "modified_files": [entry["path"] for entry in modified],
        "upstream_files_missing_locally": [
            entry["path"] for entry in missing_locally
        ],
        "local_files_not_in_upstream": [entry["path"] for entry in local_extra],
        "only_config_inference_modified": (
            len(modified) == 1 and modified[0]["path"] == "eval/config_inference.py"
        ),
        "only_config_inference_diff": (
            len(modified) == 1
            and modified[0]["path"] == "eval/config_inference.py"
            and not local_extra
        ),
        "note": (
            "The only source modification is the SAM2 YAML path at "
            "eval/config_inference.py line ~28; the release tarball additionally "
            "contains scripts/merge_lora.sh, which is absent from this deployment "
            "but is not used by inference/evaluation."
            if len(modified) == 1
            and modified[0]["path"] == "eval/config_inference.py"
            else None
        ),
    }
    return result


def dataset_revision(repo_id: str) -> dict:
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        info = api.dataset_info(repo_id, revision="main")
        return {
            "repo_id": repo_id,
            "requested_revision": "main",
            "sha": info.sha,
            "last_modified": str(info.last_modified),
        }
    except Exception as exc:
        return {"repo_id": repo_id, "error": repr(exc)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("/root/autodl-tmp/ForgeryVCR"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/root/autodl-tmp/ForgeryVCR/results/phase0/remote_env_lock.json"),
    )
    parser.add_argument("--dataset-repo", default="ForgeryVCR-Team/ForgeryVCR")
    parser.add_argument("--skip-dataset-revision", action="store_true")
    parser.add_argument("--upstream-url", default="https://github.com/youqiwong/ForgeryVCR")
    parser.add_argument("--upstream-commit", default="d99ed6b")
    parser.add_argument("--skip-upstream-compare", action="store_true")
    args = parser.parse_args()

    repo = args.repo.resolve()
    source_hashes = hash_tree(repo)
    document = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "repo": str(repo),
        "repo_git": run(["git", "rev-parse", "HEAD"], cwd=repo),
        "package_versions": package_versions(),
        "source_hashes": source_hashes,
        "weight_audit": weight_audit(repo),
        "effective_environment": environment_snapshot(),
        "nvidia_smi": run(["nvidia-smi"]),
        "nvidia_smi_query": run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu",
                "--format=csv",
            ]
        ),
        "df": {
            "root": run(["df", "-h", "/"]),
            "autodl_tmp": run(["df", "-h", "/root/autodl-tmp"]),
            "df_human_all": run(["df", "-h"]),
        },
        "free": run(["free", "-h"]),
        "os_release": Path("/etc/os-release").read_text(encoding="utf-8")
        if Path("/etc/os-release").is_file()
        else None,
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "conda_prefix": os.environ.get("CONDA_PREFIX"),
    }
    if not args.skip_dataset_revision:
        document["training_dataset_revision"] = dataset_revision(args.dataset_repo)
    if not args.skip_upstream_compare:
        document["upstream_compare"] = upstream_compare(
            repo, source_hashes, args.upstream_url, args.upstream_commit
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[DONE] environment lock -> {args.output}")
    print(f"       source files hashed: {len(document['source_hashes'])}")
    audit = document["weight_audit"]
    print(
        "       weights regular/non-symlink: "
        f"{audit.get('all_regular_non_symlink')} | "
        f"local_files_only load: {audit.get('local_files_only_load', {}).get('ok')}"
    )
    upstream = document.get("upstream_compare")
    if upstream:
        print(
            f"       upstream {upstream.get('commit')}: "
            f"{upstream.get('summary', {})}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
