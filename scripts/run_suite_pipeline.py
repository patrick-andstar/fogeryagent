#!/usr/bin/env python3
"""Strict serial GPU orchestrator for an external/manifest-driven evaluation suite.

Stage order (single 24 GB GPU, never two model services at once):

1. ``tools/start.sh`` -> ``data/prepare/generate_tool_maps.py`` -> stop every
   forensic service and assert ``nvidia-smi`` has no compute process / ~0 MiB.
2. ``eval/inference.py`` agent run with an explicit ``--datasets`` list
   (``all`` is rejected) and optional externally supplied fixed prompts.
3. SAM2 mask generation, separate process, toggleable.
4. ``run_extended_eval.py`` with the suite manifest / meta manifest.

Optional warm-engine single-image latency probe runs in its own process between
stages 2 and 3.  Every stage records real wall time, peak VRAM, and
``/root/autodl-tmp`` disk usage before/after.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from PIL import Image

import prompt_contract

try:
    from disk_gate import DiskGate
except Exception:  # pragma: no cover - gate is optional only when explicitly disabled
    DiskGate = None

from split_guard import (
    SplitLockError,
    annotate_and_filter_manifest,
    load_meta_records,
    load_split_lock,
)


# ---------------------------------------------------------------------------
# GPU / process helpers
# ---------------------------------------------------------------------------


GPU_IDLE_MAX_MIB = 10


def nvidia_memory_mib() -> int | None:
    try:
        output = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        ).stdout.strip()
        return int(output.splitlines()[0].strip())
    except Exception:
        return None


def nvidia_compute_apps() -> list[str]:
    try:
        output = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        ).stdout.strip()
        return [line for line in output.splitlines() if line.strip()]
    except Exception:
        return []


def nvidia_smi_state() -> dict:
    """Return a fully audited GPU state.

    A failed ``nvidia-smi`` query must never masquerade as an idle GPU.  Both
    the memory query and the compute-apps query have to succeed before the
    state can be considered valid; otherwise ``query_ok=False`` and
    ``idle=False`` are returned with explicit error strings.
    """
    errors = []
    memory_mib = None
    apps: list[str] = []
    memory_ok = False
    apps_ok = False
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if result.returncode == 0:
            lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
            if lines:
                memory_mib = int(lines[0])
                memory_ok = True
            else:
                errors.append("memory query returned empty output")
        else:
            errors.append(
                f"memory query exit={result.returncode}: {(result.stderr or '').strip()[:300]}"
            )
    except Exception as exc:
        errors.append(f"memory query failed: {exc!r}")
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if result.returncode == 0:
            apps = [line for line in result.stdout.splitlines() if line.strip()]
            apps_ok = True
        else:
            errors.append(
                f"compute-apps query exit={result.returncode}: {(result.stderr or '').strip()[:300]}"
            )
    except Exception as exc:
        errors.append(f"compute-apps query failed: {exc!r}")
    query_ok = bool(memory_ok and apps_ok)
    idle = bool(query_ok and memory_mib is not None and memory_mib <= GPU_IDLE_MAX_MIB and not apps)
    return {
        "memory_mib": memory_mib,
        "apps": apps,
        "query_ok": query_ok,
        "memory_query_ok": memory_ok,
        "compute_apps_query_ok": apps_ok,
        "idle": idle,
        "threshold_mib": GPU_IDLE_MAX_MIB,
        "errors": errors,
    }


class GpuMonitor(threading.Thread):
    def __init__(self, interval: float = 0.5) -> None:
        super().__init__(daemon=True)
        self.interval = interval
        self.stop_event = threading.Event()
        self.peak_mib = 0
        self.samples = 0

    def run(self) -> None:
        while not self.stop_event.is_set():
            value = nvidia_memory_mib()
            if value is not None:
                self.peak_mib = max(self.peak_mib, value)
                self.samples += 1
            self.stop_event.wait(self.interval)

    def stop(self) -> int:
        self.stop_event.set()
        self.join(timeout=5)
        return self.peak_mib


def wait_gpu_zero(timeout: float = 90.0) -> dict:
    deadline = time.time() + timeout
    history = []
    last_state = None
    while time.time() < deadline:
        state = nvidia_smi_state()
        last_state = state
        history.append(
            {
                "memory_mib": state["memory_mib"],
                "apps": state["apps"],
                "query_ok": state["query_ok"],
                "idle": state["idle"],
            }
        )
        if state["idle"]:
            return {
                "zero": True,
                "idle": True,
                "query_ok": True,
                "memory_mib": state["memory_mib"],
                "apps": state["apps"],
                "threshold_mib": GPU_IDLE_MAX_MIB,
                "history": history[-5:],
            }
        time.sleep(2)
    state = last_state or nvidia_smi_state()
    return {
        "zero": False,
        "idle": False,
        "query_ok": bool(state.get("query_ok")),
        "memory_mib": state.get("memory_mib"),
        "apps": state.get("apps"),
        "threshold_mib": GPU_IDLE_MAX_MIB,
        "errors": state.get("errors"),
        "reason": (
            "gpu_query_failed"
            if not state.get("query_ok")
            else "gpu_not_idle"
        ),
        "history": history[-10:],
    }


def process_group_members(pgid: int) -> list[dict]:
    """List live processes whose PGID equals the suite-owned process group."""
    try:
        output = subprocess.run(
            ["ps", "-eo", "pid=,ppid=,pgid=,command="],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        ).stdout
    except Exception:
        return []
    members = []
    for line in output.splitlines():
        parts = line.strip().split(None, 3)
        if len(parts) < 3:
            continue
        try:
            pid, ppid, group = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        if group == pgid:
            members.append(
                {
                    "pid": pid,
                    "ppid": ppid,
                    "pgid": group,
                    "command": parts[3] if len(parts) > 3 else "",
                }
            )
    return members


def port_is_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def wait_port_free(port: int, timeout: float = 30.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if port_is_free(port):
            return True
        time.sleep(1)
    return port_is_free(port)


class ToolServiceTracker:
    """Track exactly the tool services started by *this* suite process.

    The suite launches ``tools/start.sh`` with ``start_new_session=True`` so the
    script and every child it spawns share one dedicated process group.  Stop
    only that group (never a global ``pgrep`` scan), then verify the gateway
    port is released and the GPU returned to zero.
    """

    _active: set["ToolServiceTracker"] = set()
    _active_lock = threading.Lock()
    _history: list[dict] = []

    def __init__(self, process: subprocess.Popen, log_path: Path) -> None:
        self.process = process
        self.log_path = log_path
        self.pgid = os.getpgid(process.pid)
        self.pids_at_start = [member["pid"] for member in process_group_members(self.pgid)]
        self.started_at = datetime.now(timezone.utc).isoformat()
        self._stopped = False
        self._report: dict | None = None
        with ToolServiceTracker._active_lock:
            ToolServiceTracker._active.add(self)

    @classmethod
    def stop_all(cls, gpu_zero_timeout: float = 90.0) -> list[dict]:
        """Stop every suite-owned tracker (used by exception/signal paths)."""
        with cls._active_lock:
            trackers = list(cls._active)
        return [tracker.stop(gpu_zero_timeout) for tracker in trackers]

    @classmethod
    def history(cls) -> list[dict]:
        with cls._active_lock:
            return [dict(item) for item in cls._history]

    def stop(self, gpu_zero_timeout: float = 90.0) -> dict:
        if self._stopped:
            return self._report or {
                "pgid": self.pgid,
                "already_stopped": True,
                "gpu_zero": True,
            }
        self._stopped = True
        with ToolServiceTracker._active_lock:
            ToolServiceTracker._active.discard(self)
        actions = []
        members_before = process_group_members(self.pgid)
        if self.process.poll() is None:
            try:
                os.killpg(self.pgid, signal.SIGTERM)
                actions.append(f"SIGTERM suite-owned pgid {self.pgid}")
            except Exception as exc:
                actions.append(f"SIGTERM failed: {exc!r}")
        try:
            self.process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.pgid, signal.SIGKILL)
                actions.append(f"SIGKILL suite-owned pgid {self.pgid}")
            except Exception as exc:
                actions.append(f"SIGKILL failed: {exc!r}")
        time.sleep(2)
        remaining = process_group_members(self.pgid)
        for member in remaining:
            try:
                os.kill(member["pid"], signal.SIGKILL)
                actions.append(f"SIGKILL leftover pid {member['pid']}")
            except Exception:
                pass
        time.sleep(1)
        remaining_after_kill = process_group_members(self.pgid)
        gpu = wait_gpu_zero(gpu_zero_timeout)
        port_released = wait_port_free(5000, timeout=30.0)
        # Best-effort reap of the direct child if it was reparented.
        if self.process.poll() is None:
            try:
                self.process.kill()
            except Exception:
                pass
        self._report = {
            "pgid": self.pgid,
            "pids_at_start": self.pids_at_start,
            "members_before_stop": members_before,
            "actions": actions,
            "remaining_after_kill": remaining_after_kill,
            "port_5000_released": port_released,
            "gpu_zero_after": gpu,
            "gpu_zero": bool(gpu.get("zero") and port_released and not remaining_after_kill),
        }
        with ToolServiceTracker._active_lock:
            ToolServiceTracker._history.append(dict(self._report))
        return self._report


class ChildProcessGroupTracker:
    """Track every ``start_new_session=True`` child (tool map generator etc.).

    ``run_command`` registers the process group the instant ``Popen`` returns,
    so a parent SIGTERM during Stage 1 can never orphan the generator.  Stop is
    idempotent and records a reap report used by the signal-cleanup evidence.
    """

    _active: set["ChildProcessGroupTracker"] = set()
    _active_lock = threading.Lock()
    _history: list[dict] = []

    def __init__(self, process: subprocess.Popen, label: str) -> None:
        self.process = process
        self.label = label
        self.pgid = os.getpgid(process.pid)
        self.parent_pgid = os.getpgid(0)
        self.pids_at_start = [member["pid"] for member in process_group_members(self.pgid)]
        self.started_at = datetime.now(timezone.utc).isoformat()
        self._stopped = False
        self._report: dict | None = None
        with ChildProcessGroupTracker._active_lock:
            ChildProcessGroupTracker._active.add(self)

    @classmethod
    def stop_all(cls) -> list[dict]:
        with cls._active_lock:
            trackers = list(cls._active)
        return [tracker.stop() for tracker in trackers]

    @classmethod
    def history(cls) -> list[dict]:
        with cls._active_lock:
            return [dict(item) for item in cls._history]

    def _reap_without_popen_lock(self, timeout: float) -> bool:
        """Reap the direct child without re-entering ``Popen.wait``'s lock.

        Signal handlers interrupt a ``Popen.wait`` that already holds the
        ``_waitpid_lock``; calling ``wait`` again from the handler can leave a
        zombie behind.  ``os.waitpid`` is safe here because this tracker only
        ever wraps our own direct child.
        """
        deadline = time.time() + timeout
        while True:
            try:
                pid, status = os.waitpid(self.process.pid, os.WNOHANG)
            except ChildProcessError:
                if self.process.returncode is None:
                    self.process.returncode = -signal.SIGKILL
                return True
            if pid != 0:
                self.process.returncode = os.waitstatus_to_exitcode(status)
                return True
            if time.time() >= deadline:
                return False
            time.sleep(0.05)

    def stop(self, term_timeout: float = 15.0) -> dict:
        if self._stopped:
            return self._report or {
                "pgid": self.pgid,
                "label": self.label,
                "already_stopped": True,
            }
        self._stopped = True
        with ChildProcessGroupTracker._active_lock:
            ChildProcessGroupTracker._active.discard(self)
        actions: list[str] = []
        members_before = process_group_members(self.pgid)
        alive_at_stop = self.process.poll() is None or bool(members_before)
        if self.pgid != self.parent_pgid and (alive_at_stop or members_before):
            try:
                os.killpg(self.pgid, signal.SIGTERM)
                actions.append(f"SIGTERM child pgid {self.pgid} ({self.label})")
            except ProcessLookupError:
                actions.append(f"child pgid {self.pgid} already gone")
            except Exception as exc:  # noqa: BLE001
                actions.append(f"SIGTERM failed: {exc!r}")
        reaped = self._reap_without_popen_lock(term_timeout)
        if not reaped:
            if self.pgid != self.parent_pgid:
                try:
                    os.killpg(self.pgid, signal.SIGKILL)
                    actions.append(f"SIGKILL child pgid {self.pgid}")
                except Exception as exc:  # noqa: BLE001
                    actions.append(f"SIGKILL failed: {exc!r}")
            try:
                self.process.kill()
            except Exception:
                pass
            self._reap_without_popen_lock(5.0)
        time.sleep(0.5)
        remaining = process_group_members(self.pgid)
        for member in remaining:
            try:
                os.kill(member["pid"], signal.SIGKILL)
                actions.append(f"SIGKILL leftover child pid {member['pid']}")
            except Exception:
                pass
        if remaining:
            time.sleep(0.5)
            self._reap_without_popen_lock(2.0)
        remaining_after_kill = [
            member
            for member in process_group_members(self.pgid)
            if "defunct" not in member.get("command", "")
        ]
        zombie_after_kill = [
            member
            for member in process_group_members(self.pgid)
            if "defunct" in member.get("command", "")
        ]
        self._report = {
            "label": self.label,
            "pgid": self.pgid,
            "pid": self.process.pid,
            "pids_at_start": self.pids_at_start,
            "members_before_stop": members_before,
            "alive_at_stop": alive_at_stop,
            "actions": actions,
            "remaining_after_kill": remaining_after_kill,
            "zombie_after_kill": zombie_after_kill,
            "process_exitcode": self.process.poll(),
        }
        with ChildProcessGroupTracker._active_lock:
            ChildProcessGroupTracker._history.append(dict(self._report))
        return self._report


_SPAWN_DEFER_DEPTH = 0
_DEFERRED_SIGNAL: int | None = None
_ACTIVE_CLEANUP_GPU_TIMEOUT: float = 90.0
_CLEANUP_IN_PROGRESS = False


def _run_signal_cleanup_and_exit(signum: int, gpu_zero_timeout: float) -> None:
    global _CLEANUP_IN_PROGRESS
    if _CLEANUP_IN_PROGRESS:
        return
    _CLEANUP_IN_PROGRESS = True
    # Ignore any follow-up SIGTERM/SIGINT while cleanup is running so a second
    # signal can never re-enter or abort PGID termination mid-cleanup.
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, signal.SIG_IGN)
        except Exception:
            pass
    try:
        ChildProcessGroupTracker.stop_all()
        ToolServiceTracker.stop_all(gpu_zero_timeout)
    finally:
        raise SystemExit(128 + int(signum))


def _install_cleanup_signal_handlers(gpu_zero_timeout: float) -> dict:
    """Install SIGTERM/SIGINT handlers that reclaim the suite-owned PGID.

    The handlers call ``ChildProcessGroupTracker.stop_all`` and
    ``ToolServiceTracker.stop_all`` synchronously and then re-raise with
    ``128 + signum``.  If a signal arrives while ``_spawn_registered_process_group``
    is between ``Popen`` and tracker registration (including delivery via a
    background thread such as ``GpuMonitor``), cleanup is deferred until
    registration finishes so the new PGID can never be orphaned.  Once cleanup
    begins, follow-up termination signals are ignored so cleanup cannot be
    re-entered or interrupted.
    """
    global _ACTIVE_CLEANUP_GPU_TIMEOUT, _DEFERRED_SIGNAL, _CLEANUP_IN_PROGRESS
    _ACTIVE_CLEANUP_GPU_TIMEOUT = gpu_zero_timeout
    _DEFERRED_SIGNAL = None
    _CLEANUP_IN_PROGRESS = False
    previous: dict[int, object] = {}

    def _handler(signum, frame):  # noqa: ANN001
        global _DEFERRED_SIGNAL
        if _CLEANUP_IN_PROGRESS:
            return
        if _SPAWN_DEFER_DEPTH > 0:
            if _DEFERRED_SIGNAL is None:
                _DEFERRED_SIGNAL = int(signum)
            return
        _run_signal_cleanup_and_exit(int(signum), gpu_zero_timeout)

    for signum in (signal.SIGTERM, signal.SIGINT):
        previous[int(signum)] = signal.getsignal(signum)
        signal.signal(signum, _handler)
    return previous


def _restore_signal_handlers(previous: dict) -> None:
    for signum, handler in previous.items():
        try:
            signal.signal(int(signum), handler)
        except Exception:
            pass


def disk_snapshot(path: str = "/root/autodl-tmp") -> dict:
    usage = shutil.disk_usage(path)
    return {
        "path": path,
        "total_bytes": usage.total,
        "used_bytes": usage.used,
        "free_bytes": usage.free,
        "used_gib": round(usage.used / (1024 ** 3), 3),
        "free_gib": round(usage.free / (1024 ** 3), 3),
    }


def directory_size(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for entry in path.rglob("*"):
        if entry.is_file():
            try:
                total += entry.stat().st_size
            except OSError:
                pass
    return total


# ---------------------------------------------------------------------------
# Manifest / listing / prompt helpers
# ---------------------------------------------------------------------------


def load_manifest(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise TypeError(f"manifest must be a list: {path}")
    return data


def manifest_datasets(manifest: list[dict]) -> list[str]:
    return sorted({item.get("dataset") for item in manifest if item.get("dataset")})


def ensure_dataset_listings(suite_root: Path, manifest: list[dict]) -> dict:
    created = {}
    for dataset in manifest_datasets(manifest):
        dataset_dir = suite_root / dataset
        dataset_dir.mkdir(parents=True, exist_ok=True)
        listing = dataset_dir / f"{dataset}.txt"
        if listing.exists():
            continue
        rows = []
        for item in manifest:
            if item.get("dataset") != dataset:
                continue
            images = item.get("images") or []
            if not images:
                continue
            image = suite_root / images[0]
            rows.append(os.path.relpath(image, dataset_dir))
        listing.write_text("\n".join(rows) + "\n", encoding="utf-8")
        created[dataset] = len(rows)
    return created


def build_tool_indices(suite_root: Path, manifest: list[dict], tool_root: Path) -> dict:
    layout = {
        "ELA": ("ELA", "_ELA.png"),
        "FFT": ("FFT", "_FFT.png"),
        "NPP": ("NPP", "_NPP.png"),
    }
    indices = {tool: [] for tool in layout}
    missing = {tool: 0 for tool in layout}
    for item in manifest:
        images = item.get("images") or []
        if not images:
            continue
        image = Path(images[0])
        image_abs = image if image.is_absolute() else (suite_root / image)
        dataset = item.get("dataset", "unknown")
        stem = image_abs.stem
        relative_image = (image_abs.relative_to(suite_root)).as_posix()
        for tool, (subdir, suffix) in layout.items():
            relative_map = (tool_root / dataset / subdir / f"{stem}{suffix}").relative_to(suite_root).as_posix()
            indices[tool].append(
                {"image_path": relative_image, "tool_map_path": relative_map}
            )
            if not (suite_root / relative_map).is_file():
                missing[tool] += 1
    for tool, records in indices.items():
        path = suite_root / f"tool_maps_{tool}.json"
        path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return {"counts": {tool: len(records) for tool, records in indices.items()}, "missing": missing}


def validate_tool_map_coverage(
    suite_root: Path, manifest: list[dict], tool_root: Path
) -> dict:
    """Require exactly one existing tool map per (manifest item, tool)."""
    layout = {
        "ELA": ("ELA", "_ELA.png"),
        "FFT": ("FFT", "_FFT.png"),
        "NPP": ("NPP", "_NPP.png"),
    }
    expected = 0
    missing = []
    stems = set()
    tool_paths = set()
    for item in manifest:
        images = item.get("images") or []
        if not images:
            raise RuntimeError("manifest item without images during tool-map validation")
        image = Path(images[0])
        image_abs = image if image.is_absolute() else (suite_root / image)
        dataset = item.get("dataset", "unknown")
        stem = image_abs.stem
        if stem in stems:
            raise RuntimeError(f"duplicate manifest stem during tool-map validation: {stem}")
        stems.add(stem)
        for tool, (subdir, suffix) in layout.items():
            expected += 1
            path = tool_root / dataset / subdir / f"{stem}{suffix}"
            if not path.is_file():
                missing.append(str(path))
            tool_paths.add(str(path.resolve()))
    if missing:
        raise RuntimeError(
            f"tool-map coverage failure: {len(missing)} missing of {expected} expected; "
            f"first missing: {missing[:5]}"
        )
    if len(tool_paths) != expected:
        raise RuntimeError(
            f"tool-map path collision: {len(tool_paths)} unique paths for {expected} slots"
        )
    return {"expected": expected, "present": expected, "missing": 0}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _input_pixel_sha256(path: Path) -> str | None:
    try:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            digest = hashlib.sha256()
            digest.update(str(rgb.size).encode("ascii"))
            digest.update(b"\0")
            digest.update(rgb.tobytes())
            return digest.hexdigest()
    except Exception:
        return None


def tool_versions(repo: Path) -> dict[str, str]:
    backend_files = {
        "ELA": [repo / "tools" / "backends" / "ela" / "ela_persistent_service.py"],
        "FFT": [repo / "tools" / "backends" / "fft" / "fft_persistent_service.py"],
        "NPP": [repo / "tools" / "backends" / "npp" / "npp_persistent_service_multi.py"],
    }
    versions = {}
    for tool, files in backend_files.items():
        digest = hashlib.sha256()
        found = False
        for file in files:
            if file.is_file():
                found = True
                digest.update(_sha256_file(file).encode("ascii"))
        versions[tool] = digest.hexdigest() if found else "unavailable"
    return versions


def build_tool_cache_keys(
    suite_root: Path, manifest: list[dict], tool_root: Path, repo: Path
) -> dict:
    """Record the explicit cache tuple (pixel_sha, tool, version, params)."""
    payload = _tool_cache_payload(suite_root, manifest, tool_root, repo)
    path = suite_root / "tool_map_cache_keys.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _tool_cache_payload(
    suite_root: Path, manifest: list[dict], tool_root: Path, repo: Path
) -> dict:
    layout = {
        "ELA": ("ELA", "_ELA.png"),
        "FFT": ("FFT", "_FFT.png"),
        "NPP": ("NPP", "_NPP.png"),
    }
    params = {
        "ELA": {"img_size": 832, "source": "official generate_tool_maps defaults"},
        "FFT": {"img_size": 832, "source": "official generate_tool_maps defaults"},
        "NPP": {"img_size": 832, "source": "official generate_tool_maps defaults"},
    }
    versions = tool_versions(repo)
    entries = []
    for item in manifest:
        images = item.get("images") or []
        if not images:
            continue
        image = Path(images[0])
        image_abs = image if image.is_absolute() else (suite_root / image)
        dataset = item.get("dataset", "unknown")
        stem = image_abs.stem
        pixel_sha = _input_pixel_sha256(image_abs)
        for tool, (subdir, suffix) in layout.items():
            tool_path = tool_root / dataset / subdir / f"{stem}{suffix}"
            key_payload = {
                "input_pixel_sha256": pixel_sha,
                "tool_name": tool,
                "tool_version": versions[tool],
                "tool_params": params[tool],
            }
            cache_key = hashlib.sha256(
                json.dumps(key_payload, sort_keys=True).encode("utf-8")
            ).hexdigest()
            entries.append(
                {
                    **key_payload,
                    "cache_key": cache_key,
                    "image": image_abs.name,
                    "tool_map_path": str(tool_path.resolve()),
                    "tool_map_sha256": _sha256_file(tool_path) if tool_path.is_file() else None,
                }
            )
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "key_contract": ["input_pixel_sha256", "tool_name", "tool_version", "tool_params"],
        "tool_versions": versions,
        "tool_params": params,
        "entries": entries,
        "unique_cache_keys": len({entry["cache_key"] for entry in entries}),
        "entries_total": len(entries),
    }


def load_meta_manifest(path: Path | None) -> dict[str, dict]:
    if not path or not path.is_file():
        return {}
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        stem = record.get("stem")
        if stem:
            records[stem] = record
    return records


def load_prompt_map_strict(path: Path, *, explicit: bool) -> dict:
    """Load a fixed-prompt map without ever falling back to random prompts.

    When ``--prompt-map`` is supplied explicitly (or fixed-prompt mode is
    required), a missing file, malformed JSON, an empty mapping, or a non-object
    document is a hard error.  Auto-discovered maps are held to the same
    contract once found; they are simply not required to exist.
    """
    label = "explicit --prompt-map" if explicit else "auto-discovered prompt map"
    try:
        return prompt_contract.load_prompt_map_strict(path)
    except prompt_contract.PromptContractError as exc:
        raise RuntimeError(f"{label}: {exc}") from exc


def validate_tool_cache_keys(
    suite_root: Path,
    manifest: list[dict],
    tool_root: Path,
    repo: Path,
    *,
    context: str,
) -> dict:
    """Validate ``tool_map_cache_keys.json`` before any cached reuse.

    Reusing existing tool maps (``--skip-tool-maps`` / ``--eval-only`` / the
    official generator's own cache hits) is only allowed when every recorded
    tuple ``(input_pixel_sha256, tool_name, tool_version, tool_params)`` and the
    tool-map file SHA-256 still match the current inputs.  Any drift is fatal.
    """
    cache_path = suite_root / "tool_map_cache_keys.json"
    if not cache_path.is_file():
        raise RuntimeError(
            f"tool-map cache key file missing during {context}: {cache_path}"
        )
    try:
        document = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(
            f"tool-map cache key file unreadable during {context}: {exc!r}"
        ) from exc
    expected_document = _tool_cache_payload(suite_root, manifest, tool_root, repo)
    if document.get("key_contract") != expected_document["key_contract"]:
        raise RuntimeError(
            "tool-map cache key contract mismatch: "
            f"{document.get('key_contract')} != {expected_document['key_contract']}"
        )
    if document.get("tool_versions") != expected_document["tool_versions"]:
        raise RuntimeError(
            "tool-backend version drift invalidates the tool-map cache: "
            f"{document.get('tool_versions')} != {expected_document['tool_versions']}"
        )
    recorded = document.get("entries") or []
    expected = expected_document["entries"]
    if not isinstance(recorded, list) or len(recorded) != len(expected):
        raise RuntimeError(
            f"tool-map cache entry count mismatch during {context}: "
            f"recorded={len(recorded) if isinstance(recorded, list) else 'invalid'} "
            f"expected={len(expected)}"
        )
    recorded_by_path = {
        str(entry.get("tool_map_path")): entry
        for entry in recorded
        if isinstance(entry, dict)
    }
    mismatches = []
    for entry in expected:
        path_key = str(entry["tool_map_path"])
        stored = recorded_by_path.get(path_key)
        if stored is None:
            mismatches.append({"tool_map_path": path_key, "reason": "entry_missing"})
            continue
        for field in (
            "input_pixel_sha256",
            "tool_name",
            "tool_version",
            "tool_params",
            "cache_key",
            "tool_map_sha256",
        ):
            if stored.get(field) != entry.get(field):
                mismatches.append(
                    {
                        "tool_map_path": path_key,
                        "field": field,
                        "recorded": stored.get(field),
                        "expected": entry.get(field),
                    }
                )
    if mismatches:
        raise RuntimeError(
            f"tool-map cache key/file validation failed during {context}: "
            f"{len(mismatches)} mismatch(es); first: {mismatches[:3]}"
        )
    return {
        "validated": True,
        "context": context,
        "entries": len(expected),
        "unique_cache_keys": len({entry["cache_key"] for entry in expected}),
        "tool_versions": expected_document["tool_versions"],
        "cache_file": str(cache_path),
    }


TOOL_MAP_LAYOUT = {
    "ELA": ("ELA", "_ELA.png"),
    "FFT": ("FFT", "_FFT.png"),
    "NPP": ("NPP", "_NPP.png"),
}


def expected_tool_map_paths(
    suite_root: Path, manifest: list[dict], tool_root: Path
) -> list[Path]:
    paths = []
    for item in manifest:
        images = item.get("images") or []
        if not images:
            continue
        image = Path(images[0])
        image_abs = image if image.is_absolute() else (suite_root / image)
        dataset = item.get("dataset", "unknown")
        stem = image_abs.stem
        for tool, (subdir, suffix) in TOOL_MAP_LAYOUT.items():
            paths.append(tool_root / dataset / subdir / f"{stem}{suffix}")
    return paths


def detect_existing_tool_maps(
    suite_root: Path, manifest: list[dict], tool_root: Path
) -> dict:
    """Return any existing tool-map artefacts, including unmanifested leftovers."""
    expected = expected_tool_map_paths(suite_root, manifest, tool_root)
    expected_existing = [str(path) for path in expected if path.is_file()]
    all_files: list[str] = []
    if tool_root.is_dir():
        all_files = sorted(str(path) for path in tool_root.rglob("*") if path.is_file())
    return {
        "any": bool(expected_existing or all_files),
        "expected_files": expected_existing,
        "tool_root_files": all_files,
        "expected_count": len(expected),
        "existing_expected_count": len(expected_existing),
    }


def clear_tool_map_artifacts(suite_root: Path, tool_root: Path) -> dict:
    """Delete old tool maps + all tool-map indices before a forced regeneration."""
    suite_abs = suite_root.resolve()
    tool_abs = tool_root.resolve()
    if tool_abs == suite_abs or suite_abs not in tool_abs.parents:
        raise RuntimeError(
            f"refusing to clear suspicious tool root outside suite: {tool_abs}"
        )
    removed = []
    if tool_abs.exists():
        removed.append(str(tool_abs))
        shutil.rmtree(tool_abs)
    tool_abs.mkdir(parents=True, exist_ok=True)
    for tool in TOOL_MAP_LAYOUT:
        index = suite_root / f"tool_maps_{tool}.json"
        if index.is_file():
            removed.append(str(index))
            index.unlink()
    cache = suite_root / "tool_map_cache_keys.json"
    if cache.is_file():
        removed.append(str(cache))
        cache.unlink()
    return {"removed": removed, "tool_root": str(tool_abs)}


def inject_fixed_prompts(
    manifest: list[dict],
    suite_root: Path,
    prompt_map: dict,
    meta_records: dict[str, dict],
    default_trial_seed: int,
) -> tuple[Path | None, dict]:
    if not prompt_map:
        raise RuntimeError("fixed-prompt mode requires a non-empty prompt map")
    # Shared strict contract with run_fixed_prompt_inference.py: every sample
    # needs a non-empty string mapping, and any manifest-locked prompt must
    # match the mapping byte-for-byte.  This runs before any model worker.
    validation = prompt_contract.validate_prompt_map_for_manifest(
        prompt_map,
        manifest,
        meta_records,
        default_trial_seed,
        source="--prompt-map",
    )
    injected = 0
    output = []
    for index, item in enumerate(manifest):
        item = dict(item)
        prompt, resolution = prompt_contract.prompt_for_item(
            prompt_map, item, meta_records, default_trial_seed
        )
        if prompt is None:
            raise RuntimeError(
                "fixed-prompt injection lost a sample after validation: "
                f"index={index} resolution={resolution}"
            )
        item["_eval_user_prompt"] = prompt
        injected += 1
        output.append(item)
    path = suite_root / "eval_dataset.with_prompts.json"
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return path, {
        "injected": injected,
        "misses": 0,
        "path": str(path),
        "verified": True,
        "validation": validation,
    }


_TERM_SIGNALS = {signal.SIGTERM, signal.SIGINT}


def _child_new_session_and_unblock_signals() -> None:
    """Place child in a new session/PGID and restore unblocked TERM/INT mask."""
    os.setsid()
    if hasattr(signal, "pthread_sigmask"):
        signal.pthread_sigmask(signal.SIG_UNBLOCK, _TERM_SIGNALS)


def _spawn_registered_process_group(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict,
    stdout,
    stderr,
    register_fn,
):
    """Atomically spawn a child in its own PGID and register it before TERM/INT exit.

    Combines main-thread ``pthread_sigmask`` blocking with a Python-level
    deferral guard (``_SPAWN_DEFER_DEPTH``) so that even if a process-directed
    SIGTERM/SIGINT is delivered through a background thread (e.g. ``GpuMonitor``)
    between ``Popen`` and ``register_fn``, cleanup waits until the new PGID is
    registered and then immediately terminates and reaps it.
    """
    global _SPAWN_DEFER_DEPTH, _DEFERRED_SIGNAL
    has_sigmask = hasattr(signal, "pthread_sigmask")
    _SPAWN_DEFER_DEPTH += 1
    if has_sigmask:
        signal.pthread_sigmask(signal.SIG_BLOCK, _TERM_SIGNALS)
    process = None
    tracker = None
    try:
        process = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=stdout,
            stderr=stderr,
            text=True,
            preexec_fn=_child_new_session_and_unblock_signals,
        )
        try:
            tracker = register_fn(process)
        except BaseException:
            # Ensure a freshly spawned child is never orphaned if registration fails.
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            except Exception:
                try:
                    process.kill()
                except Exception:
                    pass
            try:
                process.wait(timeout=2.0)
            except Exception:
                pass
            raise
    finally:
        _SPAWN_DEFER_DEPTH = max(0, _SPAWN_DEFER_DEPTH - 1)
        if has_sigmask:
            signal.pthread_sigmask(signal.SIG_UNBLOCK, _TERM_SIGNALS)
    if _SPAWN_DEFER_DEPTH == 0 and _DEFERRED_SIGNAL is not None:
        sig = _DEFERRED_SIGNAL
        _DEFERRED_SIGNAL = None
        _run_signal_cleanup_and_exit(sig, _ACTIVE_CLEANUP_GPU_TIMEOUT)
    return process, tracker


def run_command(
    cmd: list[str],
    cwd: Path,
    env: dict,
    log_path: Path,
    monitor: GpuMonitor | None = None,
    timeout: float | None = None,
) -> dict:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    label = Path(cmd[1]).name if len(cmd) > 1 else cmd[0]
    with log_path.open("w", encoding="utf-8") as log_handle:
        process, tracker = _spawn_registered_process_group(
            cmd,
            cwd=cwd,
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            register_fn=lambda proc: ChildProcessGroupTracker(proc, label=label),
        )
        try:
            try:
                returncode = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                except Exception:
                    process.kill()
                returncode = -9
        finally:
            tracker.stop()
    seconds = time.perf_counter() - start
    peak = monitor.stop() if monitor is not None else None
    tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
    return {
        "cmd": cmd,
        "returncode": returncode,
        "seconds": seconds,
        "peak_vram_mib": peak,
        "log": str(log_path),
        "log_tail": tail,
    }


def base_environment(repo: Path, suite_root: Path, manifest_path: Path) -> dict:
    env = dict(os.environ)
    python_bin = str(Path(sys.executable).resolve().parent)
    env["PATH"] = python_bin + os.pathsep + env.get("PATH", "")
    env.update(
        {
            "PYTHONUNBUFFERED": "1",
            "EVAL_DATA_ROOT": str(suite_root),
            "CONSOLIDATED_DATASET_PATH": str(manifest_path),
            "HF_ENDPOINT": "https://hf-mirror.com",
            "HF_HOME": "/root/autodl-tmp/hf-cache",
            "HF_HUB_CACHE": "/root/autodl-tmp/hf-cache/hub",
            "HF_DATASETS_CACHE": "/root/autodl-tmp/hf-cache/datasets",
            "HF_XET_CACHE": "/root/autodl-tmp/hf-cache/xet",
            "TMPDIR": "/root/autodl-tmp/tmp",
            "CUDA_VISIBLE_DEVICES": "0",
        }
    )
    return env


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run_pipeline(args) -> dict:
    repo = args.repo.resolve()
    suite_root = args.suite_root.resolve()
    if not suite_root.is_dir():
        raise FileNotFoundError(f"suite root not found: {suite_root}")
    manifest_path = (args.manifest or (suite_root / "eval_dataset.json")).resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")
    manifest = load_manifest(manifest_path)
    if args.meta_manifest is not None:
        meta_path = args.meta_manifest.resolve()
    elif (suite_root / "meta_manifest.jsonl").is_file():
        meta_path = (suite_root / "meta_manifest.jsonl").resolve()
    else:
        meta_path = (suite_root.parent / "meta_manifest.jsonl").resolve()
    split_report = None
    if args.require_split_lock and not args.split_lock:
        raise RuntimeError("--require-split-lock was set but no --split-lock was supplied")
    if args.split or args.split_lock:
        if not args.split_lock:
            raise RuntimeError("--split requires --split-lock")
        lock = load_split_lock(args.split_lock)
        if args.split == "confirm" and not args.allow_confirm_run:
            raise RuntimeError(
                "confirm_split is sealed; Phase 1-2 runs must use --split diag. "
                "Pass --allow-confirm-run only for the frozen zero-shot pre-run whose "
                "predictions are immediately packed into _sealed_confirm_predictions.tar.gz."
            )
        meta_records = load_meta_records(meta_path)
        if not meta_records:
            raise RuntimeError(
                f"split guard requires meta_manifest.jsonl next to the suite: {meta_path}"
            )
        manifest, split_report = annotate_and_filter_manifest(
            manifest, meta_records, lock, args.split
        )
        if not manifest:
            raise RuntimeError(f"split guard removed every manifest sample for split={args.split}")
    datasets = list(args.datasets)
    if not datasets:
        datasets = manifest_datasets(manifest)
    if any(name.lower() == "all" for name in datasets):
        raise SystemExit("[ERROR] --datasets all is forbidden; pass explicit dataset names")
    if not datasets:
        raise SystemExit("[ERROR] no datasets resolved from manifest")

    output_dir = (args.output_dir or (repo / "inference_outputs" / args.exp_name)).resolve()
    if not args.reuse_output and output_dir.exists():
        if repo.resolve() in output_dir.parents and output_dir != repo.resolve():
            shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    tool_root = (args.tool_root or (suite_root / "tool_maps")).resolve()
    tool_root.mkdir(parents=True, exist_ok=True)
    meta_records = load_meta_manifest(meta_path)

    prompt_map = {}
    prompt_map_path = args.prompt_map
    explicit_prompt_map = prompt_map_path is not None
    if prompt_map_path is None:
        for candidate in (suite_root / "prompt_map.json", suite_root.parent / "prompt_map.json"):
            if candidate.is_file():
                prompt_map_path = candidate
                break
    if prompt_map_path is not None:
        prompt_map = load_prompt_map_strict(Path(prompt_map_path), explicit=explicit_prompt_map)
    elif args.require_fixed_prompts:
        raise RuntimeError(
            "fixed-prompt mode was requested but no --prompt-map was supplied and no "
            "prompt_map.json exists in the suite"
        )
    if prompt_map:
        manifest_for_run, prompt_info = inject_fixed_prompts(
            manifest,
            suite_root,
            prompt_map,
            meta_records,
            args.prompt_trial_seed,
        )
    else:
        manifest_for_run, prompt_info = manifest_path, {"injected": 0, "reason": "no prompt map"}

    listings_created = (
        ensure_dataset_listings(suite_root, manifest) if not args.eval_only else {}
    )
    tool_indices_before = (
        build_tool_indices(suite_root, manifest, tool_root)
        if not args.eval_only
        else {"counts": {}, "missing": {}}
    )
    if prompt_map and prompt_info.get("injected", 0) != len(manifest):
        raise RuntimeError(
            "fixed-prompt injection coverage mismatch: "
            f"{prompt_info.get('injected')} != {len(manifest)}"
        )

    env = base_environment(repo, suite_root, manifest_for_run)
    env["PYTHON"] = sys.executable
    env["INSTANCES"] = str(args.tool_instances)
    env["LOG_DIR"] = str(log_dir / "tool_services")

    benchmark: dict = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "repo": str(repo),
            "suite_root": str(suite_root),
            "manifest": str(manifest_path),
            "manifest_used": str(manifest_for_run),
            "output_dir": str(output_dir),
            "datasets": datasets,
            "mode": args.mode,
            "use_sam2": bool(args.use_sam2),
            "exp_name": args.exp_name,
            "seed": args.seed,
            "tool_instances": args.tool_instances,
            "batch_size": args.batch_size,
            "meta_manifest": str(meta_path) if meta_path.is_file() else None,
            "prompt_injection": prompt_info,
            "split_filter": split_report,
            "disk_gate_enabled": bool(args.disk_gate_enabled),
        },
        "counts": {"manifest_samples": len(manifest)},
        "listings_created": listings_created,
        "tool_indices_before": tool_indices_before,
        "stages": {},
        "gpu_checks": {},
        "disk": {"before": disk_snapshot()},
    }

    gate = None
    if args.disk_gate_enabled:
        if DiskGate is None:
            raise RuntimeError("disk_gate.py is not importable; refusing an ungated run")
        gate = DiskGate(
            args.disk_gate_root,
            reclaim_roots=[(args.output_dir or (repo / "inference_outputs")).resolve()],
        )
        bench = gate.preflight_batch(len(manifest), args.per_image_reserve)
        benchmark["disk_gate"] = {"preflight": bench}
        if split_report is not None:
            output_dir.joinpath("split_filter.json").write_text(
                json.dumps(split_report, indent=2) + "\n", encoding="utf-8"
            )
        output_dir.joinpath("split_lock.sha256").write_text(
            (split_report or {}).get("lock_sha256", "") + "\n", encoding="utf-8"
        )

    # ---------------------------- Stage 1 ----------------------------
    if args.eval_only:
        benchmark["stages"]["tool_maps"] = {"status": "skipped", "reason": "--eval-only"}
    elif not args.skip_tool_maps:
        stage_start = time.perf_counter()
        monitor = GpuMonitor()
        monitor.start()
        service_log = log_dir / "tool_services.out"
        service_log.parent.mkdir(parents=True, exist_ok=True)
        if not wait_port_free(5000, timeout=5.0):
            monitor.stop()
            raise RuntimeError(
                "port 5000 is already bound before this suite starts; refusing to "
                "adopt an unknown leftover service"
            )
        previous_handlers = _install_cleanup_signal_handlers(args.gpu_zero_timeout)
        tracker = None
        stop_actions = None
        monitor_peak = None
        try:
            # Ordinary Stage 1 must never let the official generator silently
            # reuse old tool maps whose signature is missing or no longer valid.
            existing = detect_existing_tool_maps(suite_root, manifest, tool_root)
            benchmark["tool_artifacts_pre_generate"] = existing
            cache_path = suite_root / "tool_map_cache_keys.json"
            if args.force_regenerate_tool_maps:
                benchmark["tool_cache_force_regenerate"] = clear_tool_map_artifacts(
                    suite_root, tool_root
                )
            elif existing["any"]:
                if not cache_path.is_file():
                    raise RuntimeError(
                        "[BLOCKED] existing tool maps without tool_map_cache_keys.json "
                        f"signature ({existing['existing_expected_count']}/"
                        f"{existing['expected_count']} expected files, "
                        f"{len(existing['tool_root_files'])} files under tool root); "
                        "refusing silent reuse. Re-run with --force-regenerate-tool-maps "
                        "to delete old maps/indices and regenerate from scratch."
                    )
                try:
                    benchmark["tool_cache_precheck"] = validate_tool_cache_keys(
                        suite_root,
                        manifest,
                        tool_root,
                        repo,
                        context="stage1_pre_generate_cached_reuse",
                    )
                except RuntimeError as exc:
                    raise RuntimeError(
                        "[BLOCKED] existing tool maps failed signature/input-pixel/"
                        f"file-hash validation: {exc}. Re-run with "
                        "--force-regenerate-tool-maps to delete old maps/indices "
                        "and regenerate from scratch."
                    ) from exc
            elif cache_path.is_file():
                benchmark["tool_cache_precheck"] = validate_tool_cache_keys(
                    suite_root,
                    manifest,
                    tool_root,
                    repo,
                    context="stage1_pre_generate_cached_reuse",
                )
            service_log_handle = service_log.open("w", encoding="utf-8")
            service_process, tracker = _spawn_registered_process_group(
                ["bash", str(repo / "tools" / "start.sh")],
                cwd=repo,
                env=env,
                stdout=service_log_handle,
                stderr=subprocess.STDOUT,
                register_fn=lambda proc: ToolServiceTracker(proc, service_log),
            )
            if os.environ.get("FVCR_STAGE1_RAISE_AFTER_START") == "1":
                raise RuntimeError(
                    "injected Stage 1 failure after tool services started "
                    "(FVCR_STAGE1_RAISE_AFTER_START=1)"
                )
            health = {"ok": False, "attempts": 0}
            for attempt in range(240):
                health["attempts"] = attempt + 1
                try:
                    response = requests.get("http://127.0.0.1:5000/health", timeout=3)
                    if response.status_code == 200:
                        health["ok"] = True
                        break
                except Exception:
                    pass
                if service_process.poll() is not None:
                    break
                time.sleep(1)
            if not health["ok"]:
                raise RuntimeError("forensic tool services failed to become healthy")

            generate_cmd = [
                sys.executable,
                str(repo / "data" / "prepare" / "generate_tool_maps.py"),
                "--base_dir",
                str(suite_root),
                "--datasets",
                *datasets,
                "--out_root",
                str(tool_root),
                "--tools",
                "ELA",
                "FFT",
                "NPP",
                "--workers",
                str(args.tool_workers),
                "--gateway",
                "http://127.0.0.1:5000/run",
            ]
            tool_result = run_command(
                generate_cmd, repo, env, log_dir / "generate_tool_maps.log", monitor=None
            )
            if tool_result["returncode"] != 0:
                raise RuntimeError(
                    f"generate_tool_maps failed with exit {tool_result['returncode']}"
                )
            tool_indices_after = build_tool_indices(suite_root, manifest, tool_root)
            tool_coverage = validate_tool_map_coverage(suite_root, manifest, tool_root)
            stop_actions = tracker.stop(args.gpu_zero_timeout)
            gpu_after_tools = stop_actions["gpu_zero_after"]
            benchmark["gpu_checks"]["after_tool_maps"] = gpu_after_tools
            tool_cache = build_tool_cache_keys(suite_root, manifest, tool_root, repo)
            benchmark["tool_indices_after"] = tool_indices_after
            benchmark["tool_coverage"] = tool_coverage
            benchmark["tool_cache_keys"] = {
                "path": str(suite_root / "tool_map_cache_keys.json"),
                "entries_total": tool_cache["entries_total"],
                "unique_cache_keys": tool_cache["unique_cache_keys"],
                "tool_versions": tool_cache["tool_versions"],
            }
            if not stop_actions["gpu_zero"]:
                raise RuntimeError(
                    "GPU did not return to idle (<=10 MiB / 0 apps) after tool maps"
                )
            monitor_peak = monitor.peak_mib
            if gate is not None:
                benchmark["disk_gate"]["tool_maps"] = gate.record_tree(tool_root)
                for label, path in (
                    ("tool_service", service_log),
                    ("generator", log_dir / "generate_tool_maps.log"),
                ):
                    if path.is_file() and path.stat().st_size > 10_485_760:
                        raise RuntimeError(
                            f"{label} log exceeds 10 MiB hard cap: {path} "
                            f"({path.stat().st_size} B)"
                        )
            benchmark["stages"]["tool_maps"] = {
                "status": "ok",
                "health": health,
                "seconds": time.perf_counter() - stage_start,
                "peak_vram_mib": monitor_peak,
                "generate_tool_maps": tool_result,
                "stop_services": stop_actions,
                "gpu_zero_after": gpu_after_tools,
                "tool_indices": tool_indices_after,
                "tool_coverage": tool_coverage,
            }
        except BaseException as exc:
            if tracker is not None:
                stop_actions = tracker.stop(args.gpu_zero_timeout)
            else:
                stop_all = ToolServiceTracker.stop_all(args.gpu_zero_timeout)
                stop_actions = stop_all[0] if stop_all else {"gpu_zero": True, "no_tracker": True}
            ChildProcessGroupTracker.stop_all()
            monitor_peak = monitor.peak_mib
            benchmark["stage1_process_cleanup"] = {
                "child_groups": ChildProcessGroupTracker.history(),
                "tool_services": ToolServiceTracker.history(),
            }
            benchmark["gpu_checks"]["after_tool_maps"] = stop_actions.get(
                "gpu_zero_after", {"zero": False, "reason": "stage1_aborted"}
            )
            benchmark["stages"]["tool_maps"] = {
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "seconds": time.perf_counter() - stage_start,
                "peak_vram_mib": monitor_peak,
                "stop_services": stop_actions,
                "log_tail": service_log.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
                if service_log.is_file()
                else [],
            }
            output_dir.joinpath("pipeline_benchmark.json").write_text(
                json.dumps(benchmark, indent=2) + "\n", encoding="utf-8"
            )
            raise
        finally:
            # Signal handlers / unexpected exceptions must never leave the
            # suite-owned forensic process group or any generator child alive.
            ChildProcessGroupTracker.stop_all()
            ToolServiceTracker.stop_all(args.gpu_zero_timeout)
            benchmark["stage1_process_cleanup"] = {
                "child_groups": ChildProcessGroupTracker.history(),
                "tool_services": ToolServiceTracker.history(),
            }
            monitor_peak = monitor.stop() if monitor is not None else monitor_peak
            _restore_signal_handlers(previous_handlers)
    else:
        benchmark["stages"]["tool_maps"] = {"status": "skipped", "reason": "--skip-tool-maps"}

    # Stage 2 pre-flight: this runs even with --skip-tool-maps / --eval-only.
    # Any missing tool map or a busy GPU must block before the agent starts.
    if args.skip_tool_maps:
        benchmark["tool_cache_validation"] = validate_tool_cache_keys(
            suite_root,
            manifest,
            tool_root,
            repo,
            context="skip_tool_maps_reuse",
        )
    elif args.eval_only and (suite_root / "tool_map_cache_keys.json").is_file():
        benchmark["tool_cache_validation"] = validate_tool_cache_keys(
            suite_root,
            manifest,
            tool_root,
            repo,
            context="eval_only_cached_reuse",
        )
    if not args.eval_only:
        preflight_paths = build_tool_indices(suite_root, manifest, tool_root)
        preflight_coverage = validate_tool_map_coverage(suite_root, manifest, tool_root)
        preflight_gpu = wait_gpu_zero(args.gpu_zero_timeout)
        benchmark["gpu_checks"]["before_agent"] = preflight_gpu
        benchmark["tool_coverage_preflight"] = {
            **preflight_coverage,
            "indices": preflight_paths,
        }
        if not preflight_gpu["zero"]:
            output_dir.joinpath("pipeline_benchmark.json").write_text(
                json.dumps(benchmark, indent=2) + "\n", encoding="utf-8"
            )
            raise RuntimeError(
                f"GPU is not idle before agent stage: {preflight_gpu.get('apps')} "
                f"({preflight_gpu.get('memory_mib')} MiB)"
            )

    # ---------------------------- Stage 2 ----------------------------
    if args.eval_only:
        benchmark["stages"]["agent"] = {"status": "skipped", "reason": "--eval-only"}
    else:
        if prompt_map:
            # Fixed prompts must bypass eval/inference.py's unconditional
            # random.choice override; the dedicated entry consumes the locked
            # _eval_user_prompt values and byte-verifies the trajectories.
            agent_script = Path(__file__).resolve().parent / "run_fixed_prompt_inference.py"
            agent_cmd = [
                sys.executable,
                str(agent_script),
                "--repo",
                str(repo),
                "--manifest",
                str(manifest_for_run),
                "--output_dir",
                str(output_dir),
                "--datasets",
                *datasets,
                "--seed",
                str(args.seed),
                "--batch-size",
                str(args.batch_size),
                "--prompt-map",
                str(Path(prompt_map_path)),
                "--prompt-trial-seed",
                str(args.prompt_trial_seed),
                "--meta-manifest",
                str(meta_path),
                "--require-locked-prompts",
            ]
        else:
            agent_cmd = [
                sys.executable,
                str(repo / "eval" / "inference.py"),
                "--model_path",
                str(args.model_path),
                "--output_dir",
                str(output_dir),
                "--datasets",
                *datasets,
                "--seed",
                str(args.seed),
            ]
        monitor = GpuMonitor()
        monitor.start()
        agent_result = run_command(agent_cmd, repo, env, log_dir / "agent_inference.log", monitor=monitor)
        gpu_after_agent = wait_gpu_zero(args.gpu_zero_timeout)
        benchmark["gpu_checks"]["after_agent"] = gpu_after_agent
        result_counts = {}
        for dataset in datasets:
            result_path = output_dir / f"{dataset}.json"
            if result_path.is_file():
                try:
                    result_counts[dataset] = len(json.loads(result_path.read_text(encoding="utf-8")))
                except Exception:
                    result_counts[dataset] = None
            else:
                result_counts[dataset] = None
        expected_counts = {
            dataset: sum(1 for item in manifest if item.get("dataset") == dataset)
            for dataset in datasets
        }
        count_mismatches = {
            dataset: {"expected": expected, "observed": result_counts.get(dataset)}
            for dataset, expected in expected_counts.items()
            if result_counts.get(dataset) != expected
        }
        benchmark["stages"]["agent"] = {
            "status": "ok"
            if agent_result["returncode"] == 0
            and gpu_after_agent["zero"]
            and not count_mismatches
            else "error",
            "seconds": agent_result["seconds"],
            "peak_vram_mib": agent_result["peak_vram_mib"],
            "samples": len(manifest),
            "result_counts": result_counts,
            "expected_result_counts": expected_counts,
            "result_count_mismatches": count_mismatches,
            "prompt_lock": bool(prompt_map),
            "throughput_samples_per_s": (
                len(manifest) / agent_result["seconds"] if agent_result["seconds"] > 0 else None
            ),
            "mean_seconds_per_sample": (
                agent_result["seconds"] / len(manifest) if manifest else None
            ),
            "command": agent_result,
            "gpu_zero_after": gpu_after_agent,
        }
        benchmark["disk"]["after_agent"] = disk_snapshot()
        if agent_result["returncode"] != 0 or not gpu_after_agent["zero"] or count_mismatches:
            output_dir.joinpath("pipeline_benchmark.json").write_text(
                json.dumps(benchmark, indent=2) + "\n", encoding="utf-8"
            )
            raise RuntimeError(
                "agent inference stage failed, GPU did not return to zero, or "
                f"result counts mismatch: {count_mismatches}"
            )

    # ---------------------- Stage 2.5: latency probe ----------------------
    if args.eval_only:
        benchmark["stages"]["latency_probe"] = {"status": "skipped", "reason": "--eval-only"}
    elif args.latency_probe > 0 or args.latency_probe == -1:
        probe_n = 0 if args.latency_probe == -1 else min(args.latency_probe, len(manifest))
        probe_cmd = [
            sys.executable,
            str(Path(__file__).resolve().parent / "latency_probe.py"),
            "--repo",
            str(repo),
            "--suite-root",
            str(suite_root),
            "--manifest",
            str(manifest_for_run),
            "--model-path",
            str(args.model_path),
            "--output",
            str(output_dir / "latency_probe.json"),
            "--n",
            str(probe_n),
            "--seed",
            str(args.seed),
        ]
        monitor = GpuMonitor()
        monitor.start()
        probe_result = run_command(
            probe_cmd, repo, env, log_dir / "latency_probe.log", monitor=monitor
        )
        gpu_after_probe = wait_gpu_zero(args.gpu_zero_timeout)
        benchmark["gpu_checks"]["after_latency_probe"] = gpu_after_probe
        probe_document = None
        probe_path = output_dir / "latency_probe.json"
        if probe_path.is_file():
            try:
                probe_document = json.loads(probe_path.read_text(encoding="utf-8"))
            except Exception:
                probe_document = None
        benchmark["stages"]["latency_probe"] = {
            "status": "ok" if probe_result["returncode"] == 0 and gpu_after_probe["zero"] else "error",
            "seconds": probe_result["seconds"],
            "peak_vram_mib": probe_result["peak_vram_mib"],
            "latency": probe_document.get("latency_seconds") if probe_document else None,
            "command": probe_result,
            "gpu_zero_after": gpu_after_probe,
        }
        if probe_result["returncode"] != 0 or not gpu_after_probe["zero"]:
            output_dir.joinpath("pipeline_benchmark.json").write_text(
                json.dumps(benchmark, indent=2) + "\n", encoding="utf-8"
            )
            raise RuntimeError("latency probe failed or GPU did not return to zero")
    else:
        benchmark["stages"]["latency_probe"] = {"status": "skipped"}

    # ---------------------------- Stage 3 ----------------------------
    if args.eval_only:
        benchmark["stages"]["sam2"] = {"status": "skipped", "reason": "--eval-only"}
    elif args.use_sam2 and args.mode == "localization":
        if prompt_map:
            sam2_script = Path(__file__).resolve().parent / "run_fixed_prompt_inference.py"
            sam2_cmd = [
                sys.executable,
                str(sam2_script),
                "--repo",
                str(repo),
                "--manifest",
                str(manifest_for_run),
                "--output_dir",
                str(output_dir),
                "--datasets",
                *datasets,
                "--seed",
                str(args.seed),
                "--skip-agent",
                "--use-sam2",
                "--prompt-map",
                str(Path(prompt_map_path)),
                "--prompt-trial-seed",
                str(args.prompt_trial_seed),
                "--meta-manifest",
                str(meta_path),
            ]
        else:
            sam2_cmd = [
                sys.executable,
                str(repo / "eval" / "inference.py"),
                "--model_path",
                str(args.model_path),
                "--output_dir",
                str(output_dir),
                "--datasets",
                *datasets,
                "--seed",
                str(args.seed),
                "--skip_agent",
                "--use_sam2",
            ]
        monitor = GpuMonitor()
        monitor.start()
        sam2_result = run_command(sam2_cmd, repo, env, log_dir / "sam2_masks.log", monitor=monitor)
        gpu_after_sam2 = wait_gpu_zero(args.gpu_zero_timeout)
        benchmark["gpu_checks"]["after_sam2"] = gpu_after_sam2
        mask_count = 0
        mask_root = output_dir / "pred_masks"
        if mask_root.is_dir():
            mask_count = sum(1 for _ in mask_root.rglob("*.png"))
        benchmark["stages"]["sam2"] = {
            "status": "ok" if sam2_result["returncode"] == 0 and gpu_after_sam2["zero"] else "error",
            "seconds": sam2_result["seconds"],
            "peak_vram_mib": sam2_result["peak_vram_mib"],
            "pred_mask_files": mask_count,
            "command": sam2_result,
            "gpu_zero_after": gpu_after_sam2,
        }
        benchmark["disk"]["after_sam2"] = disk_snapshot()
        if sam2_result["returncode"] != 0 or not gpu_after_sam2["zero"]:
            output_dir.joinpath("pipeline_benchmark.json").write_text(
                json.dumps(benchmark, indent=2) + "\n", encoding="utf-8"
            )
            raise RuntimeError("SAM2 stage failed or GPU did not return to zero")
    else:
        benchmark["stages"]["sam2"] = {
            "status": "skipped",
            "reason": "use_sam2 disabled" if not args.use_sam2 else "cls_only mode",
        }

    # ---------------------------- Stage 4 ----------------------------
    eval_cmd = [
        sys.executable,
        str(Path(__file__).resolve().parent / "run_extended_eval.py"),
        "--results_dir",
        str(output_dir),
        "--manifest",
        str(manifest_path),
        "--output_dir",
        str(output_dir / "extended_eval"),
        "--mode",
        args.mode,
        "--bootstrap_n",
        str(args.bootstrap_n),
        "--bootstrap_seed",
        str(args.seed),
    ]
    if args.mode == "localization" and args.use_sam2:
        eval_cmd.extend(["--mask_dir", str(output_dir / "pred_masks")])
    if meta_path.is_file():
        eval_cmd.extend(["--meta_manifest", str(meta_path)])
    if not args.eval_strict:
        eval_cmd.append("--no-strict-exec-errors")
    eval_result = run_command(eval_cmd, repo, env, log_dir / "extended_eval.log")
    gpu_after_extended_eval = wait_gpu_zero(args.gpu_zero_timeout)
    benchmark["gpu_checks"]["after_extended_eval"] = gpu_after_extended_eval
    eval_report_path = output_dir / "extended_eval" / "diag_report.json"
    eval_report = None
    if eval_report_path.is_file():
        try:
            eval_report = json.loads(eval_report_path.read_text(encoding="utf-8"))
        except Exception:
            eval_report = None
    blocking = (eval_report or {}).get("execution_fault_blocking", {})
    benchmark["stages"]["extended_eval"] = {
        "status": "blocked_on_execution_faults"
        if eval_result["returncode"] == 2
        else (
            "ok"
            if eval_result["returncode"] == 0 and gpu_after_extended_eval["zero"]
            else "error"
        ),
        "seconds": eval_result["seconds"],
        "command": eval_result,
        "report": str(eval_report_path),
        "blocked_on_execution_faults": bool(blocking.get("blocked_on_execution_faults")),
        "fatal_fault_count": blocking.get("fatal_fault_count"),
        "gpu_zero_after": gpu_after_extended_eval,
    }
    benchmark["disk"]["after_eval"] = disk_snapshot()

    # ---------------------- disk / throughput summary ----------------------
    benchmark["disk"]["after"] = disk_snapshot()
    benchmark["disk"]["per_image_bytes"] = {
        "suite_832x": directory_size(suite_root) / max(1, len(manifest)),
        "tool_maps": directory_size(tool_root) / max(1, len(manifest)),
        "pred_masks": directory_size(output_dir / "pred_masks") / max(1, len(manifest)),
    }
    benchmark["disk"]["component_bytes"] = {
        "suite_832x": directory_size(suite_root),
        "tool_maps": directory_size(tool_root),
        "pred_masks": directory_size(output_dir / "pred_masks"),
        "results_json": directory_size(output_dir),
    }
    benchmark_path = output_dir / "pipeline_benchmark.json"
    benchmark_path.write_text(json.dumps(benchmark, indent=2) + "\n", encoding="utf-8")
    if args.benchmark_json:
        args.benchmark_json.parent.mkdir(parents=True, exist_ok=True)
        args.benchmark_json.write_text(json.dumps(benchmark, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] pipeline benchmark -> {benchmark_path}")
    for stage in ("tool_maps", "agent", "latency_probe", "sam2", "extended_eval"):
        entry = benchmark["stages"].get(stage, {})
        if entry:
            print(
                f"       {stage}: status={entry.get('status')} "
                f"seconds={entry.get('seconds')} peak_vram={entry.get('peak_vram_mib')}"
            )
    if eval_result["returncode"] != 0:
        raise RuntimeError(
            "extended evaluator failed or blocked on execution faults "
            f"(exit={eval_result['returncode']}); see {eval_report_path}"
        )
    if not gpu_after_extended_eval["zero"]:
        raise RuntimeError(
            "GPU did not return to idle (<=10 MiB / 0 apps) after extended eval: "
            f"{gpu_after_extended_eval.get('memory_mib')} MiB / "
            f"{gpu_after_extended_eval.get('apps')}"
        )
    if args.eval_strict and (eval_report or {}).get(
        "execution_fault_blocking", {}
    ).get("blocked_on_execution_faults"):
        raise RuntimeError(
            "extended evaluator reported execution faults; pipeline is nonzero by contract"
        )
    if gate is not None:
        marker = output_dir / ".suite_complete.json"
        marker.write_text(
            json.dumps(
                {
                    "suite": suite_root.name,
                    "exp_name": args.exp_name,
                    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                    "manifest_samples": len(manifest),
                    "split_filter": split_report,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        benchmark["disk_gate"]["output"] = gate.record_tree(output_dir)
    return benchmark


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("/root/autodl-tmp/ForgeryVCR"))
    parser.add_argument("--suite-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--datasets", nargs="+", default=[])
    parser.add_argument("--exp-name", default="ext_eval_suite")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--tool-root", type=Path, default=None)
    parser.add_argument("--meta-manifest", type=Path, default=None)
    parser.add_argument("--prompt-map", type=Path, default=None)
    parser.add_argument(
        "--require-fixed-prompts",
        action="store_true",
        help="Fail unless a non-empty prompt map covers every manifest sample.",
    )
    parser.add_argument("--prompt-trial-seed", type=int, default=42)
    parser.add_argument("--model-path", type=Path, default=Path("/root/autodl-tmp/ForgeryVCR/weights/ForgeryVCR/GRPO"))
    parser.add_argument("--mode", choices=("localization", "cls_only"), default="localization")
    parser.add_argument("--use-sam2", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-tool-maps", action="store_true")
    parser.add_argument(
        "--force-regenerate-tool-maps",
        action="store_true",
        help=(
            "Delete every existing tool map/index and regenerate from scratch. "
            "Required when old tool maps have no valid signature."
        ),
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip Stages 1-3 and run only the extended evaluator (fault-propagation tests).",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--tool-instances", type=int, default=1)
    parser.add_argument("--tool-workers", type=int, default=16)
    parser.add_argument("--latency-probe", type=int, default=0, help="0=off, -1=all, N=first N")
    parser.add_argument("--bootstrap-n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu-zero-timeout", type=float, default=90.0)
    parser.add_argument("--eval-strict", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--benchmark-json", type=Path, default=None)
    parser.add_argument("--reuse-output", action="store_true", help="Keep existing output files instead of cleaning them.")
    parser.add_argument("--split-lock", type=Path, default=None)
    parser.add_argument("--split", choices=("diag", "confirm"), default=None)
    parser.add_argument("--require-split-lock", action="store_true")
    parser.add_argument("--allow-confirm-run", action="store_true")
    parser.add_argument("--disk-gate-root", type=Path, default=Path("/root/autodl-tmp"))
    parser.add_argument("--disable-disk-gate", dest="disk_gate_enabled", action="store_false")
    parser.set_defaults(disk_gate_enabled=True)
    parser.add_argument("--per-image-reserve", type=int, default=12_000_000)
    args = parser.parse_args()
    try:
        run_pipeline(args)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        message = str(exc).lower()
        return 2 if ("blocked" in message or "exit=2" in message) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
