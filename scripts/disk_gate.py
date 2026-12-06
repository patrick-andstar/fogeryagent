#!/usr/bin/env python3
"""Executable disk gate for the ForgeryVCR extension pipeline.

Implements the plan contract (§3.3):
  * one exclusive ``flock`` at ``/root/autodl-tmp/.fv_disk_gate.lock``;
  * one-byte allocation probe -> ``A = max(f_frsize, st_blocks * 512)``;
  * batch admission with a protected 15 GiB floor and an independent
    12,000,000,000 B temporary-pool quota;
  * allocation-aligned pre-write guard using the exact guarded-bytes formula;
  * ``du -B1``-equivalent ledger updates (``st_blocks * 512``);
  * FIFO reclaim ordered by ``completed_at_utc -> st_mtime_ns -> path`` with
    ``DISK_GATE_EXHAUSTED`` when every reclaimable candidate is gone.

The module is importable (``DiskGate``) and runnable:
``python disk_gate.py --self-test`` or ``--status`` / ``--preflight``.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_ROOT = "/root/autodl-tmp"
DEFAULT_FLOOR_BYTES = 16_106_127_360
DEFAULT_TEMP_POOL_QUOTA = 12_000_000_000
LOCK_NAME = ".fv_disk_gate.lock"
STATE_NAME = ".fv_disk_gate_state.json"
SUITE_MARKER = ".suite_complete.json"

PERMANENT_PATHS = (
    "/root/autodl-tmp/fvdata/osn/ImageForgeriesOSN_Dataset.zip",
    "/root/autodl-tmp/fvdata/autosplice/AutoSplice.zip",
)


class DiskGateError(RuntimeError):
    code = "DISK_GATE_ERROR"


class DiskGateBlocked(DiskGateError):
    code = "DISK_PREWRITE_GATE_BLOCKED"


class DiskGateExhausted(DiskGateError):
    code = "DISK_GATE_EXHAUSTED"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def allocation_aligned_bytes(unit: int) -> int:
    return max(4096, int(unit))


def guarded_bytes(sizes, unit: int) -> int:
    unit = allocation_aligned_bytes(unit)
    total = 0
    payload = 0
    for raw in sizes:
        size = max(1, int(raw))
        payload += size
        total += math.ceil(size / unit) * unit + unit
    total += math.ceil(payload * 0.05)
    return int(total)


def _allocated_bytes(path: Path) -> int:
    try:
        stat = path.stat()
    except OSError:
        return 0
    if path.is_file():
        return int(getattr(stat, "st_blocks", 0)) * 512
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            candidate = Path(root) / name
            try:
                total += int(getattr(candidate.stat(), "st_blocks", 0)) * 512
            except OSError:
                pass
    return total


def _dir_apparent_bytes(path: Path) -> int:
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                pass
    return total


def _is_permanent(path: Path) -> bool:
    resolved = str(path.resolve())
    return any(resolved == permanent or resolved.startswith(permanent + "/") for permanent in PERMANENT_PATHS)


class DiskGate:
    def __init__(
        self,
        root: str | Path = DEFAULT_ROOT,
        *,
        floor_bytes: int = DEFAULT_FLOOR_BYTES,
        temp_pool_quota: int = DEFAULT_TEMP_POOL_QUOTA,
        state_path: str | Path | None = None,
        temp_pool_root: str | Path | None = None,
        reclaim_roots=None,
        reclaim_extra=None,
        enable_reclaim: bool = True,
    ) -> None:
        self.root = Path(root)
        self.floor_bytes = int(floor_bytes)
        self.temp_pool_quota = int(temp_pool_quota)
        self.state_path = Path(state_path) if state_path else self.root / STATE_NAME
        self.temp_pool_root = Path(temp_pool_root) if temp_pool_root else self.root / "fv_temp_pool"
        self.lock_path = self.root / LOCK_NAME
        self.reclaim_roots = [Path(item) for item in (reclaim_roots or [self.root / "fv_suites"])]
        self.reclaim_extra = [Path(item) for item in (reclaim_extra or [])]
        self.enable_reclaim = enable_reclaim
        self._lock_fd: int | None = None
        self._lock_depth = 0
        self._mutex = threading.RLock()
        self.root.mkdir(parents=True, exist_ok=True)
        self.temp_pool_root.mkdir(parents=True, exist_ok=True)
        self._allocation_unit: int | None = None
        self._state: dict = self._empty_state()

    # ------------------------------------------------------------------ state
    @staticmethod
    def _empty_state() -> dict:
        return {
            "version": 1,
            "updated_at_utc": utc_now(),
            "temp_paths": {},
            "steady_paths": {},
            "temp_pool_used_bytes": 0,
            "steady_bytes": 0,
            "allocation_unit": None,
            "events": [],
        }

    def _load_state(self) -> None:
        if not self.state_path.is_file():
            self._state = self._empty_state()
            return
        try:
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                state = self._empty_state()
                state.update(payload)
                state.setdefault("temp_paths", {})
                state.setdefault("steady_paths", {})
                state.setdefault("events", [])
                self._state = state
                return
        except Exception:
            pass
        self._state = self._empty_state()

    def _refresh_totals(self) -> None:
        for bucket, total_key in (("temp_paths", "temp_pool_used_bytes"), ("steady_paths", "steady_bytes")):
            paths = self._state.get(bucket, {})
            total = 0
            missing = []
            for raw in list(paths):
                path = Path(raw)
                if not path.exists():
                    missing.append(raw)
                    continue
                total += _allocated_bytes(path)
            for raw in missing:
                paths.pop(raw, None)
            self._state[total_key] = int(total)
        self._state["updated_at_utc"] = utc_now()

    def _save_state(self) -> None:
        self._refresh_totals()
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        tmp.write_text(json.dumps(self._state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.state_path)

    def _append_event(self, kind: str, **payload) -> None:
        events = self._state.setdefault("events", [])
        events.append({"at_utc": utc_now(), "kind": kind, **payload})
        self._state["events"] = events[-200:]

    # ------------------------------------------------------------------- lock
    @contextlib.contextmanager
    def locked(self, blocking: bool = True):
        with self._mutex:
            if self._lock_depth == 0:
                self.root.mkdir(parents=True, exist_ok=True)
                fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o644)
                flags = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
                try:
                    fcntl.flock(fd, flags)
                except BlockingIOError:
                    os.close(fd)
                    raise
                self._lock_fd = fd
                self._load_state()
            self._lock_depth += 1
            try:
                yield self
            finally:
                self._lock_depth -= 1
                if self._lock_depth == 0 and self._lock_fd is not None:
                    try:
                        fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
                    finally:
                        os.close(self._lock_fd)
                        self._lock_fd = None

    # --------------------------------------------------------------- geometry
    def allocation_unit(self) -> int:
        with self.locked():
            return self._allocation_unit_locked()

    def _allocation_unit_locked(self) -> int:
        if self._allocation_unit is not None:
            return self._allocation_unit
        probe = self.root / ".fv_disk_gate_probe_1b"
        with probe.open("wb") as handle:
            handle.write(b"\0")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            blocks = getattr(probe.stat(), "st_blocks", 0)
        finally:
            try:
                probe.unlink()
            except OSError:
                pass
        unit = max(os.statvfs(self.root).f_frsize, int(blocks) * 512, 4096)
        self._allocation_unit = int(unit)
        self._state["allocation_unit"] = int(unit)
        return int(unit)

    def disk_usage(self) -> dict:
        usage = shutil.disk_usage(self.root)
        return {
            "root": str(self.root),
            "total_bytes": int(usage.total),
            "used_bytes": int(usage.used),
            "free_bytes": int(usage.free),
            "free_gib": round(usage.free / (1024 ** 3), 3),
            "allocation_unit": self._allocation_unit_locked(),
        }

    # ------------------------------------------------------------------ ledger
    def record_paths(self, paths, *, temp: bool = False) -> dict:
        with self.locked():
            bucket = "temp_paths" if temp else "steady_paths"
            for raw in paths:
                path = Path(raw)
                if _is_permanent(path):
                    continue
                self._state[bucket][str(path.resolve())] = _allocated_bytes(path)
            self._save_state()
            return self.status_locked()

    def record_tree(self, path, *, temp: bool = False) -> dict:
        return self.record_paths([Path(path)], temp=temp)

    def status(self) -> dict:
        with self.locked():
            return self.status_locked()

    def status_locked(self) -> dict:
        self._refresh_totals()
        usage = self.disk_usage()
        return {
            "disk": usage,
            "floor_bytes": self.floor_bytes,
            "temp_pool_quota": self.temp_pool_quota,
            "temp_pool_used_bytes": int(self._state.get("temp_pool_used_bytes", 0)),
            "temp_pool_peak_bytes": max(
                [int(self._state.get("temp_pool_used_bytes", 0))]
                + [
                    int(event.get("temp_pool_used_bytes", 0))
                    for event in self._state.get("events", [])
                ]
            ),
            "steady_bytes": int(self._state.get("steady_bytes", 0)),
            "temp_paths": list(self._state.get("temp_paths", {})),
        }

    # ------------------------------------------------------------- admission
    def preflight_batch(self, n_images: int, per_image_reserve_bytes: int, *, use_temp_pool: bool = False) -> dict:
        batch_reserved = max(0, int(n_images)) * max(0, int(per_image_reserve_bytes))
        with self.locked():
            for attempt in range(2):
                usage = self.disk_usage()
                required = self.floor_bytes + batch_reserved + (self.temp_pool_quota if use_temp_pool else 0)
                if usage["free_bytes"] >= required:
                    payload = {
                        "ok": True,
                        "attempt": attempt,
                        "required_bytes": int(required),
                        "batch_reserved_bytes": int(batch_reserved),
                        "free_bytes": int(usage["free_bytes"]),
                        "floor_bytes": self.floor_bytes,
                    }
                    self._append_event("preflight_ok", **payload)
                    self._save_state()
                    return payload
                reclaimed = self._reclaim_locked(usage["free_bytes"], required)
                if not reclaimed:
                    break
            usage = self.disk_usage()
            required = self.floor_bytes + batch_reserved + (self.temp_pool_quota if use_temp_pool else 0)
            payload = {
                "ok": False,
                "required_bytes": int(required),
                "batch_reserved_bytes": int(batch_reserved),
                "free_bytes": int(usage["free_bytes"]),
                "floor_bytes": self.floor_bytes,
            }
            self._append_event("preflight_blocked", **payload)
            self._save_state()
            raise DiskGateExhausted(
                f"DISK_GATE_EXHAUSTED: free={usage['free_bytes']} required={required} "
                f"(floor={self.floor_bytes} batch={batch_reserved} "
                f"temp_pool={'12GB' if use_temp_pool else '0'})"
            )

    # ------------------------------------------------------------ write guard
    def guard_sizes(self, sizes, *, temp: bool = False, operation: str = "write") -> dict:
        with self.locked():
            return self._guard_sizes_locked(sizes, temp=temp, operation=operation)

    def _guard_sizes_locked(self, sizes, *, temp: bool, operation: str) -> dict:
        sizes = [int(size) for size in sizes]
        unit = self._allocation_unit_locked()
        guarded = guarded_bytes(sizes, unit)
        usage = self.disk_usage()
        if usage["free_bytes"] - guarded < self.floor_bytes:
            payload = {
                "operation": operation,
                "sizes": sizes,
                "guarded_bytes": int(guarded),
                "free_bytes": int(usage["free_bytes"]),
                "floor_bytes": self.floor_bytes,
            }
            self._append_event("guard_blocked_floor", **payload)
            self._save_state()
            raise DiskGateBlocked(
                "DISK_PREWRITE_GATE_BLOCKED: "
                f"free={usage['free_bytes']} guarded={guarded} floor={self.floor_bytes} "
                f"operation={operation}"
            )
        if temp:
            self._refresh_totals()
            used = int(self._state.get("temp_pool_used_bytes", 0))
            if used + guarded > self.temp_pool_quota:
                payload = {
                    "operation": operation,
                    "sizes": sizes,
                    "guarded_bytes": int(guarded),
                    "temp_pool_used_bytes": used,
                    "temp_pool_quota": self.temp_pool_quota,
                }
                self._append_event("guard_blocked_temp_pool", **payload)
                self._save_state()
                raise DiskGateBlocked(
                    "DISK_PREWRITE_GATE_BLOCKED: "
                    f"temp_pool_used={used} guarded={guarded} quota={self.temp_pool_quota} "
                    f"operation={operation}"
                )
        return {
            "guarded_bytes": int(guarded),
            "free_bytes": int(usage["free_bytes"]),
            "allocation_unit": int(unit),
            "temp": bool(temp),
        }

    @contextlib.contextmanager
    def guarded_write(self, sizes, *, temp: bool = False, operation: str = "write"):
        with self.locked():
            info = self._guard_sizes_locked(sizes, temp=temp, operation=operation)
            yield info

    def write_bytes(
        self,
        path: Path,
        data: bytes,
        *,
        temp: bool = False,
        fsync: bool = False,
        track: bool = True,
    ) -> dict:
        path = Path(path)
        with self.locked():
            info = self._guard_sizes_locked([len(data)], temp=temp, operation=f"write:{path.name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as handle:
                handle.write(data)
                if fsync:
                    handle.flush()
                    os.fsync(handle.fileno())
            if track:
                self._state["temp_paths" if temp else "steady_paths"][str(path.resolve())] = _allocated_bytes(path)
                self._save_state()
            return {**info, "path": str(path), "bytes": len(data)}

    def copy_file(self, source: Path, destination: Path, *, temp: bool = False) -> dict:
        source = Path(source)
        data = source.read_bytes()
        return self.write_bytes(destination, data, temp=temp)

    # --------------------------------------------------------------- reclaim
    def _reclaim_candidates(self) -> list[dict]:
        candidates: list[dict] = []
        for root in self.reclaim_roots:
            if not root.exists():
                continue
            for marker in sorted(root.rglob(SUITE_MARKER)):
                suite_dir = marker.parent
                completed = None
                try:
                    completed = json.loads(marker.read_text(encoding="utf-8")).get("completed_at_utc")
                except Exception:
                    completed = None
                for child in sorted(suite_dir.iterdir()):
                    if not child.is_dir():
                        continue
                    name = child.name.lower()
                    if "b1_native" in name or name in ("temp_extract", "extract", "tmp", "temp"):
                        category = "a_b1_or_temp"
                    elif name in ("tool_maps", "tool_maps_b0", "tool_maps_b1"):
                        category = "b_tool_maps"
                    elif name in ("832x", "832", "resized"):
                        category = "c_832"
                    else:
                        continue
                    candidates.append(self._candidate(child, category, completed))
        for extra in self.reclaim_extra:
            if extra.exists():
                category = "extra_temp" if "temp" in extra.name.lower() else "extra_cache"
                candidates.append(self._candidate(extra, category, None))
        return candidates

    def _candidate(self, path: Path, category: str, completed_at_utc: str | None) -> dict:
        try:
            mtime_ns = path.stat().st_mtime_ns
        except OSError:
            mtime_ns = 0
        return {
            "path": str(path.resolve()),
            "category": category,
            "completed_at_utc": completed_at_utc or "",
            "completed_sort": completed_at_utc or "9999-12-31T23:59:59.999999+00:00",
            "st_mtime_ns": int(mtime_ns),
            "bytes": _allocated_bytes(path),
        }

    @staticmethod
    def _candidate_sort_key(candidate: dict):
        return (
            candidate.get("completed_sort", ""),
            int(candidate.get("st_mtime_ns", 0)),
            candidate.get("path", ""),
        )

    def reclaim_candidates(self) -> list[dict]:
        with self.locked():
            return sorted(self._reclaim_candidates(), key=self._candidate_sort_key)

    def reclaim(self, required_bytes: int = 0) -> dict:
        with self.locked():
            usage = self.disk_usage()
            return self._reclaim_locked(usage["free_bytes"], required_bytes)

    def _reclaim_locked(self, free_bytes: int, required_bytes: int) -> dict:
        if not self.enable_reclaim:
            return {"ok": False, "reason": "reclaim_disabled", "removed": []}
        removed = []
        for candidate in sorted(self._reclaim_candidates(), key=self._candidate_sort_key):
            if required_bytes and free_bytes >= required_bytes:
                break
            path = Path(candidate["path"])
            if _is_permanent(path):
                continue
            if candidate["category"].startswith("extra"):
                pass
            elif path.name.lower() not in ("tool_maps", "832x", "resized", "832") and not (
                "b1_native" in path.name.lower() or path.name.lower() in ("temp_extract", "extract", "tmp", "temp")
            ):
                continue
            try:
                shutil.rmtree(path)
            except OSError as exc:
                removed.append({**candidate, "ok": False, "error": repr(exc)})
                continue
            removed.append({**candidate, "ok": True})
            for bucket in ("temp_paths", "steady_paths"):
                self._state[bucket].pop(str(path.resolve()), None)
            self._save_state()
            free_bytes = shutil.disk_usage(self.root).free
        self._append_event("reclaim", removed=len(removed), required_bytes=int(required_bytes))
        self._save_state()
        return {"ok": bool(removed), "removed": removed, "free_bytes": int(free_bytes)}

    # -------------------------------------------------------------- self-test
    def self_test(self) -> int:
        checks = []
        assert guarded_bytes([128] * 64, 4096) == 524_698, guarded_bytes([128] * 64, 4096)
        checks.append("guarded-bytes formula (64x128 B @ 4096 = 524698)")
        with tempfile.TemporaryDirectory(prefix="fv_disk_gate_selftest_") as temp:
            root = Path(temp)
            gate = DiskGate(
                root,
                floor_bytes=1 << 20,
                temp_pool_quota=1 << 20,
                state_path=root / "state.json",
                reclaim_roots=[root / "suites"],
                enable_reclaim=True,
            )
            unit = gate.allocation_unit()
            assert unit >= 4096 and unit % 512 == 0
            checks.append(f"one-byte probe allocation unit = {unit}")
            gate.write_bytes(root / "steady.bin", b"x" * 10000)
            state = gate.status()
            assert state["steady_bytes"] >= 512
            checks.append("steady ledger via st_blocks")
            gate.write_bytes(root / "temp" / "temp.bin", b"y" * 10000, temp=True)
            state = gate.status()
            assert state["temp_pool_used_bytes"] >= 512
            checks.append("temp-pool ledger")
            try:
                gate.guard_sizes([2 << 20], temp=True)
                raise AssertionError("temp quota should block")
            except DiskGateBlocked:
                checks.append("temp-pool quota blocks pre-write")
            try:
                gate.preflight_batch(10_000_000, 1 << 20)
                raise AssertionError("impossible batch should exhaust")
            except DiskGateExhausted:
                checks.append("batch admission exhausts -> DISK_GATE_EXHAUSTED")
            suite_a = root / "suites" / "a"
            suite_b = root / "suites" / "b"
            for suite, completed, stamp in (
                (suite_b, "2026-01-02T00:00:00+00:00", 2),
                (suite_a, "2026-01-01T00:00:00+00:00", 1),
            ):
                (suite / "tool_maps").mkdir(parents=True)
                (suite / "tool_maps" / "x.bin").write_bytes(b"z" * 1024)
                (suite / SUITE_MARKER).write_text(
                    json.dumps({"completed_at_utc": completed}), encoding="utf-8"
                )
                os.utime(suite / "tool_maps", (stamp, stamp))
            ordered = gate.reclaim_candidates()
            assert [Path(item["path"]).parent.name for item in ordered] == ["a", "b"]
            checks.append("FIFO reclaim completed_at_utc ordering")
            for gate2 in (
                DiskGate(
                    root,
                    floor_bytes=1 << 20,
                    state_path=root / "state2.json",
                    reclaim_roots=[],
                    enable_reclaim=False,
                ),
            ):
                try:
                    with gate.locked():
                        try:
                            with gate2.locked(blocking=False):
                                raise AssertionError("second gate should not acquire the lock")
                        except BlockingIOError:
                            checks.append("exclusive flock blocks a second gate")
                finally:
                    pass
        print("[SELF-TEST] PASS")
        for check in checks:
            print(f"  - {check}")
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--reclaim", action="store_true")
    parser.add_argument("--n-images", type=int, default=0)
    parser.add_argument("--per-image-bytes", type=int, default=12_000_000)
    parser.add_argument("--required-bytes", type=int, default=0)
    parser.add_argument("--use-temp-pool", action="store_true")
    parser.add_argument("--guard-sizes", nargs="*", type=int, default=None)
    parser.add_argument("--temp", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        with tempfile.TemporaryDirectory(prefix="fv_disk_gate_bootstrap_") as bootstrap:
            return DiskGate(bootstrap).self_test()
    gate = DiskGate(args.root, enable_reclaim=True)
    if args.status:
        print(json.dumps(gate.status(), indent=2))
        return 0
    if args.preflight:
        try:
            print(
                json.dumps(
                    gate.preflight_batch(
                        args.n_images,
                        args.per_image_bytes,
                        use_temp_pool=args.use_temp_pool,
                    ),
                    indent=2,
                )
            )
        except DiskGateError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        return 0
    if args.reclaim:
        print(json.dumps(gate.reclaim(args.required_bytes), indent=2))
        return 0
    if args.guard_sizes is not None:
        try:
            print(json.dumps(gate.guard_sizes(args.guard_sizes, temp=args.temp), indent=2))
        except DiskGateError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
