"""
Process-owned temporary directory tracking for gatk_hc.

Only paths created/registered by *this* process are deleted. Never scans /tmp
or removes dirs belonging to other processes.
"""

from __future__ import annotations

import atexit
import logging
import os
import shutil
import signal
import tempfile
import threading
from pathlib import Path
from typing import Optional, Sequence, Set, Union

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]

# Hard requirement: every managed temp dir uses this prefix.
OWNED_PREFIX = "gatk_hc_"
_OWNER_MARKER = ".gatk_hc_owner"

_lock = threading.Lock()
_owned: Set[Path] = set()
_cleaned = False
_signals_installed = False


def mkdtemp(prefix: str = OWNED_PREFIX, *, dir: Optional[PathLike] = None) -> Path:
    """
    Create a temporary directory owned by this process and register it for cleanup.

    ``prefix`` must start with ``gatk_hc_`` so accidental broader prefixes are rejected.
    """
    if not prefix.startswith(OWNED_PREFIX):
        raise ValueError(f"temp prefix must start with {OWNED_PREFIX!r}, got {prefix!r}")
    path = Path(tempfile.mkdtemp(prefix=prefix, dir=str(dir) if dir is not None else None))
    _write_owner_marker(path)
    register(path)
    return path


def register(path: PathLike) -> Path:
    """Register an existing path created by this process for later cleanup."""
    global _cleaned
    p = Path(path).resolve()
    with _lock:
        _owned.add(p)
        _cleaned = False
    return p


def unregister(path: PathLike) -> None:
    """Stop tracking a path (e.g. after intentional keep / already removed)."""
    p = Path(path).resolve()
    with _lock:
        _owned.discard(p)


def owned_paths() -> Set[Path]:
    with _lock:
        return set(_owned)


def cleanup_registered(*, ignore_errors: bool = True) -> int:
    """
    Delete all temp paths registered by this process.

    Returns the number of paths successfully removed. Safe to call multiple times.
    """
    global _cleaned
    with _lock:
        paths = list(_owned)
        _owned.clear()
        _cleaned = True

    removed = 0
    for p in paths:
        if _safe_remove(p, ignore_errors=ignore_errors):
            removed += 1
    if removed:
        logger.info("Cleaned %d gatk_hc temporary path(s) owned by pid=%d", removed, os.getpid())
    return removed


def cleanup_by_prefixes(
    prefixes: Sequence[str],
    *,
    ignore_errors: bool = True,
) -> int:
    """
    Delete registered temp paths whose directory name starts with any of
    ``prefixes``. Other owned paths stay registered (e.g. filtered BAM /
    haplotype assembly that must survive a search loop).

    Returns the number of paths successfully removed.
    """
    if not prefixes:
        return 0
    prefs = tuple(str(p) for p in prefixes)
    with _lock:
        victims = [p for p in _owned if p.name.startswith(prefs)]
        for p in victims:
            _owned.discard(p)

    removed = 0
    for p in victims:
        if _safe_remove(p, ignore_errors=ignore_errors):
            removed += 1
    if removed:
        logger.info(
            "Cleaned %d gatk_hc temp path(s) matching %s (pid=%d)",
            removed,
            prefs,
            os.getpid(),
        )
    return removed


def install_signal_handlers() -> None:
    """
    Best-effort cleanup on SIGINT/SIGTERM, then chain to the previous handler.

    Idempotent. Does not touch signals for other libraries beyond wrapping.
    """
    global _signals_installed
    if _signals_installed:
        return
    _signals_installed = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            previous = signal.getsignal(sig)
        except (ValueError, OSError):
            continue

        def _handler(signum, frame, _prev=previous, _sig=sig):  # noqa: ANN001
            try:
                cleanup_registered()
            except Exception:  # noqa: BLE001
                pass
            if callable(_prev) and _prev not in (signal.SIG_DFL, signal.SIG_IGN):
                _prev(signum, frame)
            elif _prev == signal.SIG_DFL:
                signal.signal(_sig, signal.SIG_DFL)
                os.kill(os.getpid(), _sig)

        try:
            signal.signal(sig, _handler)
        except (ValueError, OSError):
            # Not in main thread / unsupported — atexit still covers normal exit.
            pass


def _write_owner_marker(path: Path) -> None:
    try:
        (path / _OWNER_MARKER).write_text(str(os.getpid()), encoding="utf-8")
    except OSError:
        pass


def _owned_by_this_process(path: Path) -> bool:
    """Extra guard: marker PID must match this process when present."""
    marker = path / _OWNER_MARKER
    if not marker.is_file():
        # Still allow if registered in-memory by this process (legacy dirs).
        return True
    try:
        return int(marker.read_text(encoding="utf-8").strip()) == os.getpid()
    except (OSError, ValueError):
        return False


def _force_tree_writable(path: Path) -> None:
    """Best-effort chmod so docker/nobody artifacts under our dirs can be deleted."""
    if not path.is_dir():
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        return
    for root, dirs, files in os.walk(path, topdown=False):
        for name in files:
            try:
                os.chmod(Path(root) / name, 0o600)
            except OSError:
                pass
        for name in dirs:
            try:
                os.chmod(Path(root) / name, 0o700)
            except OSError:
                pass
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


def _safe_remove(path: Path, *, ignore_errors: bool) -> bool:
    try:
        if not path.exists():
            return False
        # Never delete outside our registered set / wrong owner.
        if not _owned_by_this_process(path):
            logger.warning("Skip cleanup of %s: owner marker is not this pid", path)
            return False
        _force_tree_writable(path)
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=ignore_errors)
        else:
            path.unlink(missing_ok=True)
        if path.exists():
            if ignore_errors:
                logger.warning("Temp path still present after cleanup: %s", path)
                return False
            raise OSError(f"failed to remove temp path: {path}")
        return True
    except OSError as exc:
        if ignore_errors:
            logger.debug("Could not remove temp path %s: %s", path, exc)
            return False
        raise


def _atexit_cleanup() -> None:
    cleanup_registered(ignore_errors=True)


atexit.register(_atexit_cleanup)
install_signal_handlers()
