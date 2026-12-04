"""
Abort the process if it touches a round's answer files.

``install()`` makes any attempt to open ``truth.vcf*`` or ``mutations.vcf*``
raise ``LeakError``: Python-level ``open``, pysam readers, and paths handed to
a child process. The parameter search runs with it installed, so a search that
finishes has not read either file.

``active()`` is the same guard for one block of code, for a process that
scores its own output against the truth afterwards (``new_test.py``).
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager

_FORBIDDEN_PREFIXES = ("truth.vcf", "mutations.vcf")
_installed = False
_active = False


class LeakError(RuntimeError):
    pass


def is_forbidden(path) -> bool:
    try:
        name = os.path.basename(os.fsdecode(path))
    except (TypeError, ValueError):
        return False
    return name.startswith(_FORBIDDEN_PREFIXES)


def _check(path) -> None:
    if _active and is_forbidden(path):
        raise LeakError(f"leak guard: refused to open {os.fsdecode(path)!r}")


def _audit(event: str, args) -> None:
    if event == "open":
        if args and isinstance(args[0], (str, bytes, os.PathLike)):
            _check(args[0])
    elif event == "subprocess.Popen":
        for arg in (args[1] or ()) if len(args) > 1 else ():
            if isinstance(arg, (str, bytes, os.PathLike)):
                _check(arg)


def install() -> None:
    """Guard the rest of the process. Idempotent."""
    global _active
    _hook()
    _active = True


@contextmanager
def active():
    """Guard the enclosed block only."""
    global _active
    _hook()
    previous, _active = _active, True
    try:
        yield
    finally:
        _active = previous


def _hook() -> None:
    global _installed
    if _installed:
        return
    _installed = True
    sys.addaudithook(_audit)

    # htslib opens files itself, below the audit hook, so guard pysam's readers too.
    import pysam

    def _guarded(cls):
        class Guarded(cls):  # type: ignore[misc, valid-type]
            def __new__(klass, filename=None, *args, **kwargs):
                if filename is not None:
                    _check(filename)
                return super().__new__(klass, filename, *args, **kwargs)

        Guarded.__name__ = cls.__name__
        Guarded.__qualname__ = cls.__qualname__
        return Guarded

    for name in ("VariantFile", "TabixFile", "AlignmentFile", "FastaFile"):
        setattr(pysam, name, _guarded(getattr(pysam, name)))
