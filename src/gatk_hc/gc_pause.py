"""
Keep Python's cycle collector off the read lists.

A round holds ~2M ``pysam.AlignedSegment`` objects. They are container objects
to the collector, so every full collection walks all of them, and building the
list alone triggers several (measured: 2.8 s to load 2M reads, 0.85 s with the
collector paused). In a forked worker the same walk writes to every object
header and so copies the whole inherited heap page by page.

None of this changes what any code computes: reads hold no reference cycles,
and they are still freed by reference counting the moment they are dropped.
"""

from __future__ import annotations

import gc
import threading
from contextlib import contextmanager
from typing import Iterator

_lock = threading.Lock()
_depth = 0
_was_enabled = False


@contextmanager
def gc_paused() -> Iterator[None]:
    """
    Run a block that allocates many long-lived objects without collections.

    Nests and may be entered from several threads at once: the collector comes
    back on only when the last block exits, and only if it was on before.
    """
    global _depth, _was_enabled
    with _lock:
        if _depth == 0:
            _was_enabled = gc.isenabled()
            gc.disable()
        _depth += 1
    try:
        yield
    finally:
        with _lock:
            _depth -= 1
            if _depth == 0 and _was_enabled:
                gc.enable()


def freeze_long_lived() -> None:
    """
    Exempt everything allocated so far from later collections (``gc.freeze``).

    Call once a read list is loaded. Frozen objects are still freed normally
    when their last reference goes; :func:`unfreeze` hands them back.
    """
    gc.freeze()


def unfreeze() -> None:
    gc.unfreeze()
