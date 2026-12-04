# _warnings.py

import contextlib
import contextvars
import os
import warnings

_PKG_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep

# Pending (message, category) pairs while `_deferred_warnings` is active
_PENDING = contextvars.ContextVar("_PENDING", default=None)


def _warn(message, category=UserWarning):
    """
    Issue a warning attributed to the first frame outside catella.

    A fixed `stacklevel` is wrong when the same code is reached through
    call paths of different depths (e.g. `catella.estimate_llink` and
    `SimManager.estimate_llink`), so frames inside the package are
    skipped instead. Inside `_deferred_warnings`, the warning is
    collected instead of issued.
    """
    pending = _PENDING.get()
    if pending is not None:
        pending.append((message, category))
        return
    warnings.warn(message, category, skip_file_prefixes=(_PKG_DIR,))


@contextlib.contextmanager
def _deferred_warnings():
    """
    Collect the warnings `_warn` issues in this context, in order.

    Used in worker threads, whose first frame outside catella is the
    thread pool; the caller re-issues the collected warnings with
    `_warn` from its own thread.

    Yields
    ------
    list of (str, type)
        The collected `(message, category)` pairs.
    """
    pending = []
    token = _PENDING.set(pending)
    try:
        yield pending
    finally:
        _PENDING.reset(token)
