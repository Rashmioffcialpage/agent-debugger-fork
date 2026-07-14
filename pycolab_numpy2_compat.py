"""Compatibility shim for running the (2023, unmaintained) pycolab library
against a modern numpy + Python 3.11.

Three separate breaks show up:

1. `ascii_art_to_uint8_nparray` builds its output via
   `np.vstack(np.fromstring(line, dtype=np.uint8) for line in art)`. numpy 2.x's
   `np.vstack` dispatcher requires a materialized list/tuple rather than a
   generator, raising `TypeError: arrays to stack must be passed as a
   "sequence" type`.
2. `ascii_art_to_game` does `int(row)` / `int(col)` where `row`/`col` are
   1-element numpy arrays returned by `np.where`. numpy 2.x removed implicit
   scalar conversion of non-0-d arrays entirely (even size-1 ones), raising
   `TypeError: only 0-dimensional arrays can be converted to Python scalars`.
3. `Palette.__getattr__` (used by `Engine`) calls `self._legal_characters`
   inside its own fallback lookup. `copy.deepcopy` (used by the debugger to
   snapshot environment state) constructs a bare instance via `cls.__new__`
   before `_legal_characters` is set, then probes it with
   `hasattr(y, '__setstate__')`. That probe hits `__getattr__`, which tries to
   read the not-yet-set `_legal_characters`, which hits `__getattr__` again --
   infinite recursion, surfacing as `RecursionError: maximum recursion depth
   exceeded`.

This module monkey-patches all three with equivalent, compatible
implementations. Import it before constructing any pycoworld environment
(e.g. before `agent_debugger.src.pycoworld.environment` builds a game).
"""
import inspect

import numpy as np
from pycolab import ascii_art
from pycolab import engine as pycolab_engine


def _ascii_art_to_uint8_nparray_fixed(art):
    error_text = (
        "the argument to ascii_art_to_uint8_nparray must be a list (or tuple) "
        "of strings containing the same number of strictly-ASCII characters."
    )
    try:
        rows = [np.frombuffer(line.encode("ascii"), dtype=np.uint8) for line in art]
        art = np.vstack(rows)
    except ValueError as e:
        raise ValueError(f"{error_text} (original error from numpy: {e})")
    except TypeError as e:
        raise TypeError(f"{error_text} (original error from numpy: {e})")
    if np.any(art > 127):
        raise ValueError(error_text)
    return art


ascii_art.ascii_art_to_uint8_nparray = _ascii_art_to_uint8_nparray_fixed

# `ascii_art_to_game` is too large to hand-duplicate faithfully (it has many
# closures over module-level names like `six`, `itertools`, `engine`,
# `Partial`). Instead, patch its source in place: replace the one line that
# does the unsafe scalar conversion, then re-exec it inside the original
# module's namespace so all those references still resolve correctly.
_original_source = inspect.getsource(ascii_art.ascii_art_to_game)
_patched_source = _original_source.replace(
    "row, col = (int(row), int(col)) if len(row) > 0 else (0, 0)",
    "row, col = (int(row.item()), int(col.item())) if len(row) > 0 else (0, 0)",
)
assert _patched_source != _original_source, (
    "ascii_art_to_game source did not match expected text to patch; pycolab "
    "may have changed its implementation."
)
exec(_patched_source, ascii_art.__dict__)  # noqa: S102


def _palette_getattr_fixed(self, name):
    # Dunder probes (e.g. copy.deepcopy's `hasattr(y, '__setstate__')` on a
    # bare, not-yet-initialized instance) and `_legal_characters` itself must
    # fail fast, or `_actual_lookup` recurses into this same method forever
    # trying to read the attribute it's already in the middle of resolving.
    if name.startswith("__") or name == "_legal_characters":
        raise AttributeError(name)
    return self._actual_lookup(name, AttributeError)


pycolab_engine.Palette.__getattr__ = _palette_getattr_fixed
