"""Temporarily replace only named sys.modules entries in unit tests."""
from contextlib import contextmanager
import sys

_MISSING = object()


@contextmanager
def patch_module_entries(replacements):
    """Preserve modules legitimately imported during a test.

    unittest.mock.patch.dict restores the entire mapping. For sys.modules,
    this can evict lazy-imported Torch/Dynamo/C10d modules even though the
    native dispatcher still contains their registered operators. Importing
    such a module again in a later test can raise duplicate-registration
    errors. Restore only entries this helper replaced, including None.
    """
    previous = {name: sys.modules.get(name, _MISSING) for name in replacements}
    sys.modules.update(replacements)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value
