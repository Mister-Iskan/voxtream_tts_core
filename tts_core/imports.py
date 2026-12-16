from importlib import import_module
from types import ModuleType


def import_optional(name: str, *, allow_missing: str, package: str | None = None) -> ModuleType | None:
    """Import a module, allowing only the named dependency to be absent."""
    try:
        return import_module(name, package=package)
    except ModuleNotFoundError as error:
        if error.name != allow_missing:
            raise
        return None
