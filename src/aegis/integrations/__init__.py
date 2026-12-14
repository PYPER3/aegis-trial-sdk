"""Optional framework adapters for the AEGIS Trial SDK."""

from typing import TYPE_CHECKING

from .ddp import gather_events
from .pytorch import AegisStepObserver

if TYPE_CHECKING:
    from .transformers import AegisCallback

__all__ = ["AegisCallback", "AegisStepObserver", "gather_events"]


def __getattr__(name: str):
    if name == "AegisCallback":
        from .transformers import AegisCallback

        return AegisCallback
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
