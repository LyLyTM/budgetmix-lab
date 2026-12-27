"""budgetmix-lab: exact budget-aware demonstration mixture allocation."""

from .core import *  # noqa: F401,F403
from . import core

__all__ = [name for name in dir(core) if not name.startswith("_")]
__version__ = "0.1.0"
