"""Compatibility alias for core.convergence; use the project launcher."""
import sys
from core import convergence as _implementation
sys.modules[__name__] = _implementation
