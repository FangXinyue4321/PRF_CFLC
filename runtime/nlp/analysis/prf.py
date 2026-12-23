"""Compatibility alias for core.prf; use the project launcher."""
import sys
from core import prf as _implementation
sys.modules[__name__] = _implementation
