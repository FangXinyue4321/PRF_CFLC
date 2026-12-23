"""Compatibility alias for core.similarity; use the project launcher."""
import sys
from core import similarity as _implementation
sys.modules[__name__] = _implementation
