"""Compatibility alias for core.inference; use the project launcher."""
import sys
from core import inference as _implementation
sys.modules[__name__] = _implementation
