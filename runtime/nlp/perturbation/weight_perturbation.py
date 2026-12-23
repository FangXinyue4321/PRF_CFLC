"""Compatibility alias for core.weight_perturbation; use the project launcher."""
import sys
from core import weight_perturbation as _implementation
sys.modules[__name__] = _implementation
