"""UsuiTrack: a memory-efficient matrix optimizer with moving subspace tracking."""

from importlib.metadata import PackageNotFoundError, version

from .molegrad import GroupedLinear, Molegrad, StackedLinear
from .optimizer import UsuiTrack
from .stochastic import StochasticAdamW, copy_stochastic_

try:
    __version__ = version("usuitrack")
except PackageNotFoundError:
    __version__ = "0.0.0"

__all__ = ["__version__", "UsuiTrack", "Molegrad", "StackedLinear", "GroupedLinear", "StochasticAdamW", "copy_stochastic_"]
