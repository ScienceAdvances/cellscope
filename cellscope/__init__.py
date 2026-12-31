"""Single-cell expression and cell-state analysis on native scverse objects."""

__version__ = "1.5.0.dev0"

from . import _logging, io, pl, pp, tl
from ._logging import settings as settings

__all__ = ["io", "pl", "pp", "tl"]

_logging.show_banner(__version__)
for _name in __all__:
    _logging.instrument_namespace(globals()[_name], _name)
del _name
_logging.debug("READY cellscope | io / pp / tl / pl")
