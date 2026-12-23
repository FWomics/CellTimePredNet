"""CTPD public workflow. Optional analysis backends are loaded when called."""

__version__ = "0.1.6"

from .data import prepare, split, fit_scvi, attach_times
from .workflow import train, infer, aggregate, evaluate
from . import tl, pl

__all__ = ["prepare", "split", "fit_scvi", "attach_times", "train", "infer", "aggregate", "evaluate", "tl", "pl"]
