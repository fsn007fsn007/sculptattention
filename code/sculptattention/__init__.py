"""SculptAttention: training-free sparse prefill attention (geometric selection, stochastic expansion, structural linking)."""
from .attention import dense_attention, prefill, reset, sculpt_attend
from .config import ALL_PAGES, BN, MIN_ROWS, SCULPT, TAIL, __version__, check_config

__all__ = ["BN", "TAIL", "MIN_ROWS", "SCULPT", "ALL_PAGES", "check_config", "sculpt_attend", "prefill", "dense_attention", "reset",
           "__version__"]
