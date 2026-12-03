"""Configuration of SculptAttention v0.1.

One rule is used for every sparse layer. Positions are cut into pages of BN = 128 tokens; G = 32 pages form one segment.
The unit of work is one KV head x one 128-row query tile.

Components (see the README for the full description):
  header               the first segment (G pages) is read in full
  geometric selection  per earlier complete segment, the 128 * h keys with the largest Euclidean distance from the segment's
                       mean key (query-free), packed as h hot pages
  local window         pages from Lp = floor((t - W) / G) * G up to the diagonal page t
  stochastic expansion a seeded random fraction f of the units also read their top x (share of causal pages) pages by
                       query-page score
  structural linking   pages holding earlier occurrences of the tile's NG-grams that occur 1..RMAX times earlier
"""
from __future__ import annotations

__version__ = "0.1.0"
METHOD_VERSION = "0.1"

BN = 128          # tokens per page
TAIL = 2048       # the last TAIL prompt rows are always dense
MIN_ROWS = 4096   # prompts (or chunks) below this many rows are dense

SCULPT = dict(G=32, h=1, c=1, W=8, sal="euclid", x=0.06, f=0.5, sig="R", samp="none", NG=6, RMAX=4, XLINK=0.03)

# Check configuration: every page of every unit is read (must equal dense causal attention). Not a method setting.
ALL_PAGES = dict(G=32, h=1, c=1, W=8, sal="euclid", x=1.0, f=1.0, sig="ALL", samp="none", link=False)


def check_config(cfg: dict) -> dict:
    """Raise if cfg uses a setting this release does not implement."""
    if cfg.get("sal") != "euclid":
        raise ValueError("only sal='euclid' is implemented")
    if cfg.get("samp", "none") != "none":
        raise ValueError("only samp='none' is implemented")
    if cfg.get("sig") not in ("R", "ALL"):
        raise ValueError("sig must be 'R' (random units) or 'ALL' (every unit)")
    if cfg["c"] != 1:
        raise ValueError("c must be 1 (page layout: hot | sample | rest)")
    if (cfg["G"] - cfg["h"]) % cfg["c"] != 0:
        raise ValueError("(G - h) / c must be an integer")
    return cfg
