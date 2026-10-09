"""Production runtime path binding. No research-rule changes."""

from __future__ import annotations

import os
from pathlib import Path

RUNTIME_DEFAULT = Path.home() / "duji-runtime"
WEBSITE_DEFAULT = Path.home() / "duji-website"
CENSUS_DEFAULT = Path.home() / "duji-census"


def research_runtime() -> Path:
    raw = os.environ.get("DUJI_RESEARCH_RUNTIME") or os.environ.get("RESEARCH_RUNTIME")
    if raw:
        return Path(raw).expanduser().resolve()
    here = Path(__file__).resolve()
    # backend/app/research/duji_runtime_roots_v1.py -> repo root
    return here.parents[3]


def website_runtime() -> Path:
    raw = os.environ.get("DUJI_WEBSITE_REPO")
    if raw:
        return Path(raw).expanduser().resolve()
    return WEBSITE_DEFAULT


def census_runtime() -> Path:
    raw = os.environ.get("CENSUS_ROOT") or os.environ.get("DUJI_CENSUS_ROOT")
    if raw:
        return Path(raw).expanduser().resolve()
    return CENSUS_DEFAULT


def tushare_raw(runtime: Path | None = None) -> Path:
    raw = os.environ.get("DUJI_TUSHARE_CACHE_RAW")
    if raw:
        return Path(raw).expanduser().resolve()
    return (runtime or research_runtime()) / "data/research/tushare/raw"


def apply_runtime_roots() -> dict[str, str]:
    """Rebind imported path constants away from Desktop. Call before daily imports."""
    runtime = research_runtime()
    website = website_runtime()
    census = census_runtime()
    cache = tushare_raw(runtime)
    os.environ.setdefault("DUJI_RESEARCH_RUNTIME", str(runtime))
    os.environ.setdefault("DUJI_WEBSITE_REPO", str(website))
    os.environ.setdefault("CENSUS_ROOT", str(census))
    os.environ.setdefault("DUJI_TUSHARE_CACHE_RAW", str(cache))

    from app.research.double_stock_continuous_discovery_v1 import constants as discovery
    from app.research.duji_a20_a40_forward_live_v1 import constants as a20

    discovery.CACHE_RAW = cache
    discovery.CENSUS_ROOT = census
    discovery.BSE_LISTING = (
        census / "research/double_stock/census_v1/audits/bse_listing_date_authority.csv"
    )
    a20.DEFAULT_CENSUS_ROOT = census
    return {
        "research_runtime": str(runtime),
        "website_runtime": str(website),
        "census_runtime": str(census),
        "tushare_raw": str(cache),
    }
