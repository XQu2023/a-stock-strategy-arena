"""研究可信度层。

Historical Universe / Tradability Engine / Point-in-Time Guard 已接入
canonical 路径: StrategyBacktestService + BacktestEngine + MarketDataMatrix。
vectorbt BacktestService 与 panel independent-candidates 仍可能绕过本层。
"""
from __future__ import annotations

from app.research.audit import (
    CANONICAL_ENGINE,
    LEGACY_ENGINE,
    IntegrityBypass,
    list_integrity_bypasses,
)
from app.research.canonical import (
    apply_research_eligibility,
    finalize_canonical_market,
    use_raw_ohlcv,
)
from app.research.gate import (
    DataReadinessGate,
    DataReadinessReport,
    ResearchEligibility,
    SymbolDaySnapshot,
)
from app.research.pit import (
    CutoffNotSetError,
    DataView,
    FutureDataAccessError,
)
from app.research.provider import UniverseProvider, resolve_canonical_symbols
from app.research.tradability import (
    FillPolicy,
    MarketBar,
    TradabilityContext,
    TradabilityDecision,
    TradabilityEngine,
)
from app.research.universe import (
    HistoricalUniverse,
    InstrumentLifetime,
    InstrumentRecord,
    Membership,
    NameInterval,
    RiskWarningInterval,
    SurvivorshipBiasError,
)

__all__ = [
    "CANONICAL_ENGINE",
    "LEGACY_ENGINE",
    "CutoffNotSetError",
    "DataReadinessGate",
    "DataReadinessReport",
    "DataView",
    "FillPolicy",
    "FutureDataAccessError",
    "HistoricalUniverse",
    "InstrumentLifetime",
    "InstrumentRecord",
    "IntegrityBypass",
    "MarketBar",
    "Membership",
    "NameInterval",
    "ResearchEligibility",
    "RiskWarningInterval",
    "SurvivorshipBiasError",
    "SymbolDaySnapshot",
    "TradabilityContext",
    "TradabilityDecision",
    "TradabilityEngine",
    "UniverseProvider",
    "apply_research_eligibility",
    "finalize_canonical_market",
    "list_integrity_bypasses",
    "resolve_canonical_symbols",
    "use_raw_ohlcv",
]
