"""Stage C FULL tradability reference. Audit tool only — not a production path.

Does not call or change TradabilityEngine, Gate, strategy, or canonical_limit_prices.
PRICE comparator (canonical_side_allowed) remains a separate step.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from typing import Any, Literal

import numpy as np

from app.price_limits import limit_depends_on_risk_warning
from app.research.tradability import MarketBar, bar_is_halted
from app.research.tushare.execution_canonical import SENTINEL_UP, canonical_side_allowed
from app.research.tushare.limits import (
    canonical_limit_prices,
    interpret_limit_pair,
    parse_limit_price,
)

Side = Literal["buy", "sell"]

ALLOWED_REASON = "allowed"
REFERENCE_REASONS = frozenset({
    "not_listed", "delisted", "unknown_listing_metadata",
    "ineligible", "unknown_st_status",
    "missing_bar", "unknown_volume", "no_volume", "suspended",
    "unknown_limit", "unknown_previous_close", "invalid_price",
    "buy_limit_up", "sell_limit_down",
    ALLOWED_REASON,
})


def _finite_positive(value: object) -> bool:
    parsed = parse_limit_price(value)
    return parsed is not None


@dataclass(frozen=True)
class FullTradabilityDecision:
    allowed: bool
    reason: str
    eligibility: bool | None
    limit_source: str
    up_limit: float | None
    down_limit: float | None
    st_status: str
    bar_status: str
    side: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def semantic_bucket(reason: str) -> str:
    """Map engine or reference reason strings onto comparable semantics."""
    text = str(reason or "").strip()
    if text in {"", "tradable", "allowed", "tradable_unbounded_canonical"}:
        return ALLOWED_REASON
    if text in {"not_listed", "not_yet_listed"}:
        return "not_listed"
    if text == "delisted":
        return "delisted"
    if text in {"unknown_listing_metadata", "not_in_universe"}:
        return "unknown_listing_metadata"
    if text == "ineligible":
        return "ineligible"
    if text == "unknown_st_status":
        return "unknown_st_status"
    if text.endswith("_no_bar") or text == "missing_bar":
        return "missing_bar"
    if text.endswith("_unknown_volume") or text == "unknown_volume":
        return "unknown_volume"
    if text.endswith("_no_volume") or text == "no_volume":
        return "no_volume"
    if text.endswith("_suspended") or text == "suspended":
        return "suspended"
    if text.endswith("_unknown_previous_close") or text == "unknown_previous_close":
        return "unknown_previous_close"
    if text == "unknown_limit":
        return "unknown_limit"
    if text.endswith("_invalid_price") or text == "invalid_price":
        return "invalid_price"
    if text.endswith("_limit_up") or text == "buy_limit_up":
        return "buy_limit_up"
    if text.endswith("_limit_down") or text == "sell_limit_down":
        return "sell_limit_down"
    return text or "unknown"


def reasons_semantically_equal(left: str, right: str) -> bool:
    return semantic_bucket(left) == semantic_bucket(right)


def _lifecycle_reason(
    *,
    trade_date: date,
    list_date: date | None,
    delist_date: date | None,
    list_date_known: bool = True,
    delist_date_known: bool = True,
) -> str | None:
    if not list_date_known or list_date is None:
        return "unknown_listing_metadata"
    if trade_date < list_date:
        return "not_listed"
    if delist_date_known and delist_date is not None and trade_date >= delist_date:
        return "delisted"
    if not delist_date_known:
        return "unknown_listing_metadata"
    return None


def _bar_status(bar: MarketBar) -> str:
    prices = (bar.trade_open(), bar.trade_high(), bar.trade_low(), bar.trade_close())
    if not any(_finite_positive(value) for value in prices):
        return "missing_bar"
    if bar.volume is None:
        return "unknown_volume"
    try:
        volume = float(bar.volume)
    except (TypeError, ValueError):
        return "unknown_volume"
    if not np.isfinite(volume):
        return "unknown_volume"
    if volume <= 0:
        return "no_volume"
    halt_open = bar.raw_open if bar.raw_open is not None else bar.open
    halt_high = bar.raw_high if bar.raw_high is not None else bar.high
    if bar_is_halted(halt_open, halt_high):
        return "halted"
    return "ok"


def _blocked(
    reason: str,
    *,
    side: Side,
    eligibility: bool | None,
    st_status: str,
    bar_status: str,
    limit_source: str = "unused",
    up_limit: float | None = None,
    down_limit: float | None = None,
) -> FullTradabilityDecision:
    return FullTradabilityDecision(
        allowed=False,
        reason=reason,
        eligibility=eligibility,
        limit_source=limit_source,
        up_limit=up_limit,
        down_limit=down_limit,
        st_status=st_status,
        bar_status=bar_status,
        side=side,
    )


def full_tradability_side(
    *,
    symbol: str,
    trade_date: date,
    side: Side,
    bar: MarketBar,
    fill: float | None,
    list_date: date | None,
    delist_date: date | None,
    eligible: bool | None,
    st_status: str,
    actual_up: object,
    actual_down: object,
    pre_close: float | None,
    list_date_known: bool = True,
    delist_date_known: bool = True,
    asset_type: str = "stock",
) -> FullTradabilityDecision:
    """Independent full-tradability reference. Does not call TradabilityEngine."""
    status = str(st_status or "unknown")
    bar_status = _bar_status(bar)

    life = _lifecycle_reason(
        trade_date=trade_date,
        list_date=list_date,
        delist_date=delist_date,
        list_date_known=list_date_known,
        delist_date_known=delist_date_known,
    )
    if life is not None:
        return _blocked(life, side=side, eligibility=eligible, st_status=status, bar_status=bar_status)

    if eligible is False:
        return _blocked("ineligible", side=side, eligibility=eligible, st_status=status, bar_status=bar_status)

    if (
        asset_type != "etf"
        and status == "unknown"
        and limit_depends_on_risk_warning(symbol, trade_date)
    ):
        return _blocked(
            "unknown_st_status", side=side, eligibility=eligible, st_status=status, bar_status=bar_status,
        )

    if bar_status == "missing_bar":
        return _blocked("missing_bar", side=side, eligibility=eligible, st_status=status, bar_status=bar_status)
    if bar_status == "unknown_volume":
        return _blocked("unknown_volume", side=side, eligibility=eligible, st_status=status, bar_status=bar_status)
    if bar_status == "no_volume":
        return _blocked("no_volume", side=side, eligibility=eligible, st_status=status, bar_status=bar_status)
    if bar_status == "halted":
        return _blocked("suspended", side=side, eligibility=eligible, st_status=status, bar_status=bar_status)

    pair = interpret_limit_pair(actual_up, actual_down)
    if pair.is_sentinel:
        up_limit, down_limit, source = pair.up, pair.down, pair.source
    else:
        stk_up = parse_limit_price(actual_up)
        stk_down = parse_limit_price(actual_down)
        close_ref = parse_limit_price(pre_close)
        if close_ref is None:
            close_ref = parse_limit_price(bar.limit_reference())
        up_limit, down_limit, source = canonical_limit_prices(
            actual_up=stk_up,
            actual_down=stk_down,
            symbol=symbol,
            trade_date=trade_date,
            st_status=status,
            pre_close=close_ref,
        )
        if source == "unknown" or not _finite_positive(up_limit) or not _finite_positive(down_limit):
            if (stk_up is None or stk_down is None) and not _finite_positive(close_ref):
                return _blocked(
                    "unknown_previous_close",
                    side=side, eligibility=eligible, st_status=status, bar_status=bar_status,
                    limit_source=source, up_limit=up_limit, down_limit=down_limit,
                )
            return _blocked(
                "unknown_limit",
                side=side, eligibility=eligible, st_status=status, bar_status=bar_status,
                limit_source=source, up_limit=up_limit, down_limit=down_limit,
            )

    unbounded = pair.is_sentinel or (up_limit is not None and up_limit >= SENTINEL_UP)
    limit_price = up_limit if side == "buy" else down_limit
    price_ok, price_reason = canonical_side_allowed(
        bar=bar, fill=fill, limit_price=limit_price, side=side, unbounded=unbounded,
    )
    if not price_ok:
        reason = "invalid_price" if "invalid_price" in price_reason else price_reason
        if price_reason in {"canonical_missing"}:
            reason = "unknown_limit"
        return _blocked(
            reason,
            side=side, eligibility=eligible, st_status=status, bar_status=bar_status,
            limit_source=source, up_limit=up_limit, down_limit=down_limit,
        )
    return FullTradabilityDecision(
        allowed=True,
        reason=ALLOWED_REASON,
        eligibility=eligible,
        limit_source=source,
        up_limit=up_limit,
        down_limit=down_limit,
        st_status=status,
        bar_status=bar_status,
        side=side,
    )


def classify_allowed_divergence(
    *,
    engine_allowed: bool,
    reference_allowed: bool,
    engine_reason: str,
    reference_reason: str,
    before_listing: bool,
) -> str | None:
    if engine_allowed == reference_allowed:
        if reasons_semantically_equal(engine_reason, reference_reason):
            return None
        return "SEMANTIC_REASON_ONLY"
    if before_listing and reference_reason == "not_listed" and not engine_allowed:
        return "SEMANTIC_REASON_ONLY"
    engine_sem = semantic_bucket(engine_reason)
    ref_sem = semantic_bucket(reference_reason)
    if {engine_sem, ref_sem} <= {"unknown_previous_close", "unknown_limit", ALLOWED_REASON, "buy_limit_up", "sell_limit_down"}:
        return "DATA_AMBIGUITY"
    if engine_sem == "suspended" and ref_sem in {ALLOWED_REASON, "buy_limit_up", "sell_limit_down", "no_volume"}:
        return "DATA_AMBIGUITY"
    if ref_sem in {"not_listed", "ineligible", "unknown_st_status"} and engine_allowed:
        return "ENGINE_BUG"
    if engine_allowed != reference_allowed:
        return "DATA_AMBIGUITY"
    return "UNKNOWN"
