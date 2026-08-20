"""Strategy-agnostic A-share position lifecycle. Simulation-clock only. No fills."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

from app.research.arena.delisting_accounting_spec import EXIT_REASON, STATES
from app.research.tradability import bar_is_halted

ACTIVE_TRADABLE = "ACTIVE_TRADABLE"
TEMPORARILY_UNTRADABLE = "TEMPORARILY_UNTRADABLE"
DELISTING_PROCESS_TRADABLE = "DELISTING_PROCESS_TRADABLE"
FINAL_EXCHANGE_EXIT = "FINAL_EXCHANGE_EXIT"
POST_DELIST_UNPRICED_ASSET = "POST_DELIST_UNPRICED_ASSET"
UNKNOWN_DATA_STATE = "UNKNOWN_DATA_STATE"

EXCHANGE_PRICEABLE = frozenset({
    ACTIVE_TRADABLE, TEMPORARILY_UNTRADABLE, DELISTING_PROCESS_TRADABLE,
})
RETRY_EXCHANGE_SELL = EXCHANGE_PRICEABLE
ABSORBING = frozenset({POST_DELIST_UNPRICED_ASSET})


def visible_delist_date(as_of: date, stored_delist: date | None) -> date | None:
    """Event timing only. Future delist_date is invisible before the clock date."""
    if stored_delist is None or as_of < stored_delist:
        return None
    return stored_delist


def finite_positive(value: object) -> bool:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return bool(number == number and number > 0)  # NaN-safe without numpy


@dataclass(frozen=True)
class LifecycleEvidence:
    as_of: date
    stored_delist_date: date | None
    has_valid_daily: bool
    halted: bool = False
    listed: bool = True
    delisting_process: bool = False
    limit_down: bool = False
    stk_limit_only: bool = False


def classify_lifecycle(evidence: LifecycleEvidence) -> str:
    """Fail closed. stk_limit alone never proves tradeability."""
    delist = visible_delist_date(evidence.as_of, evidence.stored_delist_date)
    if delist is not None and evidence.has_valid_daily:
        return UNKNOWN_DATA_STATE
    if delist is not None and not evidence.has_valid_daily:
        return FINAL_EXCHANGE_EXIT
    if evidence.stk_limit_only and not evidence.has_valid_daily:
        return TEMPORARILY_UNTRADABLE if evidence.listed else UNKNOWN_DATA_STATE
    if not evidence.listed and delist is None:
        return UNKNOWN_DATA_STATE
    if evidence.halted or evidence.limit_down or not evidence.has_valid_daily:
        return TEMPORARILY_UNTRADABLE
    if evidence.delisting_process:
        return DELISTING_PROCESS_TRADABLE
    return ACTIVE_TRADABLE


def settle_state(previous: str | None, classified: str) -> tuple[str, str | None]:
    """FINAL_EXCHANGE_EXIT is transient and settles to POST_DELIST_UNPRICED_ASSET."""
    if previous in ABSORBING:
        return POST_DELIST_UNPRICED_ASSET, None
    if classified == FINAL_EXCHANGE_EXIT:
        return POST_DELIST_UNPRICED_ASSET, EXIT_REASON
    if classified == UNKNOWN_DATA_STATE:
        return UNKNOWN_DATA_STATE, None
    if classified not in STATES:
        return UNKNOWN_DATA_STATE, None
    return classified, None


def should_retry_exchange_sell(state: str) -> bool:
    return state in RETRY_EXCHANGE_SELL


def is_exchange_priceable(state: str) -> bool:
    return state in EXCHANGE_PRICEABLE


def is_unpriced_residual(state: str) -> bool:
    return state == POST_DELIST_UNPRICED_ASSET


def evidence_from_bar(
    *,
    as_of: date,
    stored_delist_date: date | None,
    open_px: float,
    high: float,
    close_px: float,
    listed: bool,
    delisting_process: bool = False,
    limit_down: bool = False,
) -> LifecycleEvidence:
    has_valid_daily = finite_positive(open_px) or finite_positive(close_px)
    halted = bool(bar_is_halted(open_px, high))
    return LifecycleEvidence(
        as_of=as_of,
        stored_delist_date=stored_delist_date,
        has_valid_daily=has_valid_daily and not halted,
        halted=halted,
        listed=listed,
        delisting_process=delisting_process,
        limit_down=limit_down,
    )


def transition_record(
    *,
    symbol: str,
    as_of: date,
    shares: float,
    cost_basis: float,
    last_exchange_date: date | None,
    last_exchange_close: float | None,
    reason: str,
    entry_date: str | None = None,
) -> dict[str, Any]:
    return {
        "event": "lifecycle_transition",
        "symbol": symbol,
        "date": as_of.isoformat(),
        "entry_date": entry_date,
        "reason": reason,
        "state": POST_DELIST_UNPRICED_ASSET,
        "shares": float(shares),
        "cost_basis": float(cost_basis),
        "last_exchange_date": None if last_exchange_date is None else last_exchange_date.isoformat(),
        "last_exchange_close": last_exchange_close,
        "cash_delta": 0.0,
        "realized_pnl": None,
        "fictitious_sell": False,
        "recovery_value": "RECOVERY_VALUE_UNKNOWN",
        "liquidatable_value": None,
    }
