"""Strategy-agnostic portfolio accounting for delisting lifecycle states."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from app.research.arena.position_lifecycle import (
    DELISTING_PROCESS_TRADABLE,
    TEMPORARILY_UNTRADABLE,
    UNKNOWN_DATA_STATE,
    is_exchange_priceable,
    is_unpriced_residual,
)

RECOVERY_UNKNOWN = "RECOVERY_VALUE_UNKNOWN"


@dataclass(frozen=True)
class PositionView:
    shares: float
    last_mark: float
    cost_basis: float
    state: str
    last_exchange_close: float | None = None


@dataclass(frozen=True)
class AccountSnapshot:
    cash: float
    tradable_mark_value: float
    temporary_untradable_mark_value: float
    delisting_process_mark_value: float
    unpriced_residual_last_mark: float
    unknown_lifecycle_last_mark: float
    tradable_nav: float
    reference_nav: float
    liquidatable_value_known: bool
    recovery_value_unknown_count: int
    tradable_exposure: float
    unpriced_asset_count: int
    tradable_position_count: int
    sizing_equity: float
    negative_cash: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "cash": self.cash,
            "tradable_mark_value": self.tradable_mark_value,
            "temporary_untradable_mark_value": self.temporary_untradable_mark_value,
            "delisting_process_mark_value": self.delisting_process_mark_value,
            "unpriced_residual_last_mark": self.unpriced_residual_last_mark,
            "unknown_lifecycle_last_mark": self.unknown_lifecycle_last_mark,
            "tradable_nav": self.tradable_nav,
            "reference_nav": self.reference_nav,
            "liquidatable_value_known": self.liquidatable_value_known,
            "liquidatable_nav": None,
            "recovery_value_unknown_count": self.recovery_value_unknown_count,
            "tradable_exposure": self.tradable_exposure,
            "unpriced_asset_count": self.unpriced_asset_count,
            "tradable_position_count": self.tradable_position_count,
            "sizing_equity": self.sizing_equity,
            "negative_cash": self.negative_cash,
            "nav_is_reference_only": True,
        }


def _mark_value(pos: PositionView) -> float:
    px = pos.last_exchange_close if pos.last_exchange_close is not None else pos.last_mark
    try:
        price = float(px)
        shares = float(pos.shares)
    except (TypeError, ValueError):
        return 0.0
    if price != price or price <= 0 or shares <= 0:
        return 0.0
    return shares * price


def decompose_account(cash: float, positions: Iterable[PositionView]) -> AccountSnapshot:
    tradable = 0.0
    temporary = 0.0
    delisting = 0.0
    residual = 0.0
    unknown = 0.0
    unpriced_n = 0
    tradable_n = 0
    recovery_n = 0
    for pos in positions:
        value = _mark_value(pos)
        if is_unpriced_residual(pos.state):
            residual += value
            unpriced_n += 1
            recovery_n += 1
            continue
        if pos.state == UNKNOWN_DATA_STATE:
            unknown += value
            recovery_n += 1
            continue
        if is_exchange_priceable(pos.state):
            tradable_n += 1
            if pos.state == TEMPORARILY_UNTRADABLE:
                temporary += value
            elif pos.state == DELISTING_PROCESS_TRADABLE:
                delisting += value
            else:
                tradable += value
            continue
        unknown += value
        recovery_n += 1
    exchangeable = tradable + temporary + delisting
    cash_f = float(cash)
    tradable_nav = cash_f + exchangeable
    reference_nav = tradable_nav + residual + unknown
    exposure = 0.0 if tradable_nav <= 0 else exchangeable / tradable_nav
    return AccountSnapshot(
        cash=cash_f,
        tradable_mark_value=tradable,
        temporary_untradable_mark_value=temporary,
        delisting_process_mark_value=delisting,
        unpriced_residual_last_mark=residual,
        unknown_lifecycle_last_mark=unknown,
        tradable_nav=tradable_nav,
        reference_nav=reference_nav,
        liquidatable_value_known=not (unpriced_n or unknown),
        recovery_value_unknown_count=recovery_n,
        tradable_exposure=exposure,
        unpriced_asset_count=unpriced_n,
        tradable_position_count=tradable_n,
        sizing_equity=tradable_nav,
        negative_cash=cash_f < -1e-9,
    )


def assert_invariants(snap: AccountSnapshot, *, max_exposure: float = 1.0) -> list[str]:
    errors: list[str] = []
    if snap.cash < -1e-9:
        errors.append("cash < 0")
    if snap.tradable_exposure > max_exposure + 1e-9:
        errors.append("tradable exposure > 100%")
    expected = snap.tradable_nav + snap.unpriced_residual_last_mark + snap.unknown_lifecycle_last_mark
    if abs(snap.reference_nav - expected) > 1e-6:
        errors.append("reference_nav identity broken")
    if abs(snap.sizing_equity - snap.tradable_nav) > 1e-9:
        errors.append("sizing equity is not TRADABLE_NAV")
    if snap.unpriced_residual_last_mark < -1e-9:
        errors.append("residual mark negative")
    return errors


def mdd_reporting_semantics() -> dict[str, str]:
    return {
        "single_economic_mdd": "not claimed",
        "tradable_nav_mdd": "cash + exchange-priceable holdings",
        "reference_last_mark_mdd": "tradable_nav + last-exchange residual marks",
        "unpriced_residual_reference": "reported separately",
        "zero_value_stress": "not primary and not this phase",
        "liquidatable_nav": "UNKNOWN when residual recovery is unknown",
    }
