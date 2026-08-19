"""统一可交易性判断。

原则:真实世界当天无法成交、回测不得产生虚构成交。涨跌停幅度复用
`app.price_limits`、不平行实现第二套板块规则。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

import numpy as np

from app.price_limits import limit_depends_on_risk_warning, price_limit_pct
from app.research.tushare.limits import canonical_limit_prices, interpret_limit_pair
from app.research.universe import HistoricalUniverse, InstrumentRecord

AssetType = Literal["stock", "etf"]
FillPolicy = Literal["conservative", "permissive"]

# A-share quoted prices are 0.01 yuan (1 fen). Limit equality uses integer fen,
# not a binary epsilon. Do not use this helper for ratios, returns, or volume.
_FEN_QUANT = Decimal("0.01")


def _valid_price(value: float | None) -> bool:
    if value is None:
        return False
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return number > 0 and np.isfinite(number)


def bar_is_halted(open_, high) -> bool | np.ndarray:
    """Exchange halt tape: open=high=0. Vectorized when given arrays."""
    if np.ndim(open_) or np.ndim(high):
        open_arr = np.asarray(open_, dtype=np.float64)
        high_arr = np.asarray(high, dtype=np.float64)
        return (open_arr == 0.0) & (high_arr == 0.0)
    try:
        return float(open_) == 0.0 and float(high) == 0.0
    except (TypeError, ValueError):
        return False


def integrity_tradable_matrix(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
) -> np.ndarray:
    valid = (
        (np.isfinite(open_) & (open_ > 0))
        | (np.isfinite(high) & (high > 0))
        | (np.isfinite(low) & (low > 0))
        | (np.isfinite(close) & (close > 0))
    )
    volume_ok = np.isfinite(volume) & (volume > 0)
    halted = bar_is_halted(open_, high)
    return (valid & volume_ok & ~halted).astype(np.uint8)


def execution_reason(decision: TradabilityDecision, *, side: Literal["buy", "sell"]) -> str:
    """Map research reasons onto BacktestEngine execution_stats keys."""
    reason = decision.reason
    if reason in {
        "buy_limit_up", "sell_limit_down", "buy_invalid_price", "sell_invalid_price",
        "unknown_st_status", "ineligible", "unknown_limit",
    }:
        return reason
    if side == "buy":
        return "buy_suspended"
    return "sell_suspended"


@dataclass(frozen=True)
class MarketBar:
    open: float | None = None
    high: float | None = None
    low: float | None = None
    close: float | None = None
    volume: float | None = None
    amount: float | None = None
    previous_close: float | None = None
    raw_open: float | None = None
    raw_high: float | None = None
    raw_low: float | None = None
    raw_close: float | None = None

    def trade_open(self) -> float | None:
        return self.raw_open if _valid_price(self.raw_open) else self.open

    def trade_high(self) -> float | None:
        return self.raw_high if _valid_price(self.raw_high) else self.high

    def trade_low(self) -> float | None:
        return self.raw_low if _valid_price(self.raw_low) else self.low

    def trade_close(self) -> float | None:
        return self.raw_close if _valid_price(self.raw_close) else self.close

    def limit_reference(self) -> float | None:
        if _valid_price(self.previous_close):
            return self.previous_close
        return None


@dataclass(frozen=True)
class TradabilityContext:
    bar: MarketBar
    asset_type: AssetType = "stock"
    instrument: InstrumentRecord | None = None
    fill_price: float | None = None
    held_since: date | None = None
    # Canonical historical limits. None means legacy derived fallback.
    limit_up: float | None = None
    limit_down: float | None = None
    limit_source: str = "unknown"
    # Research eligibility. None = do not consult Gate (legacy production).
    # False = fail closed before any price is applied.
    eligible: bool | None = None


@dataclass(frozen=True)
class TradabilityDecision:
    allowed: bool
    reason: str
    limit_pct: float | None = None
    limit_price: float | None = None
    st_status: str = "not_applicable"
    limit_source: str = "unknown"
    limit_up: float | None = None
    limit_down: float | None = None


class TradabilityEngine:
    """can_buy / can_sell。卖出失败时调用方必须保留持仓、本引擎不删除仓位。"""

    def __init__(
        self,
        universe: HistoricalUniverse | None = None,
        *,
        t_plus_one: bool = True,
        fill_policy: FillPolicy = "conservative",
    ) -> None:
        self.universe = universe
        self.t_plus_one = t_plus_one
        self.fill_policy = fill_policy

    def can_buy(
        self,
        symbol: str,
        trade_date: date,
        context: TradabilityContext,
    ) -> TradabilityDecision:
        blocked = self._common_blocks(symbol, trade_date, context, side="buy")
        if blocked is not None:
            return blocked
        return self._limit_decision(symbol, trade_date, context, side="buy")

    def can_sell(
        self,
        symbol: str,
        trade_date: date,
        context: TradabilityContext,
    ) -> TradabilityDecision:
        if self.t_plus_one and context.held_since is not None and trade_date <= context.held_since:
            return TradabilityDecision(False, "t_plus_1")
        blocked = self._common_blocks(symbol, trade_date, context, side="sell")
        if blocked is not None:
            return blocked
        return self._limit_decision(symbol, trade_date, context, side="sell")

    def _common_blocks(
        self,
        symbol: str,
        trade_date: date,
        context: TradabilityContext,
        *,
        side: Literal["buy", "sell"],
    ) -> TradabilityDecision | None:
        universe_block = self._universe_block(symbol, trade_date)
        if universe_block is not None:
            return universe_block
        return self._bar_block(context.bar, side=side)

    def _universe_block(
        self,
        symbol: str,
        trade_date: date,
    ) -> TradabilityDecision | None:
        if self.universe is None:
            return None
        membership = self.universe.membership(symbol, trade_date)
        if membership.included:
            return None
        reason = membership.reason
        if reason == "not_yet_listed":
            return TradabilityDecision(False, "not_listed")
        if reason == "delisted":
            return TradabilityDecision(False, "delisted")
        if reason in {"unknown_list_date", "unknown_delist_date"}:
            return TradabilityDecision(False, "unknown_listing_metadata")
        return TradabilityDecision(False, "not_in_universe")

    def _bar_block(
        self,
        bar: MarketBar,
        *,
        side: Literal["buy", "sell"],
    ) -> TradabilityDecision | None:
        prefix = "buy" if side == "buy" else "sell"
        open_ = bar.trade_open()
        high = bar.trade_high()
        low = bar.trade_low()
        close = bar.trade_close()
        prices = (open_, high, low, close)
        if not any(_valid_price(value) for value in prices):
            return TradabilityDecision(False, f"{prefix}_no_bar")
        if bar.volume is None:
            return TradabilityDecision(False, f"{prefix}_unknown_volume")
        try:
            volume = float(bar.volume)
        except (TypeError, ValueError):
            return TradabilityDecision(False, f"{prefix}_unknown_volume")
        if not np.isfinite(volume) or volume <= 0:
            return TradabilityDecision(False, f"{prefix}_no_volume")
        halt_open = bar.raw_open if bar.raw_open is not None else bar.open
        halt_high = bar.raw_high if bar.raw_high is not None else bar.high
        if bar_is_halted(halt_open, halt_high):
            return TradabilityDecision(False, f"{prefix}_suspended")
        return None

    def _limit_decision(
        self,
        symbol: str,
        trade_date: date,
        context: TradabilityContext,
        *,
        side: Literal["buy", "sell"],
    ) -> TradabilityDecision:
        prefix = "buy" if side == "buy" else "sell"
        instrument = context.instrument
        if instrument is None and self.universe is not None:
            instrument = self.universe.get(symbol, trade_date)
        st_status, is_risk_warning = _risk_warning_for_limits(
            context.asset_type, instrument,
        )
        if context.eligible is False:
            return TradabilityDecision(
                False, "ineligible", st_status=st_status, limit_source="unused",
            )
        # Eligibility / UNKNOWN ST is a separate fact from canonical prices.
        # Valid same-day actuals must not bypass fail-closed unknown ST.
        if (
            context.asset_type != "etf"
            and st_status == "unknown"
            and limit_depends_on_risk_warning(symbol, trade_date)
            and (self.universe is not None or instrument is not None)
        ):
            return TradabilityDecision(
                False, "unknown_st_status", st_status=st_status, limit_source="unused",
            )
        previous = context.bar.limit_reference()
        pair = interpret_limit_pair(context.limit_up, context.limit_down)
        if pair.is_sentinel:
            actual_up, actual_down = pair.up, pair.down
        else:
            actual_up = context.limit_up if _valid_price(context.limit_up) else None
            actual_down = context.limit_down if _valid_price(context.limit_down) else None
        # Legacy production has no universe ST metadata. Keep derived fallback
        # with is_risk_warning=False (same as pre-Architecture A).
        price_st = st_status
        if (
            st_status == "unknown"
            and self.universe is None
            and instrument is None
        ):
            price_st = "normal"
        if pair.is_sentinel:
            up_limit, down_limit, source = pair.up, pair.down, pair.source
        else:
            up_limit, down_limit, source = canonical_limit_prices(
                actual_up=actual_up,
                actual_down=actual_down,
                symbol=symbol,
                trade_date=trade_date,
                st_status=price_st,
                pre_close=previous,
            )
        limits_ok = _valid_price(up_limit) and (
            pair.is_sentinel or _valid_price(down_limit)
        )
        if source == "unknown" or not limits_ok:
            if (
                not pair.is_sentinel
                and (actual_up is None or actual_down is None)
                and not _valid_price(previous)
            ):
                return TradabilityDecision(
                    False, f"{prefix}_unknown_previous_close", st_status=st_status,
                    limit_source=source,
                )
            return TradabilityDecision(
                False, "unknown_limit", st_status=st_status, limit_source=source,
            )
        up = side == "buy"
        if pair.is_sentinel and (
            (up and pair.buy_upper_absent) or ((not up) and pair.sell_lower_absent)
        ):
            fill = context.fill_price
            if fill is None:
                fill = context.bar.trade_close()
            if not _valid_price(fill):
                return TradabilityDecision(
                    False,
                    f"{prefix}_invalid_price",
                    st_status=st_status,
                    limit_source=source,
                    limit_up=up_limit,
                    limit_down=down_limit,
                )
            return TradabilityDecision(
                True,
                "tradable",
                st_status=st_status,
                limit_source=source,
                limit_up=up_limit,
                limit_down=down_limit,
            )
        limit_price = float(up_limit if up else down_limit)
        limit_pct = None
        if source == "rule_fallback":
            limit_pct = price_limit_pct(
                symbol, trade_date, is_risk_warning=is_risk_warning,
            )
        fill = context.fill_price
        if fill is None:
            fill = context.bar.trade_close()
        if not _valid_price(fill):
            return TradabilityDecision(
                False,
                f"{prefix}_invalid_price",
                limit_pct=limit_pct,
                limit_price=limit_price,
                st_status=st_status,
                limit_source=source,
                limit_up=up_limit,
                limit_down=down_limit,
            )
        at_limit = _at_limit(float(fill), limit_price, up=up)
        one_word = _is_one_price_limit(context.bar, limit_price, up=up)
        if one_word or (at_limit and self.fill_policy == "conservative"):
            reason = f"{prefix}_limit_up" if up else f"{prefix}_limit_down"
            return TradabilityDecision(
                False,
                reason,
                limit_pct=limit_pct,
                limit_price=limit_price,
                st_status=st_status,
                limit_source=source,
                limit_up=up_limit,
                limit_down=down_limit,
            )
        return TradabilityDecision(
            True,
            "tradable",
            limit_pct=limit_pct,
            limit_price=limit_price,
            st_status=st_status,
            limit_source=source,
            limit_up=up_limit,
            limit_down=down_limit,
        )


def _risk_warning_for_limits(
    asset_type: AssetType,
    instrument: InstrumentRecord | None,
) -> tuple[str, bool]:
    if asset_type == "etf":
        return "not_applicable", False
    if instrument is None:
        return "unknown", False
    if instrument.asset_type == "etf":
        return "not_applicable", False
    if not instrument.risk_warning_known:
        return "unknown", False
    kind = instrument.risk_warning_kind
    if kind in {"ST", "*ST", "risk_warning"}:
        return kind, True
    return kind, False


def yuan_to_fen(value: object) -> int | None:
    """Quoted RMB stock price → integer fen (0.01 yuan).

    Conversion: binary float → Decimal.from_float → quantize 0.01 yuan with
    ROUND_HALF_UP → integer fen. Not ``int(price * 100)``, which truncates
    binary fractions (float32(94.09)*100 → 9408). Ordinary non-positive
    prices are invalid. Sentinel pairs are interpreted elsewhere and must
    not be treated as ordinary fen limits.
    """
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number) or number <= 0:
        return None
    quantized = Decimal.from_float(number).quantize(_FEN_QUANT, rounding=ROUND_HALF_UP)
    return int(quantized * 100)


def quoted_prices_equal(left: object, right: object) -> bool:
    left_fen = yuan_to_fen(left)
    right_fen = yuan_to_fen(right)
    if left_fen is None or right_fen is None:
        return left_fen is None and right_fen is None
    return left_fen == right_fen


def at_quoted_limit(price: object, limit_price: object, *, up: bool) -> bool:
    """True when the quoted fill is at or beyond the quoted limit, in fen."""
    price_fen = yuan_to_fen(price)
    limit_fen = yuan_to_fen(limit_price)
    if price_fen is None or limit_fen is None:
        return False
    if up:
        return price_fen >= limit_fen
    return price_fen <= limit_fen


def _at_limit(price: float, limit_price: float, *, up: bool) -> bool:
    return at_quoted_limit(price, limit_price, up=up)


def _is_one_price_limit(bar: MarketBar, limit_price: float, *, up: bool) -> bool:
    open_ = bar.trade_open()
    high = bar.trade_high()
    low = bar.trade_low()
    close = bar.trade_close()
    if not all(_valid_price(value) for value in (open_, high, low, close)):
        return False
    fens = (
        yuan_to_fen(open_), yuan_to_fen(high), yuan_to_fen(low), yuan_to_fen(close),
    )
    if any(item is None for item in fens) or len(set(fens)) != 1:
        return False
    return at_quoted_limit(close, limit_price, up=up)
