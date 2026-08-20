"""Vectorized session flags matching conservative TradabilityEngine open fills."""
from __future__ import annotations

import numpy as np

from app.price_limits import CHINEXT_REFORM_DATE, MAIN_BOARD_ST_LIMIT_CHANGE_DATE, board_kind
from app.research.arena.exitability_spec import (
    REASON_DATA_UNKNOWN,
    REASON_DELISTING,
    REASON_LIFECYCLE,
    REASON_LIMIT_DOWN,
    REASON_ST,
    REASON_SUSPENSION,
    REASON_TRADABLE,
)
from app.research.arena.trading_market import TradingMarket
from app.research.tradability import bar_is_halted, yuan_to_fen


def fen64(values: np.ndarray) -> np.ndarray:
    """ROUND_HALF_UP to fen for positive prices. Invalid -> -1."""
    out = np.full(values.shape, -1, dtype=np.int64)
    ok = np.isfinite(values) & (values > 0)
    out[ok] = np.floor(np.asarray(values[ok], dtype=np.float64) * 100.0 + 0.5).astype(np.int64)
    return out


def fen_matches_engine(price: float) -> bool:
    engine = yuan_to_fen(price)
    vect = int(fen64(np.array([price], dtype=np.float64))[0])
    if engine is None:
        return vect < 0
    return engine == vect


def session_flags(market: TradingMarket) -> dict[str, np.ndarray]:
    raw = market.selection
    open_ = raw.open.astype(np.float64)
    high = raw.high.astype(np.float64)
    low = raw.low.astype(np.float64)
    close = raw.close.astype(np.float64)
    volume = raw.volume.astype(np.float64)
    listed = raw.listed
    eligible = raw.eligible
    halted = bar_is_halted(open_, high)
    any_price = (
        (np.isfinite(open_) & (open_ > 0))
        | (np.isfinite(high) & (high > 0))
        | (np.isfinite(low) & (low > 0))
        | (np.isfinite(close) & (close > 0))
    )
    no_bar = ~any_price
    no_volume = ~np.isfinite(volume) | (volume <= 0)
    open_fen = fen64(open_)
    high_fen = fen64(high)
    low_fen = fen64(low)
    close_fen = fen64(close)
    up_raw = market.up_limit.astype(np.float64)
    down_raw = market.down_limit.astype(np.float64)
    unbounded = _sentinel_unbounded(up_raw, down_raw)
    up_fen = fen64(up_raw)
    down_fen = fen64(down_raw)
    one_price = (
        (open_fen >= 0) & (high_fen == open_fen) & (low_fen == open_fen) & (close_fen == open_fen)
    )
    at_down = (open_fen >= 0) & (down_fen >= 0) & (open_fen <= down_fen) & ~unbounded
    at_up = (open_fen >= 0) & (up_fen >= 0) & (open_fen >= up_fen) & ~unbounded
    one_down = one_price & at_down
    one_up = one_price & at_up
    limit_down = at_down | one_down
    limit_up = at_up | one_up
    unknown_limit = ((up_fen < 0) | (down_fen < 0)) & ~unbounded
    st_unknown_block = _st_unknown_block(market)
    ever_listed = np.maximum.accumulate(listed.astype(np.uint8), axis=0).astype(bool)
    delisted_now = ever_listed & ~listed
    not_listed_now = ~ever_listed & ~listed
    return {
        "halted": halted,
        "no_bar": no_bar,
        "no_volume": no_volume,
        "limit_down": limit_down,
        "limit_up": limit_up,
        "one_price": one_price,
        "unknown_limit": unknown_limit,
        "st_unknown_block": st_unknown_block,
        "delisted_now": delisted_now,
        "not_listed_now": not_listed_now,
        "eligible": eligible,
        "listed": listed,
        "open_fen": open_fen,
        "down_fen": down_fen,
        "up_fen": up_fen,
    }


def _sentinel_unbounded(up: np.ndarray, down: np.ndarray) -> np.ndarray:
    """Recognized Tushare no-limit pairs. Engine treats these as sell_lower_absent."""
    finite = np.isfinite(up) & np.isfinite(down)
    up_3 = np.round(up, 3)
    down_2 = np.round(down, 2)
    return finite & (
        ((up_3 == 99999.999) & (down_2 == 0.01))
        | ((up_3 == 99999.99) & (down == 0.0))
        | ((up == 100000.0) & (down_2 == 0.01))
        | ((up_3 == 999999.999) & (down_2 == 0.01))
    )


def _st_unknown_block(market: TradingMarket) -> np.ndarray:
    raw = market.selection
    n_days, n_sym = raw.close.shape
    out = np.zeros((n_days, n_sym), dtype=bool)
    unknown = ~raw.st_known
    day_ord = np.array([day.toordinal() for day in market.dates], dtype=np.int32)
    chinxt_legacy = day_ord < CHINEXT_REFORM_DATE.toordinal()
    main_st = day_ord < MAIN_BOARD_ST_LIMIT_CHANGE_DATE.toordinal()
    for j, symbol in enumerate(market.symbols):
        kind = board_kind(symbol)
        if kind == "main":
            out[:, j] = unknown[:, j] & main_st
        elif kind == "chinext":
            out[:, j] = unknown[:, j] & chinxt_legacy
    return out


def sell_reason_codes(flags: dict[str, np.ndarray]) -> np.ndarray:
    codes = np.zeros(flags["halted"].shape, dtype=np.uint8)
    codes[flags["not_listed_now"]] = REASON_LIFECYCLE
    codes[flags["delisted_now"]] = REASON_DELISTING
    rest = codes == REASON_TRADABLE
    codes[rest & flags["no_bar"]] = REASON_SUSPENSION
    rest = codes == REASON_TRADABLE
    codes[rest & flags["halted"]] = REASON_SUSPENSION
    rest = codes == REASON_TRADABLE
    codes[rest & flags["no_volume"]] = REASON_SUSPENSION
    rest = codes == REASON_TRADABLE
    codes[rest & ~flags["eligible"]] = REASON_DATA_UNKNOWN
    rest = codes == REASON_TRADABLE
    codes[rest & flags["st_unknown_block"]] = REASON_ST
    rest = codes == REASON_TRADABLE
    codes[rest & flags["unknown_limit"]] = REASON_DATA_UNKNOWN
    rest = codes == REASON_TRADABLE
    codes[rest & flags["limit_down"]] = REASON_LIMIT_DOWN
    return codes


def buy_reason_codes(flags: dict[str, np.ndarray]) -> np.ndarray:
    codes = np.zeros(flags["halted"].shape, dtype=np.uint8)
    codes[flags["not_listed_now"]] = REASON_LIFECYCLE
    codes[flags["delisted_now"]] = REASON_DELISTING
    rest = codes == REASON_TRADABLE
    codes[rest & flags["no_bar"]] = REASON_SUSPENSION
    rest = codes == REASON_TRADABLE
    codes[rest & flags["halted"]] = REASON_SUSPENSION
    rest = codes == REASON_TRADABLE
    codes[rest & flags["no_volume"]] = REASON_SUSPENSION
    rest = codes == REASON_TRADABLE
    codes[rest & ~flags["eligible"]] = REASON_DATA_UNKNOWN
    rest = codes == REASON_TRADABLE
    codes[rest & flags["st_unknown_block"]] = REASON_ST
    rest = codes == REASON_TRADABLE
    codes[rest & flags["unknown_limit"]] = REASON_DATA_UNKNOWN
    rest = codes == REASON_TRADABLE
    codes[rest & flags["limit_up"]] = REASON_LIMIT_DOWN + 10  # buy limit-up sentinel 11
    return codes


def buy_allowed(flags: dict[str, np.ndarray]) -> np.ndarray:
    codes = buy_reason_codes(flags)
    return codes == REASON_TRADABLE


def sell_blocked(flags: dict[str, np.ndarray]) -> np.ndarray:
    return sell_reason_codes(flags) != REASON_TRADABLE
