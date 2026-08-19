"""Classify Tushare stk_limit vs PIT rule. Actual stk_limit is historical fact."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

import numpy as np

from app.price_limits import (
    CHINEXT_REFORM_DATE,
    KNOWN_LIMIT_PCTS,
    board_kind,
    price_limit_pct,
    resolve_limit_regime,
)
from app.research.tushare.mapping import derived_limit_prices

ROUNDING_TOLERANCE = 0.01
MATCH_CENT_TOLERANCE = 0
ROUNDING_CENT_TOLERANCE = 1
INFER_TOLERANCE = 0.015
IPO_CALENDAR_WINDOW_DAYS = 14

CanonicalSource = Literal["stk_limit", "rule_fallback", "unknown"]
SentinelLimitKind = Literal[
    "TUSHARE_99999_999_X_0_01",
    "TUSHARE_99999_99_X_0",
    "TUSHARE_100000_X_0_01",
    "TUSHARE_999999_999_X_0_01",
]
LimitSemantic = Literal["ordinary", "unbounded", "unknown"]

# Proven Tushare no-limit / special-treatment pairs only. Do not treat
# arbitrary large/zero values as sentinel.
_RECOGNIZED_SENTINEL_PAIRS: tuple[tuple[float, float, SentinelLimitKind], ...] = (
    (99999.999, 0.01, "TUSHARE_99999_999_X_0_01"),
    (99999.99, 0.0, "TUSHARE_99999_99_X_0"),
    (100000.0, 0.01, "TUSHARE_100000_X_0_01"),
    (999999.999, 0.01, "TUSHARE_999999_999_X_0_01"),
)

ZERO_PRE_CLOSE = "ZERO_PRE_CLOSE"
MISSING_PRE_CLOSE = "MISSING_PRE_CLOSE"
CHINEXT_PRE_2020_REGIME = "CHINEXT_PRE_2020_REGIME"
CHINEXT_POST_REFORM_REGIME = "CHINEXT_POST_REFORM_REGIME"
STAR_REGIME = "STAR_REGIME"
BJ_REGIME = "BJ_REGIME"
ST_5PCT_REGIME = "ST_5PCT_REGIME"
NORMAL_MAIN_10PCT = "NORMAL_MAIN_10PCT"
IPO_FIRST_DAYS_SPECIAL = "IPO_FIRST_DAYS_SPECIAL"
RELISTING_SPECIAL = "RELISTING_SPECIAL"
ROUNDING_ONLY = "ROUNDING_ONLY"
ST_STATUS_CONFLICT = "ST_STATUS_CONFLICT"
UNKNOWN_RULE = "UNKNOWN_RULE"
DATA_CONFLICT_OTHER = "DATA_CONFLICT_OTHER"

MATCH = "MATCH"


def parse_limit_price(value: object) -> float | None:
    """Reject missing/zero/non-finite prices. Never coerce them to 0 for theory.

    Ordinary 0.0 remains invalid. Sentinel zeros are recognized only by
    interpret_limit_pair at the up/down pair level.
    """
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number) or number <= 0:
        return None
    return number


def _raw_limit_number(value: object) -> float | None:
    """Finite numeric including 0.0. Does not validate tradable prices."""
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return number


def _sentinel_up_match(value: float, target: float) -> bool:
    return round(value, 3) == round(target, 3)


def _sentinel_down_match(value: float, target: float) -> bool:
    if target == 0.0:
        return value == 0.0
    return round(value, 2) == round(target, 2)


def recognize_sentinel_kind(raw_up: object, raw_down: object) -> SentinelLimitKind | None:
    """Return a proven sentinel kind only when BOTH sides match a known pair."""
    up = _raw_limit_number(raw_up)
    down = _raw_limit_number(raw_down)
    if up is None or down is None:
        return None
    for target_up, target_down, kind in _RECOGNIZED_SENTINEL_PAIRS:
        if _sentinel_up_match(up, target_up) and _sentinel_down_match(down, target_down):
            return kind
    return None


@dataclass(frozen=True)
class CanonicalLimitPair:
    up: float | None
    down: float | None
    source: CanonicalSource
    kind: SentinelLimitKind | Literal["ordinary"] | None
    semantic: LimitSemantic
    buy_upper_absent: bool
    sell_lower_absent: bool
    raw_up: float | None
    raw_down: float | None

    @property
    def is_sentinel(self) -> bool:
        return self.semantic == "unbounded" and self.kind not in {None, "ordinary"}


def interpret_limit_pair(raw_up: object, raw_down: object) -> CanonicalLimitPair:
    """Pair-level canonical interpretation. Sentinel beats per-field parse."""
    raw_up_n = _raw_limit_number(raw_up)
    raw_down_n = _raw_limit_number(raw_down)
    kind = recognize_sentinel_kind(raw_up, raw_down)
    if kind is not None:
        return CanonicalLimitPair(
            up=raw_up_n,
            down=raw_down_n,
            source="stk_limit",
            kind=kind,
            semantic="unbounded",
            buy_upper_absent=True,
            sell_lower_absent=True,
            raw_up=raw_up_n,
            raw_down=raw_down_n,
        )
    up = parse_limit_price(raw_up)
    down = parse_limit_price(raw_down)
    if up is not None and down is not None:
        return CanonicalLimitPair(
            up=up, down=down, source="stk_limit", kind="ordinary",
            semantic="ordinary", buy_upper_absent=False, sell_lower_absent=False,
            raw_up=raw_up_n, raw_down=raw_down_n,
        )
    return CanonicalLimitPair(
        up=up, down=down, source="unknown", kind=None, semantic="unknown",
        buy_upper_absent=False, sell_lower_absent=False,
        raw_up=raw_up_n, raw_down=raw_down_n,
    )


def lookup_stk_limit_pair(
    raw_up: object, raw_down: object,
) -> tuple[float | None, float | None, str]:
    """Architecture A lookup: ordinary pair or recognized sentinel; else unknown."""
    pair = interpret_limit_pair(raw_up, raw_down)
    if pair.source == "stk_limit":
        return pair.up, pair.down, "stk_limit"
    return None, None, "unknown"


def infer_limit_pct(
    pre_close: float | None,
    actual_up: float | None,
    actual_down: float | None,
) -> float | None:
    if pre_close is None or actual_up is None:
        return None
    up_pct = actual_up / pre_close - 1.0
    down_pct = None if actual_down is None else (1.0 - actual_down / pre_close)
    for candidate in KNOWN_LIMIT_PCTS:
        if abs(up_pct - candidate) <= INFER_TOLERANCE and (
            down_pct is None or abs(down_pct - candidate) <= INFER_TOLERANCE
        ):
            return candidate
    return None


def _cent_diff(left: float, right: float) -> int:
    return abs(round(left * 100.0) - round(right * 100.0))


def _is_rounding_only(
    *,
    expected_up: float,
    expected_down: float,
    actual_up: float,
    actual_down: float,
    expected_pct: float,
    inferred: float | None,
) -> bool:
    if inferred is None or abs(inferred - expected_pct) > 1e-12:
        return False
    up_cents = _cent_diff(expected_up, actual_up)
    down_cents = _cent_diff(expected_down, actual_down)
    if up_cents > ROUNDING_CENT_TOLERANCE or down_cents > ROUNDING_CENT_TOLERANCE:
        return False
    return up_cents > MATCH_CENT_TOLERANCE or down_cents > MATCH_CENT_TOLERANCE


def classify_limit_row(
    *,
    symbol: str,
    trade_date: date,
    board: str,
    st_status: str,
    pre_close_raw: object,
    actual_up_raw: object,
    actual_down_raw: object,
    list_date: date | None = None,
) -> LimitCheck:
    pre_close = parse_limit_price(pre_close_raw)
    actual_up = parse_limit_price(actual_up_raw)
    actual_down = parse_limit_price(actual_down_raw)
    raw_pre_zero = _is_zero(pre_close_raw)
    is_rw = st_status in {"ST", "*ST", "risk_warning"}
    st_known = st_status not in {"unknown", ""}
    regime = resolve_limit_regime(symbol, trade_date)
    expected_pct = price_limit_pct(symbol, trade_date, is_risk_warning=is_rw)
    expected_up, expected_down = derived_limit_prices(
        symbol, trade_date, pre_close, is_risk_warning=is_rw,
    )
    inferred = infer_limit_pct(pre_close, actual_up, actual_down)
    abs_up = _abs_diff(expected_up, actual_up)
    abs_down = _abs_diff(expected_down, actual_down)

    if pre_close is None:
        classification = ZERO_PRE_CLOSE if raw_pre_zero else MISSING_PRE_CLOSE
        matched = False
    elif actual_up is None or actual_down is None:
        classification = DATA_CONFLICT_OTHER
        matched = False
    elif expected_up is None or expected_down is None:
        classification = MISSING_PRE_CLOSE
        matched = False
    elif _cent_diff(expected_up, actual_up) <= MATCH_CENT_TOLERANCE and _cent_diff(
        expected_down, actual_down
    ) <= MATCH_CENT_TOLERANCE:
        classification = MATCH
        matched = True
    elif _is_rounding_only(
        expected_up=expected_up,
        expected_down=expected_down,
        actual_up=actual_up,
        actual_down=actual_down,
        expected_pct=expected_pct,
        inferred=inferred,
    ):
        classification = ROUNDING_ONLY
        matched = False
    else:
        classification = _mismatch_bucket(
            symbol=symbol,
            trade_date=trade_date,
            is_rw=is_rw,
            expected_pct=expected_pct,
            inferred=inferred,
            list_date=list_date,
        )
        matched = False

    source = canonical_limit_source(
        actual_up=actual_up,
        actual_down=actual_down,
        symbol=symbol,
        trade_date=trade_date,
        st_known=st_known,
        pre_close=pre_close,
    )
    return LimitCheck(
        matched=matched,
        classification=classification,
        symbol=symbol,
        trade_date=trade_date,
        board=board,
        st_status=st_status,
        pre_close=pre_close if pre_close is not None else _raw_float(pre_close_raw),
        expected_up=expected_up,
        expected_down=expected_down,
        actual_up=actual_up,
        actual_down=actual_down,
        abs_diff_up=abs_up,
        abs_diff_down=abs_down,
        pct_rule_expected=expected_pct,
        pct_rule_inferred_from_actual=inferred,
        canonical_source=source,
        regime_key=regime.key,
        exclude_from_rule_validation=exclude_from_rule_validation(classification),
    )


def canonical_limit_source(
    *,
    actual_up: float | None,
    actual_down: float | None,
    symbol: str,
    trade_date: date,
    st_known: bool,
    pre_close: float | None,
) -> CanonicalSource:
    pair = interpret_limit_pair(actual_up, actual_down)
    if pair.source == "stk_limit":
        return "stk_limit"
    regime = resolve_limit_regime(symbol, trade_date)
    st_ok = (not regime.st_depends) or st_known
    if st_ok and pre_close is not None and regime.key != UNKNOWN_RULE:
        return "rule_fallback"
    return "unknown"


def canonical_limit_prices(
    *,
    actual_up: float | None,
    actual_down: float | None,
    symbol: str,
    trade_date: date,
    st_status: str,
    pre_close: float | None,
) -> tuple[float | None, float | None, CanonicalSource]:
    """Historical execution prefers valid stk_limit; rules are fallback only.

    Recognized sentinel pairs stay stk_limit actuals and are never compressed
    to a percentage band. Ordinary 0.0 is still not a valid down price.
    """
    pair = interpret_limit_pair(actual_up, actual_down)
    if pair.source == "stk_limit":
        return pair.up, pair.down, "stk_limit"
    st_known = st_status not in {"unknown", ""}
    source = canonical_limit_source(
        actual_up=actual_up,
        actual_down=actual_down,
        symbol=symbol,
        trade_date=trade_date,
        st_known=st_known,
        pre_close=pre_close,
    )
    if source != "rule_fallback":
        return None, None, "unknown"
    is_rw = st_status in {"ST", "*ST", "risk_warning"}
    up, down = derived_limit_prices(
        symbol, trade_date, pre_close, is_risk_warning=is_rw,
    )
    return up, down, "rule_fallback"


def _mismatch_bucket(
    *,
    symbol: str,
    trade_date: date,
    is_rw: bool,
    expected_pct: float,
    inferred: float | None,
    list_date: date | None,
) -> str:
    kind = board_kind(symbol)
    near_ipo = _near_listing(trade_date, list_date)
    if inferred is None:
        if near_ipo:
            return IPO_FIRST_DAYS_SPECIAL
        return UNKNOWN_RULE
    if abs(inferred - expected_pct) <= 1e-12:
        return DATA_CONFLICT_OTHER
    if (is_rw and inferred == 0.10 and expected_pct == 0.05) or (
        (not is_rw) and inferred == 0.05 and expected_pct == 0.10
    ):
        return ST_STATUS_CONFLICT
    if kind == "chinext" and trade_date < CHINEXT_REFORM_DATE and inferred == 0.10:
        return CHINEXT_PRE_2020_REGIME
    if kind == "chinext" and trade_date >= CHINEXT_REFORM_DATE and inferred == 0.20:
        return CHINEXT_POST_REFORM_REGIME
    if kind == "star" and inferred == 0.20:
        return STAR_REGIME
    if kind == "bj" and inferred == 0.30:
        return BJ_REGIME
    if inferred == 0.05:
        return ST_5PCT_REGIME
    if inferred == 0.10 and kind == "main":
        return NORMAL_MAIN_10PCT
    if near_ipo:
        return IPO_FIRST_DAYS_SPECIAL
    return DATA_CONFLICT_OTHER


def _near_listing(trade_date: date, list_date: date | None) -> bool:
    if list_date is None:
        return False
    delta = (trade_date - list_date).days
    return 0 <= delta <= IPO_CALENDAR_WINDOW_DAYS


def exclude_from_rule_validation(classification: str) -> bool:
    """Special/missing days are not scored against the ordinary band rule."""
    return classification in {
        ZERO_PRE_CLOSE,
        MISSING_PRE_CLOSE,
        IPO_FIRST_DAYS_SPECIAL,
        RELISTING_SPECIAL,
        UNKNOWN_RULE,
    }


ACTIONABLE_CLASSIFICATIONS = frozenset({
    CHINEXT_PRE_2020_REGIME,
    CHINEXT_POST_REFORM_REGIME,
    STAR_REGIME,
    BJ_REGIME,
    ST_5PCT_REGIME,
    NORMAL_MAIN_10PCT,
    ST_STATUS_CONFLICT,
})
SPECIAL_CLASSIFICATIONS = frozenset({IPO_FIRST_DAYS_SPECIAL, RELISTING_SPECIAL})
MISSING_CLASSIFICATIONS = frozenset({ZERO_PRE_CLOSE, MISSING_PRE_CLOSE})
UNRESOLVED_CLASSIFICATIONS = frozenset({UNKNOWN_RULE, DATA_CONFLICT_OTHER})


def summarize_limit_classifications(classifications: list[str]) -> dict[str, int]:
    counts = Counter(classifications)
    return {
        "raw_mismatch": len(classifications),
        "actionable_rule_mismatch": sum(counts[key] for key in ACTIONABLE_CLASSIFICATIONS),
        "special_rule": sum(counts[key] for key in SPECIAL_CLASSIFICATIONS),
        "missing_pre_close": sum(counts[key] for key in MISSING_CLASSIFICATIONS),
        "rounding_only": counts[ROUNDING_ONLY],
        "unresolved": sum(counts[key] for key in UNRESOLVED_CLASSIFICATIONS),
        **{key: counts[key] for key in sorted(counts)},
    }


def _is_zero(value: object) -> bool:
    try:
        return float(value) == 0.0
    except (TypeError, ValueError):
        return False


def _raw_float(value: object) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _abs_diff(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return abs(left - right)


@dataclass
class LimitCheck:
    matched: bool
    classification: str
    symbol: str
    trade_date: date
    board: str
    st_status: str
    pre_close: float | None
    expected_up: float | None
    expected_down: float | None
    actual_up: float | None
    actual_down: float | None
    abs_diff_up: float | None
    abs_diff_down: float | None
    pct_rule_expected: float | None
    pct_rule_inferred_from_actual: float | None
    canonical_source: CanonicalSource
    regime_key: str
    exclude_from_rule_validation: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "trade_date": self.trade_date.isoformat(),
            "board": self.board,
            "st_status": self.st_status,
            "pre_close": self.pre_close,
            "expected_up": self.expected_up,
            "expected_down": self.expected_down,
            "actual_up": self.actual_up,
            "actual_down": self.actual_down,
            "abs_diff_up": self.abs_diff_up,
            "abs_diff_down": self.abs_diff_down,
            "pct_rule_expected": self.pct_rule_expected,
            "pct_rule_inferred_from_actual": self.pct_rule_inferred_from_actual,
            "classification": self.classification,
            "canonical_source": self.canonical_source,
            "regime_key": self.regime_key,
            "exclude_from_rule_validation": self.exclude_from_rule_validation,
        }
