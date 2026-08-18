"""Phase 1.1 red team: canonical StrategyBacktestService + BacktestEngine.

Assertions encode the integrity contract (no leak). A pytest failure means the
current main path still bypasses Historical Universe, Tradability, or PIT Guard.
Do not weaken these assertions to go green.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from app.backtest.engine import BacktestEngine
from app.backtest.optimizer import OptimizeConfig, StrategyOptimizer
from app.backtest.strategy import StrategyBacktestConfig, StrategyBacktestService
from app.backtest.walkforward import WalkForwardConfig, WalkForwardService
from app.indicators.pipeline import _apply_adj_factor
from app.research.provider import lifetimes_from_instruments as _lifetimes_from_instruments
from app.research.universe import (
    HistoricalUniverse,
    InstrumentLifetime,
    NameInterval,
    RiskWarningInterval,
)
from app.strategy.engine import StrategyEngine
from app.tickflow.repository import DataStore, KlineRepository

STRATEGY_ID = "redteam_threshold_long"
SURVIVOR = "600000.SH"
DELISTED = "000666.SZ"
ST_SYMBOL = "600001.SH"
MAIN = "600000.SH"

_STRATEGY_SOURCE = '''
import numpy as np

from app.backtest.matrix import MarketDataMatrix, SignalMatrix, make_signal_matrix

META = {
    "id": "redteam_threshold_long",
    "name": "redteam threshold long",
    "description": "Enter when close is inside [min_close, max_close]",
    "tags": ["redteam"],
    "asset_types": ["stock"],
    "timeframes": ["1d"],
    "params": [
        {
            "id": "min_close",
            "label": "min close",
            "type": "float",
            "default": 0.0,
            "min": 0.0,
            "max": 1000.0,
            "step": 0.1,
        },
        {
            "id": "max_close",
            "label": "max close",
            "type": "float",
            "default": 1000.0,
            "min": 0.0,
            "max": 10000.0,
            "step": 0.1,
        },
    ],
    "scoring": {},
    "limit": 10,
}

EXECUTION_BACKEND = "matrix_native"
ENTRY_SIGNALS = []
EXIT_SIGNALS = []
STOP_LOSS = None
MAX_HOLD_DAYS = None
ALERTS = []
LOOKBACK_DAYS = 1
BASIC_FILTER = {
    "enabled": False,
    "exclude_st": False,
    "price_min": None,
    "price_max": None,
    "market_cap_min": None,
    "amount_min": None,
    "boards": None,
}


class ThresholdLongMatrixStrategy:
    def required_fields(self) -> frozenset[str]:
        return frozenset({"close"})

    def required_warmup_bars(self, params: dict) -> int:
        del params
        return 1

    def compute_signals(self, market: MarketDataMatrix, params: dict) -> SignalMatrix:
        lo = float(params.get("min_close", 0.0))
        hi = float(params.get("max_close", 1000.0))
        entry = (market.close >= lo) & (market.close <= hi)
        return make_signal_matrix(market.shape, entry=entry.astype(np.uint8))


MATRIX_STRATEGY = ThresholdLongMatrixStrategy()
'''

_CLEAN_OVERRIDES = {
    "basic_filter": {"enabled": False, "exclude_st": False},
}

_CLEAN_KWARGS = {
    "matching": "close_t",
    "fees_pct": 0.0,
    "commission_pct": 0.0,
    "stamp_tax_pct": 0.0,
    "slippage_bps": 0.0,
    "mode": "position",
    "initial_capital": 1_000_000.0,
    "max_positions": 10,
}


def _dates(start: date, end: date) -> list[date]:
    out: list[date] = []
    cur = start
    while cur <= end:
        out.append(cur)
        cur += timedelta(days=1)
    return out


def _bar(
    symbol: str,
    day: date,
    close: float,
    *,
    open_: float | None = None,
    high: float | None = None,
    low: float | None = None,
    volume: float = 1000.0,
) -> dict:
    open_p = close if open_ is None else open_
    high_p = close if high is None else high
    low_p = close if low is None else low
    return {
        "symbol": symbol,
        "date": day,
        "open": open_p,
        "high": high_p,
        "low": low_p,
        "close": close,
        "volume": volume,
        "amount": close * volume,
        "raw_open": open_p,
        "raw_high": high_p,
        "raw_low": low_p,
        "raw_close": close,
    }


def _write_strategy(root: Path) -> Path:
    strat_dir = root / "strategies"
    strat_dir.mkdir(parents=True, exist_ok=True)
    path = strat_dir / "redteam_threshold_long.py"
    path.write_text(_STRATEGY_SOURCE, encoding="utf-8")
    return strat_dir


def _write_instruments(data_dir: Path, rows: list[dict]) -> None:
    path = data_dir / "instruments" / "instruments.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(path)


def _write_klines(data_dir: Path, rows: list[dict]) -> None:
    root = data_dir / "kline_daily_enriched"
    frame = pl.DataFrame(rows).with_columns(pl.col("date").cast(pl.Date))
    for day, part in frame.group_by("date", maintain_order=True):
        trade_date = day[0] if isinstance(day, tuple) else day
        folder = root / f"date={trade_date.isoformat()}"
        folder.mkdir(parents=True, exist_ok=True)
        part.write_parquet(folder / "part.parquet")


def _series(
    symbol: str,
    days: list[date],
    *,
    close: float = 10.0,
    volume: float = 1000.0,
    overrides: dict[date, dict] | None = None,
) -> list[dict]:
    rows: list[dict] = []
    extras = overrides or {}
    for day in days:
        spec = extras.get(day, {})
        rows.append(
            _bar(
                symbol,
                day,
                float(spec.get("close", close)),
                open_=spec.get("open"),
                high=spec.get("high"),
                low=spec.get("low"),
                volume=float(spec.get("volume", volume)),
            )
        )
    return rows


def _disable_matrix_disk_cache(monkeypatch) -> None:
    from app import config as app_config
    from app.backtest import engine as engine_mod
    from app.backtest import strategy as strategy_mod

    monkeypatch.setattr(app_config.settings, "backtest_matrix_disk_cache_enabled", False)
    monkeypatch.setattr(engine_mod.settings, "backtest_matrix_disk_cache_enabled", False)
    monkeypatch.setattr(strategy_mod.settings, "backtest_matrix_disk_cache_enabled", False)


def _patch_explicit_pit_st(
    monkeypatch,
    status_by_symbol: dict[str, str],
    *,
    list_dates: dict[str, date] | None = None,
    delist_dates: dict[str, date] | None = None,
) -> None:
    """Attach explicit historical ST / lifecycle. Never inferred from the current name."""

    list_dates = list_dates or {}
    delist_dates = delist_dates or {}

    def wrapped(instruments, *, first_bar, last_bar, asset_type):
        items = _lifetimes_from_instruments(
            instruments,
            first_bar=first_bar,
            last_bar=last_bar,
            asset_type=asset_type,
        )
        out = []
        for item in items:
            updates: dict = {}
            kind = status_by_symbol.get(item.symbol)
            start = item.list_date or list_dates.get(item.symbol) or first_bar.get(item.symbol)
            if kind and start is not None:
                updates["risk_warnings"] = (RiskWarningInterval(kind, start),)
                updates["risk_warnings_known"] = True
            if item.symbol in list_dates:
                updates["list_date"] = list_dates[item.symbol]
                updates["list_date_known"] = True
                updates["list_date_source"] = "authoritative"
            if item.symbol in delist_dates:
                updates["delist_date"] = delist_dates[item.symbol]
                updates["delist_date_known"] = True
                updates["delist_date_source"] = "authoritative"
            out.append(replace(item, **updates) if updates else item)
        return out

    monkeypatch.setattr(
        "app.research.provider.lifetimes_from_instruments",
        wrapped,
    )


def _make_service(
    tmp_path: Path,
    *,
    instruments: list[dict],
    rows: list[dict],
    monkeypatch,
    pit_st: dict[str, str] | None = None,
    pit_list_dates: dict[str, date] | None = None,
    pit_delist_dates: dict[str, date] | None = None,
) -> tuple[StrategyBacktestService, BacktestEngine]:
    _disable_matrix_disk_cache(monkeypatch)
    if pit_st or pit_list_dates or pit_delist_dates:
        _patch_explicit_pit_st(
            monkeypatch,
            pit_st or {},
            list_dates=pit_list_dates,
            delist_dates=pit_delist_dates,
        )
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    store = DataStore(data_dir)
    _write_instruments(data_dir, instruments)
    _write_klines(data_dir, rows)
    strat_dir = _write_strategy(tmp_path)
    engine = BacktestEngine(KlineRepository(store))
    strategy_engine = StrategyEngine(strategy_dirs=[strat_dir])
    return StrategyBacktestService(engine, strategy_engine), engine


def _run(
    service: StrategyBacktestService,
    *,
    symbols: list[str],
    start: date,
    end: date,
    params: dict | None = None,
    overrides: dict | None = None,
) -> object:
    merged = dict(_CLEAN_OVERRIDES)
    if overrides:
        merged.update(overrides)
        if "basic_filter" in overrides:
            bf = dict(_CLEAN_OVERRIDES["basic_filter"])
            bf.update(overrides["basic_filter"])
            merged["basic_filter"] = bf
    return service.run(
        StrategyBacktestConfig(
            strategy_id=STRATEGY_ID,
            symbols=symbols,
            start=start,
            end=end,
            params=params or {"min_close": 0.0, "max_close": 1000.0},
            overrides=merged,
            **_CLEAN_KWARGS,
        )
    )


def _instrument(
    symbol: str,
    name: str,
    *,
    list_date: date | None = None,
    delist_date: date | None = None,
) -> dict:
    row: dict = {"symbol": symbol, "name": name}
    if list_date is not None:
        row["list_date"] = list_date
    if delist_date is not None:
        row["delist_date"] = delist_date
    return row


_LISTED = date(1999, 11, 10)
_ST_LISTED = date(2000, 1, 4)


def _warmup_days(event: date) -> list[date]:
    return _dates(event - timedelta(days=130), event + timedelta(days=8))


def test_future_forward_adj_must_not_change_is_trades_or_params(tmp_path, monkeypatch):
    """IS prices/params must ignore an OOS ex-right that production forward-adj bakes in."""
    is_start = date(2026, 2, 1)
    is_end = date(2026, 3, 1)
    oos_ex = date(2026, 4, 15)
    days = _dates(is_start - timedelta(days=130), oos_ex + timedelta(days=2))
    raw_rows = _series(MAIN, days, close=10.5)
    raw = pl.DataFrame(raw_rows).with_columns(pl.col("date").cast(pl.Date))
    factors = pl.DataFrame({
        "symbol": [MAIN],
        "trade_date": [oos_ex],
        "ex_factor": [1.2],
    })
    leaky = _apply_adj_factor(raw, factors)
    pit = _apply_adj_factor(raw, factors.filter(pl.col("trade_date") <= is_end))
    keep = [
        "symbol", "date", "open", "high", "low", "close", "volume", "amount",
        "raw_open", "raw_high", "raw_low", "raw_close",
    ]
    instruments = [_instrument(MAIN, "surviving bank", list_date=_LISTED)]

    pit_service, _ = _make_service(
        tmp_path / "pit",
        instruments=instruments,
        rows=pit.select(keep).to_dicts(),
        monkeypatch=monkeypatch,
        pit_st={MAIN: "normal"},
    )
    leak_service, _ = _make_service(
        tmp_path / "leak",
        instruments=instruments,
        rows=leaky.select(keep).to_dicts(),
        monkeypatch=monkeypatch,
        pit_st={MAIN: "normal"},
    )
    params = {"min_close": 10.2, "max_close": 1000.0}
    pit_res = _run(pit_service, symbols=[MAIN], start=is_start, end=is_end, params=params)
    leak_res = _run(leak_service, symbols=[MAIN], start=is_start, end=is_end, params=params)

    assert pit_res.error is None, pit_res.error
    pit_trades = int(pit_res.stats.get("n_trades") or 0)
    leak_trades = 0 if leak_res.error else int(leak_res.stats.get("n_trades") or 0)
    assert leak_trades == pit_trades

    grid = {"min_close": [10.2, 9.0]}
    pit_opt = StrategyOptimizer(pit_service, pit_service.strategy_engine).optimize(
        OptimizeConfig(
            strategy_id=STRATEGY_ID,
            symbols=[MAIN],
            start=is_start,
            end=is_end,
            param_grid=grid,
            objective="n_trades",
            max_workers=1,
            overrides=_CLEAN_OVERRIDES,
            backtest_kwargs=_CLEAN_KWARGS,
        )
    )
    leak_opt = StrategyOptimizer(leak_service, leak_service.strategy_engine).optimize(
        OptimizeConfig(
            strategy_id=STRATEGY_ID,
            symbols=[MAIN],
            start=is_start,
            end=is_end,
            param_grid=grid,
            objective="n_trades",
            max_workers=1,
            overrides=_CLEAN_OVERRIDES,
            backtest_kwargs=_CLEAN_KWARGS,
        )
    )
    assert pit_opt["best_params"] is not None
    assert leak_opt["best_params"] == pit_opt["best_params"]
    assert leak_opt["best_score"] == pit_opt["best_score"]


def test_current_st_name_must_not_block_pre_reform_board_buy(tmp_path, monkeypatch):
    """Current *ST name must not rewrite June 2026 main-board 10% limit into 5%."""
    event = date(2026, 6, 8)
    days = _warmup_days(event)
    rows = _series(
        ST_SYMBOL,
        days,
        close=10.0,
        overrides={
            event: {"close": 10.50, "open": 10.50, "high": 10.50, "low": 10.50},
        },
    )
    service, _ = _make_service(
        tmp_path,
        instruments=[_instrument(ST_SYMBOL, "*ST leak", list_date=_ST_LISTED)],
        rows=rows,
        monkeypatch=monkeypatch,
        pit_st={ST_SYMBOL: "normal"},
    )
    result = _run(
        service,
        symbols=[ST_SYMBOL],
        start=event,
        end=event + timedelta(days=3),
        params={"min_close": 10.4, "max_close": 10.6},
    )
    assert result.error is None, result.error
    trades = [t for t in result.trades if t["symbol"] == ST_SYMBOL]
    assert trades, "historically non-ST 10% board must allow the 10.50 fill"


def test_delisted_name_in_pit_universe_must_enter_canonical_matrix(tmp_path, monkeypatch):
    """Today's survivor snapshot must not drop names that were listed on the as-of day."""
    as_of = date(2026, 2, 10)
    delist = date(2026, 3, 1)
    days = _warmup_days(as_of)
    survivor_rows = _series(SURVIVOR, days, close=10.0)
    delisted_rows = _series(
        DELISTED,
        [d for d in days if d < delist],
        close=9.5,
    )
    universe = HistoricalUniverse.from_lifetimes([
        InstrumentLifetime(
            symbol=SURVIVOR,
            asset_type="stock",
            list_date=_LISTED,
            risk_warnings=(RiskWarningInterval("normal", _LISTED),),
            risk_warnings_known=True,
            names=(NameInterval("survivor", _LISTED),),
        ),
        InstrumentLifetime(
            symbol=DELISTED,
            asset_type="stock",
            list_date=date(1999, 1, 4),
            delist_date=delist,
            risk_warnings=(RiskWarningInterval("normal", date(1999, 1, 4)),),
            risk_warnings_known=True,
            names=(NameInterval("delisted co", date(1999, 1, 4)),),
        ),
    ])
    assert DELISTED in universe.symbols(as_of)

    service, engine = _make_service(
        tmp_path,
        instruments=[_instrument(SURVIVOR, "survivor", list_date=_LISTED)],
        rows=survivor_rows + delisted_rows,
        monkeypatch=monkeypatch,
        pit_st={SURVIVOR: "normal", DELISTED: "normal"},
        pit_list_dates={SURVIVOR: _LISTED, DELISTED: date(1999, 1, 4)},
        pit_delist_dates={DELISTED: delist},
    )
    captured: dict[str, list[str]] = {}
    original = engine.load_market_data_matrix_for_backtest

    def wrapped(*args, **kwargs):
        market = original(*args, **kwargs)
        captured["symbols"] = list(market.symbols)
        return market

    engine.load_market_data_matrix_for_backtest = wrapped  # type: ignore[method-assign]
    result = _run(
        service,
        symbols=[SURVIVOR],
        start=as_of,
        end=as_of + timedelta(days=5),
        params={"min_close": 0.0, "max_close": 1000.0},
    )
    assert result.error is None, result.error
    loaded = captured.get("symbols") or []
    assert DELISTED in loaded, (
        "canonical engine must load the PIT universe, not today's survivor list"
    )


def test_one_word_limit_up_must_not_fill(tmp_path, monkeypatch):
    event = date(2026, 2, 10)
    rows = _series(
        MAIN,
        _warmup_days(event),
        close=10.0,
        overrides={
            event: {"close": 11.0, "open": 11.0, "high": 11.0, "low": 11.0},
        },
    )
    service, _ = _make_service(
        tmp_path,
        instruments=[_instrument(MAIN, "board name", list_date=_LISTED)],
        rows=rows,
        monkeypatch=monkeypatch,
        pit_st={MAIN: "normal"},
    )
    result = _run(
        service,
        symbols=[MAIN],
        start=event,
        end=event + timedelta(days=3),
        params={"min_close": 10.8, "max_close": 11.2},
    )
    trades = [] if result.error else result.trades
    assert not trades, "one-word limit-up is not tradable and must not fill"


def test_close_at_limit_up_with_range_must_not_fill(tmp_path, monkeypatch):
    event = date(2026, 2, 10)
    rows = _series(
        MAIN,
        _warmup_days(event),
        close=10.0,
        overrides={
            event: {"open": 10.2, "high": 11.0, "low": 10.0, "close": 11.0},
        },
    )
    service, _ = _make_service(
        tmp_path,
        instruments=[_instrument(MAIN, "board name", list_date=_LISTED)],
        rows=rows,
        monkeypatch=monkeypatch,
        pit_st={MAIN: "normal"},
    )
    result = _run(
        service,
        symbols=[MAIN],
        start=event,
        end=event + timedelta(days=3),
        params={"min_close": 10.8, "max_close": 11.2},
    )
    trades = [] if result.error else result.trades
    assert not trades, "close at limit-up must not fill even when the bar has range"


def test_halt_zero_volume_with_range_must_not_fill(tmp_path, monkeypatch):
    event = date(2026, 2, 10)
    rows = _series(
        MAIN,
        _warmup_days(event),
        close=10.0,
        overrides={
            event: {
                "open": 10.0,
                "high": 10.0,
                "low": 8.0,
                "close": 8.0,
                "volume": 0.0,
            },
        },
    )
    service, _ = _make_service(
        tmp_path,
        instruments=[_instrument(MAIN, "board name", list_date=_LISTED)],
        rows=rows,
        monkeypatch=monkeypatch,
        pit_st={MAIN: "normal"},
    )
    result = _run(
        service,
        symbols=[MAIN],
        start=event,
        end=event + timedelta(days=3),
        params={"min_close": 7.5, "max_close": 8.5},
    )
    trades = [] if result.error else result.trades
    assert not trades, "volume=0 halt bar must not fill a buy"


def test_stop_loss_must_not_exit_on_halt_day(tmp_path, monkeypatch):
    buy = date(2026, 2, 10)
    halt = date(2026, 2, 11)
    rows = _series(
        MAIN,
        _warmup_days(buy),
        close=10.0,
        overrides={
            halt: {
                "open": 10.0,
                "high": 10.0,
                "low": 8.0,
                "close": 8.0,
                "volume": 0.0,
            },
        },
    )
    service, _ = _make_service(
        tmp_path,
        instruments=[_instrument(MAIN, "board name", list_date=_LISTED)],
        rows=rows,
        monkeypatch=monkeypatch,
        pit_st={MAIN: "normal"},
    )
    result = _run(
        service,
        symbols=[MAIN],
        start=buy,
        end=buy + timedelta(days=6),
        params={"min_close": 0.0, "max_close": 1000.0},
        overrides={"stop_loss": -0.06},
    )
    assert result.error is None, result.error
    assert result.trades, "need an entry before the halt to judge the stop"
    halt_exits = [t for t in result.trades if t["exit_date"] == halt.isoformat()]
    assert not halt_exits, "stop/max-hold must not realize an exit on a volume=0 halt day"


def test_max_hold_must_not_exit_on_halt_day(tmp_path, monkeypatch):
    buy = date(2026, 2, 10)
    halt = date(2026, 2, 11)
    rows = _series(
        MAIN,
        _warmup_days(buy),
        close=10.0,
        overrides={
            halt: {
                "open": 10.0,
                "high": 10.0,
                "low": 8.0,
                "close": 8.0,
                "volume": 0.0,
            },
        },
    )
    service, _ = _make_service(
        tmp_path,
        instruments=[_instrument(MAIN, "board name", list_date=_LISTED)],
        rows=rows,
        monkeypatch=monkeypatch,
        pit_st={MAIN: "normal"},
    )
    result = _run(
        service,
        symbols=[MAIN],
        start=buy,
        end=buy + timedelta(days=6),
        params={"min_close": 0.0, "max_close": 1000.0},
        overrides={"max_hold_days": 1},
    )
    assert result.error is None, result.error
    assert result.trades, "need an entry before the halt to judge max-hold"
    halt_exits = [t for t in result.trades if t["exit_date"] == halt.isoformat()]
    assert not halt_exits, "max-hold must not realize an exit on a volume=0 halt day"


def test_mutating_pure_oos_ohlcv_must_not_change_is_params_or_score(tmp_path, monkeypatch):
    """Walk-forward IS selection must be invariant to later OOS OHLCV edits."""
    wf_start = date(2026, 2, 1)
    train_days = 28
    test_days = 14
    train_end = wf_start + timedelta(days=train_days)
    test_end = train_end + timedelta(days=1 + test_days)
    days = _dates(wf_start - timedelta(days=130), test_end + timedelta(days=5))
    rows = _series(MAIN, days, close=10.0)
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    _disable_matrix_disk_cache(monkeypatch)
    _patch_explicit_pit_st(monkeypatch, {MAIN: "normal"})
    store = DataStore(data_dir)
    _write_instruments(data_dir, [_instrument(MAIN, "board name", list_date=_LISTED)])
    _write_klines(data_dir, rows)
    strat_dir = _write_strategy(tmp_path)

    def _wf() -> dict:
        engine = BacktestEngine(KlineRepository(store))
        strategy_engine = StrategyEngine(strategy_dirs=[strat_dir])
        service = StrategyBacktestService(engine, strategy_engine)
        optimizer = StrategyOptimizer(service, strategy_engine)
        return WalkForwardService(optimizer, service, strategy_engine).run(
            WalkForwardConfig(
                strategy_id=STRATEGY_ID,
                symbols=[MAIN],
                start=wf_start,
                end=test_end + timedelta(days=2),
                param_grid={"min_close": [10.2, 9.0]},
                objective="total_return",
                train_days=train_days,
                test_days=test_days,
                step_days=400,
                max_workers=1,
                overrides=_CLEAN_OVERRIDES,
                backtest_kwargs=_CLEAN_KWARGS,
            )
        )

    before = _wf()
    assert before["folds"], before.get("skipped")
    first = before["folds"][0]
    assert first["best_params"] is not None

    mutated = [
        {**row, "open": 999.0, "high": 999.0, "low": 999.0, "close": 999.0, "amount": 999.0 * 1000.0}
        if row["date"] > train_end
        else row
        for row in rows
    ]
    _write_klines(data_dir, mutated)
    after = _wf()
    assert after["folds"], after.get("skipped")
    second = after["folds"][0]
    assert second["best_params"] == first["best_params"]
    assert second["is_score"] == first["is_score"]
