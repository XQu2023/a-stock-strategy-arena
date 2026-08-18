"""现有回测路径相对研究可信度层的集成审计。

第一轮不重写这些路径、只标记哪些地方仍会绕过 Historical Universe /
Tradability Engine / Point-in-Time Guard。Strategy Arena 的规范引擎是
matrix/custom BacktestEngine、而不是 vectorbt BacktestService。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

EngineId = Literal["matrix", "panel", "vectorbt", "walkforward", "indicators", "universe"]
Stage = Literal[
    "signal",
    "order",
    "fill",
    "exit",
    "stop_loss",
    "max_hold",
    "walkforward",
    "universe",
    "adj",
    "metadata",
]
Severity = Literal["P0", "P1", "P2"]

CANONICAL_ENGINE = "app.backtest.strategy.StrategyBacktestService"
LEGACY_ENGINE = "app.services.backtest.BacktestService"


@dataclass(frozen=True)
class IntegrityBypass:
    path: str
    stage: Stage
    engine: EngineId
    issue: str
    severity: Severity
    uses_integrity_layer: bool = False


_BYPASSES: tuple[IntegrityBypass, ...] = (
    IntegrityBypass(
        path="app.services.backtest.BacktestService.run",
        stage="fill",
        engine="vectorbt",
        issue=(
            "旧 vectorbt 信号回测仍由 /api/backtest/run 暴露。不检查涨跌停、停牌、"
            "成交量、上市退市边界或 HistoricalUniverse、成交口径与 matrix 引擎不同。"
        ),
        severity="P0",
    ),
    IntegrityBypass(
        path="app.services.backtest.BacktestService.run",
        stage="exit",
        engine="vectorbt",
        issue=(
            "vectorbt 用信号 shift 近似 open_t+1、max_hold 用强制 exit 近似."
            "卖出失败时不会保留持仓到下一可交易日。"
        ),
        severity="P0",
    ),
    IntegrityBypass(
        path="app.backtest.strategy.StrategyBacktestService",
        stage="universe",
        engine="matrix",
        issue=(
            "canonical 已通过 UniverseProvider.resolve_canonical_symbols 并入 kline 中"
            "但不在当前 instruments 快照的退市名,并用 HistoricalUniverse 遮罩未上市/已退市日."
            "真实 list/delist/ST 主数据仍缺失时只能 kline 推断或 fail-closed,不能伪造."
        ),
        severity="P2",
        uses_integrity_layer=True,
    ),
    IntegrityBypass(
        path="app.backtest.engine.BacktestEngine.simulate_portfolio",
        stage="fill",
        engine="panel",
        issue=(
            "simulate_portfolio 已改为 build_market_matrix + TradabilityEngine."
            "simulate_portfolio_legacy 仍走内联 _can_buy/_can_sell."
        ),
        severity="P2",
        uses_integrity_layer=True,
    ),
    IntegrityBypass(
        path="app.backtest.engine.BacktestEngine._simulate_matrix_candidates",
        stage="fill",
        engine="matrix",
        issue=(
            "matrix 候选与账户撮合的 buy/sell/stop/max_hold 已走 TradabilityEngine."
            "默认 fill_policy=conservative:一字涨停或 close_t 填在涨停价均禁买."
        ),
        severity="P2",
        uses_integrity_layer=True,
    ),
    IntegrityBypass(
        path="app.backtest.matrix._write_tradable_matrix",
        stage="fill",
        engine="matrix",
        issue=(
            "直载 parquet 与 panel _tradable_matrix 均要求 volume>0,open=high=0 为停牌."
            "volume<=0 即使 OHLC 有振幅也不可成交."
        ),
        severity="P2",
        uses_integrity_layer=True,
    ),
    IntegrityBypass(
        path="app.backtest.engine.BacktestEngine.simulate_portfolio",
        stage="stop_loss",
        engine="panel",
        issue=(
            "止损/止盈/移动止损在可卖出检查之前看当日 OHLC.若当日跌停一字、"
            "_try_close 会 pending_exit 并保留持仓、但未调用 TradabilityEngine。"
        ),
        severity="P2",
    ),
    IntegrityBypass(
        path="app.backtest.engine.BacktestEngine.simulate_portfolio",
        stage="max_hold",
        engine="panel",
        issue="到期/end 退出同样走内联 _can_sell.不可卖时 pending、但未接入 integrity layer。",
        severity="P2",
    ),
    IntegrityBypass(
        path="app.backtest.walkforward.WalkForwardService._prepare_shared_matrix",
        stage="walkforward",
        engine="walkforward",
        issue=(
            "共享矩阵仍覆盖 train_start 到 test_end,OOS 行在内存中."
            "IS run 会按 config.end=train_end 做 PIT 复权,不再用 test_end 改写 IS close."
        ),
        severity="P2",
        uses_integrity_layer=True,
    ),
    IntegrityBypass(
        path="app.indicators.pipeline._apply_adj_factor",
        stage="adj",
        engine="indicators",
        issue=(
            "enriched parquet 仍按全样本因子写 adj close."
            "canonical 回测改为 raw OHLCV + DataView.as_of(cutoff) 前复权,不直接用泄漏 close."
        ),
        severity="P1",
        uses_integrity_layer=True,
    ),
    IntegrityBypass(
        path="app.indicators.pipeline.compute_limit_signals",
        stage="metadata",
        engine="indicators",
        issue=(
            "用当前 instruments.name 生成 _is_st、并套用到全部历史交易日。"
            "当前 *ST 名称会倒灌到摘帽之前、ETF 若名称含 ST 也可能被误判。"
        ),
        severity="P1",
    ),
    IntegrityBypass(
        path="app.backtest.matrix.write_numpy_price_limit_matrix",
        stage="metadata",
        engine="matrix",
        issue=(
            "直载缓存仍可用当前 names 生成 ST 涨跌停."
            "canonical finalize 会清空 names,按板块默认幅度重建 lock,避免当前 *ST 倒灌."
            "历史 ST 区间 unknown 时 TradabilityEngine 记录 st_status=unknown,用板块默认而不是 5%."
        ),
        severity="P2",
        uses_integrity_layer=True,
    ),
    IntegrityBypass(
        path="app.services.instrument_sync.sync_instruments",
        stage="universe",
        engine="universe",
        issue=(
            "股票维表只同步当前 get_instruments 快照、写入 listing_date 与 as_of=today、"
            "没有 delist_date 与历史 ST 区间。退市股不会进入历史股票池。"
        ),
        severity="P0",
    ),
    IntegrityBypass(
        path="app.services.index_sync.sync_index_instruments",
        stage="universe",
        engine="universe",
        issue="ETF 维表通常只有 symbol/name/code/asset_type、缺少 list_date/delist_date。",
        severity="P0",
    ),
    IntegrityBypass(
        path="app.jobs.daily_pipeline._resolve_universe",
        stage="universe",
        engine="universe",
        issue="日更股票池来自自选和当前池、不是 HistoricalUniverse.as_of。",
        severity="P1",
    ),
    IntegrityBypass(
        path="app.backtest.strategy.StrategyBacktestService.prepare_matrix_optimization",
        stage="signal",
        engine="matrix",
        issue=(
            "共享 covering 矩阵只切到 raw OHLCV,不按 covering_end 做 PIT 复权."
            "run() 按 config.end finalize,IS 训练窗口不会被 OOS 除权因子改写."
        ),
        severity="P2",
        uses_integrity_layer=True,
    ),
)


def list_integrity_bypasses() -> tuple[IntegrityBypass, ...]:
    return _BYPASSES


def canonical_engine() -> str:
    return CANONICAL_ENGINE


def legacy_engine() -> str:
    return LEGACY_ENGINE
