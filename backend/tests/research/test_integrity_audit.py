"""研究可信度层对现有回测路径的审计目录。"""
from __future__ import annotations

from app.research.audit import (
    CANONICAL_ENGINE,
    LEGACY_ENGINE,
    canonical_engine,
    list_integrity_bypasses,
)


def test_canonical_engine_is_matrix_strategy_service_not_vectorbt():
    assert canonical_engine() == CANONICAL_ENGINE
    assert "StrategyBacktestService" in CANONICAL_ENGINE
    assert LEGACY_ENGINE == "app.services.backtest.BacktestService"
    assert CANONICAL_ENGINE != LEGACY_ENGINE


def test_audit_covers_signal_fill_exit_and_walkforward():
    bypasses = list_integrity_bypasses()
    stages = {item.stage for item in bypasses}
    engines = {item.engine for item in bypasses}
    assert "signal" in stages
    assert "fill" in stages
    assert "exit" in stages
    assert "stop_loss" in stages
    assert "max_hold" in stages
    assert "walkforward" in stages
    assert "universe" in stages
    assert "adj" in stages
    assert "vectorbt" in engines
    assert "matrix" in engines
    assert any(item.uses_integrity_layer for item in bypasses)
    assert not any(
        item.uses_integrity_layer for item in bypasses if item.engine == "vectorbt"
    )
    assert any(item.path.endswith("BacktestService.run") for item in bypasses)
    assert any("WalkForwardService" in item.path for item in bypasses)
    assert any(item.severity == "P0" for item in bypasses)
