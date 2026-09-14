# REBALANCING PREMIUM A-SHARE V1

Status: PHASE 1 AUTHORIZED
Research cutoff: 2026-08-18

## Isolation contract

This research namespace is isolated from all production and frozen research systems.

Hard prohibitions:
- Do not modify S9 specs, engines, or historical outputs.
- Do not write to Forward Evidence or alter any existing Forward OOS records.
- Do not start, stop, reconfigure, or write state for the minute-data downloader.
- Do not modify production databases, production deployments, or DUJI production code.
- Do not mutate historical market data. Historical market data may be read only.

Allowed writes:
- Files under `backend/app/research/rebalancing_premium/`.
- Dedicated test files for this research only.
- Dedicated research result artifacts outside protected/frozen namespaces.

## Phase 1 frozen design

Universe sampling:
- 5,000 high-volatility / low-correlation pairs
- 5,000 random pairs
- 5,000 low-volatility / high-correlation pairs

Strategies:
- BH50
- Daily50
- Weekly50
- Monthly50
- Threshold5
- Threshold10

Cost stress test (one-way bps):
- 0
- 5
- 10
- 20
- 30
- 50

Primary questions:
1. Is net rebalancing premium positive after realistic costs?
2. Is there a stable gradient in which higher volatility and lower correlation correspond to higher rebalancing premium?

Primary metric:
`rebalancing_premium_net = annualized_log_growth_rebalanced_net - annualized_log_growth_buy_and_hold_net`

Required outputs:
- CAGR
- annualized log growth
- annualized volatility
- max drawdown
- Calmar
- Sharpe
- turnover
- trade count
- transaction-cost amount
- worst calendar year
- longest drawdown duration
- terminal wealth
- net rebalancing premium

## Research discipline

No parameter changes may be made because of observed Phase 1 results. Universal Portfolio and BCRP implementation is deferred until Phase 1 passes the frozen falsification criteria.
