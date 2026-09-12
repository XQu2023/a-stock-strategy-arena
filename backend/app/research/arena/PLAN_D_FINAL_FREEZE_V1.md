# PLAN D Final Freeze V1

Historical A-share minute dataset freeze for SCE-A1C2R6R / PLAN D.

- Requests: **86,880**
- Range: **2017-01-03 → 2026-08-18**
- Research cutoff: 2026-08-18
- Forward OOS start: 2026-08-19 (untouched; returns not inspected)
- PLAN hash: `1f312ff68016dd6a9dde24ea8e0d93ee1bea85c8b58046bd237fdf5b90822f9b`
- Branch at freeze: `strategy-arena-v1`
- HEAD before freeze: `d23d590da6b80b7138ff092a424f0749c4175b1e`

## Final accounting

| Status | Count |
| --- | ---: |
| COMPLETE | 81,978 |
| QUALITY_FLAGGED | 4,868 |
| EXPECTED_TERMINAL_NO_BAR | 18 |
| QUARANTINED | 6 |
| UNRESOLVED_MISSING_SESSION | 4 |
| RETRYABLE_FAILURE | 0 |
| FINAL_FAILURE | 6 |
| OTHER | 0 |
| **Sum** | **86,880** |

Ledgers: 86,880 present, 0 missing.  
Parquet: 86,870 present, 10 missing (6 FINAL_FAILURE + 4 frozen unresolved).  
Unexplained missing: **0**.

`QUALITY_FLAGGED`, `QUARANTINED`, `UNRESOLVED_MISSING_SESSION`, and `FINAL_FAILURE` are explicit lifecycle evidence.  
`dataset_auditable = true` does **not** mean all requests are COMPLETE.

## Known provider-gap policies

| Policy | Hits |
| --- | ---: |
| BJ_KNOWN_PROVIDER_GAP_2024_11_28_V1 | 22 |
| BJ_EARLY_HISTORY_PROVIDER_COVERAGE_GAP_V1 | 15 |
| BJ_POST_CLOSE_PROVIDER_ROWS_V1 | 768 |
| BJ_PROVIDER_SPLIT_24_V1 tagged | 745 |
| BJ_PROVIDER_SPLIT_APPLIED | 82 |

Synthetic rows created: **0**. Known gaps remain explicit.

## Exception registry

Quarantined (6): `A1C1B-D-003502`, `003928`, `004855`, `086382`, `086639`, `086810`.

Frozen unresolved (4, 0 API): `A1C1B-D-086235`, `086542`, `086647`, `086648`.

Final failure (6): `A1C1B-D-041083`, `049743`, `055476`, `056694`, `067627`, `071827`.

## Declaration

Dataset auditable. Manifest complete. Ledger complete. Accounting balanced.  
Forward boundary violation: no. Forward OOS untouched.  
Safe for historical research. Safe to freeze PLAN D.
