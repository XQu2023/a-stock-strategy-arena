"""T-day universe from the stock_basic master table. Not a historical snapshot."""
from __future__ import annotations

from datetime import date
from typing import Any

from app.research.forward_evidence.constants import SOURCE_COMPLETE, UNIVERSE_MODE_MASTER
from app.research.forward_evidence.d0_semantics import (
    DELIST_LISTED_IFF,
    LIST_INCLUDED_IFF,
    reconstruct_universe_from_master,
)
from app.research.forward_evidence.data_provider import SourceSnapshot
from app.research.forward_evidence.hashes import sha256_canonical

# Equivalent to D0: exclude when delist_date is present and T >= delist_date.
DELIST_RULE = "EXCLUDE_WHEN_DELIST_DATE_LE_T"
DELIST_BOUNDARY = "delist_date == T is excluded (T < delist_date or delist_date empty)"


def build_asof_universe(session_date: date, stock_basic: SourceSnapshot) -> dict[str, Any]:
    if stock_basic.status != SOURCE_COMPLETE:
        return {
            "expected_symbols": [],
            "excluded_not_yet_listed": [],
            "excluded_already_delisted": [],
            "excluded_unknown_list_date": [],
            "malformed_symbols": [],
            "universe_count": 0,
            "snapshot_hash": sha256_canonical({"status": stock_basic.status, "rows": []}),
            "asof_ok": False,
            "reason": stock_basic.reason or "STOCK_BASIC_NOT_COMPLETE",
            "delist_rule": DELIST_RULE,
            "universe_mode": UNIVERSE_MODE_MASTER,
            "list_status_used": False,
            "historical_snapshot": False,
        }
    recon = reconstruct_universe_from_master(list(stock_basic.rows), session_date)
    payload = {
        "expected_symbols": recon["expected_symbols"],
        "excluded_not_yet_listed": recon["excluded_not_yet_listed"],
        "excluded_already_delisted": recon["excluded_already_delisted"],
        "excluded_unknown_list_date": recon["excluded_unknown_list_date"],
        "malformed_symbols": recon["excluded_malformed"],
        "universe_count": recon["universe_count"],
        "snapshot_hash": sha256_canonical(
            {
                "session_date": session_date.isoformat(),
                "mode": UNIVERSE_MODE_MASTER,
                "rows": sorted(
                    (
                        str(row.get("ts_code") or ""),
                        str(row.get("list_date") or ""),
                        str(row.get("delist_date") or ""),
                    )
                    for row in stock_basic.rows
                ),
            }
        ),
        "asof_ok": True,
        "reason": "",
        "delist_rule": DELIST_RULE,
        "delist_boundary": DELIST_BOUNDARY,
        "list_rule": LIST_INCLUDED_IFF,
        "universe_mode": UNIVERSE_MODE_MASTER,
        "list_status_used": False,
        "historical_snapshot": False,
        "d_status_without_delist_date": recon["d_status_without_delist_date"],
    }
    return payload
