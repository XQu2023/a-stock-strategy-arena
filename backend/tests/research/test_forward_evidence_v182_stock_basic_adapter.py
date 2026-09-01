"""V1.8.2 stock_basic members adapter. No live API. No S9 / Practical mutation."""
from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from app.research.forward_evidence.constants import SOURCE_COMPLETE
from app.research.forward_evidence.d0_semantics import reconstruct_universe_from_master
from app.research.forward_evidence.data_provider import SourceSnapshot, SyntheticDataProvider
from app.research.forward_evidence.live_s9 import (
    STOCK_BASIC_UTF8_SCHEMA,
    _members_from_provider,
    stock_basic_frame_from_rows,
)

SESSION = date(2026, 8, 31)
BAD = "002002.SZ"


def _listed_row(i: int) -> dict:
    return {
        "ts_code": f"600{i:03d}.SH",
        "symbol": f"600{i:03d}",
        "name": f"测试{i:03d}",
        "market": "主板",
        "exchange": "SSE",
        "list_status": "L",
        "list_date": "20100101",
        "delist_date": None,
    }


def _root_cause_rows() -> list[dict]:
    rows = [_listed_row(i) for i in range(100)]
    rows.append(
        {
            "ts_code": BAD,
            "symbol": "002002",
            "name": "ST鸿达(退)",
            "market": "主板",
            "exchange": "SZSE",
            "list_status": "D",
            "list_date": "20040625",
            "delist_date": "20240318",
        }
    )
    return rows


def test_default_polars_inference_still_fails_on_root_cause_order() -> None:
    rows = _root_cause_rows()
    assert rows[99]["delist_date"] is None
    assert rows[100]["ts_code"] == BAD
    with pytest.raises(pl.exceptions.ComputeError, match="20240318"):
        pl.DataFrame(rows)


def test_explicit_utf8_frame_keeps_all_rows_and_parses_delist() -> None:
    rows = _root_cause_rows()
    frame = stock_basic_frame_from_rows(rows)
    assert frame.height == 101
    assert dict(frame.schema) == STOCK_BASIC_UTF8_SCHEMA
    assert str(frame.schema["delist_date"]) in {"String", "Utf8"}
    hit = frame.filter(pl.col("ts_code") == BAD)
    assert hit.height == 1
    assert hit["delist_date"][0] == "20240318"


def test_date_objects_normalize_to_yyyymmdd_text() -> None:
    rows = _root_cause_rows()
    rows[100]["list_date"] = date(2004, 6, 25)
    rows[100]["delist_date"] = date(2024, 3, 18)
    frame = stock_basic_frame_from_rows(rows)
    assert frame.height == 101
    hit = frame.filter(pl.col("ts_code") == BAD)
    assert hit["list_date"][0] == "20040625"
    assert hit["delist_date"][0] == "20240318"


def test_members_from_provider_root_cause_fixture() -> None:
    rows = _root_cause_rows()
    provider = SyntheticDataProvider(
        {
            ("stock_basic", SESSION): SourceSnapshot(
                "stock_basic",
                SOURCE_COMPLETE,
                tuple(rows),
            )
        }
    )
    members = _members_from_provider(provider, SESSION)
    assert len(members) == 101
    by = {m.symbol: m for m in members}
    assert BAD in by
    assert by[BAD].delist_date == date(2024, 3, 18)
    assert by[BAD].list_date == date(2004, 6, 25)
    recon = reconstruct_universe_from_master(rows, SESSION)
    assert BAD not in recon["expected_symbols"]
    assert BAD in recon["excluded_already_delisted"]


def test_leftover_08_31_stock_basic_no_silent_drop() -> None:
    path = (
        Path("/Users/user/Desktop/a-stock-strategy-arena")
        / "data"
        / "forward_evidence"
        / "raw"
        / "stock_basic.parquet"
    )
    if not path.is_file():
        pytest.skip("08-31 leftover stock_basic not present")
    raw = pl.read_parquet(path)
    members = _members_from_provider(
        SyntheticDataProvider(
            {
                ("stock_basic", SESSION): SourceSnapshot(
                    "stock_basic",
                    SOURCE_COMPLETE,
                    tuple(raw.to_dicts()),
                )
            }
        ),
        SESSION,
    )
    assert len(members) == raw.height
    by = {m.symbol: m for m in members}
    assert BAD in by
    assert by[BAD].delist_date == date(2024, 3, 18)
    recon = reconstruct_universe_from_master(raw.to_dicts(), SESSION)
    assert recon["universe_count"] == 5551
    assert BAD in recon["excluded_already_delisted"]


def test_s9_practical_and_accepted_sessions_unchanged() -> None:
    root = Path("/Users/user/Desktop/a-stock-strategy-arena")

    def sha(rel: str) -> str:
        return hashlib.sha256((root / rel).read_bytes()).hexdigest()

    assert sha("backend/app/research/arena/selection_arena_v1_spec.json") == (
        "96ee738e43886dd79199b15bc6c966022f8ce53b615726d5115d15cfb77c1cb2"
    )
    assert sha("backend/app/research/arena/selection_engines.py") == (
        "89bc43d14d6a89a248a595a9e56909c7c6ca5a147bf6837e29d8d3367fa338bf"
    )
    assert sha("backend/app/research/arena/s9_practical_v1_information_v1_spec.json") == (
        "efa828eb47548d1e54919fd8f11cc9c2b3e6b17dfafc20f61cf160cfb1303989"
    )
    assert sha("backend/app/research/arena/s9_practical_v1_information.py") == (
        "fba5d70f447eb94cbc117df1b434b46e7fa5858b535f3f99026e900527efe669"
    )
    commits = {
        "2026-08-26": "c5b48e2f4cba2a3321e6fec7cc65ff135921141e42770dc6095acf43de78cab8",
        "2026-08-27": "f3c77bed3e12eb1252ebf2d5351553ef7369ec7126d8fc16081dde5aa823277e",
        "2026-08-28": "84889e295990bc3f7e776aceb0be316c52f5c83fce4eca38868a156aaff4d62d",
        "2026-08-31": "8002c040934aacacc9be0f98f2b5e3f3f6e522b00acf9ec9d0eeaa040044d3a1",
    }
    for day, expected in commits.items():
        path = root / "data" / "forward_evidence" / "sessions" / day / f"FE-{day}" / "COMMIT.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    assert not (root / "data" / "forward_evidence" / "sessions" / "2026-09-02").exists()
