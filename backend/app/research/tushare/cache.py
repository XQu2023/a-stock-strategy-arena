"""Research-only Tushare cache. Raw responses and derived results stay separate."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from app.research.tushare.client import sanitize

RAW = "raw"
DERIVED = "derived"
AUDIT = "audit"


def default_cache_root() -> Path:
    # Repo-root data/ is gitignored via data/**. Do not put this under Git.
    return Path(__file__).resolve().parents[4] / "data" / "research" / "tushare"


def cache_key(api_name: str, params: dict[str, Any] | None = None, fields: str = "") -> str:
    payload = {
        "api_name": api_name,
        "params": sanitize(params),
        "fields": fields,
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()


@dataclass
class ResearchCache:
    root: Path
    hits: int = 0
    misses: int = 0

    @classmethod
    def default(cls) -> ResearchCache:
        return cls(default_cache_root())

    def __post_init__(self) -> None:
        for name in (RAW, DERIVED, AUDIT):
            (self.root / name).mkdir(parents=True, exist_ok=True)

    def raw_path(self, key: str) -> Path:
        return self.root / RAW / f"{key}.parquet"

    def meta_path(self, key: str) -> Path:
        return self.root / RAW / f"{key}.meta.json"

    def load_raw(self, key: str) -> pl.DataFrame | None:
        path = self.raw_path(key)
        if not path.exists():
            return None
        return pl.read_parquet(path)

    def store_raw(
        self,
        key: str,
        frame: pl.DataFrame,
        *,
        api_name: str,
        params: dict[str, Any] | None,
        fields: str,
        extra_meta: dict[str, Any] | None = None,
    ) -> None:
        frame.write_parquet(self.raw_path(key))
        meta = {
            "api_name": api_name,
            "params": sanitize(params),
            "fields": fields,
            "row_count": frame.height,
            "stored_at": datetime.now(UTC).isoformat(),
        }
        if extra_meta:
            meta.update(sanitize(extra_meta))
        self.meta_path(key).write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    def load_or_query(
        self,
        query,
        api_name: str,
        params: dict[str, Any] | None = None,
        fields: str = "",
    ) -> pl.DataFrame:
        key = cache_key(api_name, params, fields)
        cached = self.load_raw(key)
        if cached is not None:
            self.hits += 1
            return cached
        self.misses += 1
        frame = query(api_name, params, fields)
        self.store_raw(key, frame, api_name=api_name, params=params, fields=fields)
        return frame

    def write_derived(self, name: str, frame: pl.DataFrame) -> Path:
        path = self.root / DERIVED / f"{name}.parquet"
        frame.write_parquet(path)
        return path

    def write_audit(self, name: str, payload: dict[str, Any]) -> Path:
        path = self.root / AUDIT / f"{name}.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        return path
