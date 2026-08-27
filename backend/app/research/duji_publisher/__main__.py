"""CLI: read-only by default. Pass --write to emit public snapshots."""
from __future__ import annotations

import argparse
import json
import sys

from app.research.duji_publisher.errors import PublisherError
from app.research.duji_publisher.publisher import publish


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Duji Publisher V0 (read-only by default)")
    parser.add_argument("--write", action="store_true", help="write dated snapshots and latest.json")
    parser.add_argument("--as-of", dest="as_of", default=None, help="single session date YYYY-MM-DD")
    args = parser.parse_args(argv)
    try:
        result = publish(as_of_session=args.as_of, write=bool(args.write))
    except PublisherError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    summary = {
        "ok": True,
        "write": result["write"],
        "as_of": [row["as_of_session"] for row in result["snapshots"]],
        "today_counts": {row["as_of_session"]: len(row["today_signal_ids"]) for row in result["snapshots"]},
        "signal_counts": {row["as_of_session"]: len(row["signals"]) for row in result["snapshots"]},
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
