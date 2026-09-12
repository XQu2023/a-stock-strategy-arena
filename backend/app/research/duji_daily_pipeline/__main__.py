"""python -m app.research.duji_daily_pipeline"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.research.duji_daily_pipeline.errors import PipelineStop
from app.research.duji_daily_pipeline.pipeline_v1 import PIPELINE_VERSION, run_pipeline_v1
from app.research.forward_evidence.paths import repo_root


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DUJI Daily Pipeline V1. Production is never automatic.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--session", default=None, help="Audit/catch-up bound YYYY-MM-DD. Does not skip earlier missing sessions.")
    parser.add_argument("--website-repo", default=None, help="Overrides DUJI_WEBSITE_REPO")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    website = Path(args.website_repo).expanduser() if args.website_repo else None
    try:
        receipt = run_pipeline_v1(
            repo=repo_root(),
            website_root=website,
            session=args.session,
            dry_run=bool(args.dry_run),
        )
    except PipelineStop as exc:
        print(json.dumps({"ok": False, "final_status": exc.stop_code, "message": str(exc)}, ensure_ascii=False))
        return 2
    print(
        json.dumps(
            {
                "ok": True,
                "pipeline_version": PIPELINE_VERSION,
                "final_status": receipt.get("final_status"),
                "target_session": receipt.get("target_session"),
                "production_status": receipt.get("production_status"),
                "preview": receipt.get("preview"),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
