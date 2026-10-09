"""python -m app.research.duji_auto_daily_v1"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.research.duji_runtime_roots_v1 import apply_runtime_roots

apply_runtime_roots()

from app.research.duji_auto_daily_v1.orchestrator import run_auto_daily
from app.research.duji_auto_daily_v1.status import format_status
from app.research.forward_evidence.paths import repo_root


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DUJI auto daily scheduler. Invokes official duji-daily only.")
    parser.add_argument("--simulate", action="store_true", help="Decide and record a simulated invoke. Never calls Production.")
    parser.add_argument("--probe", action="store_true", help="Harmless TCC/runtime probe. Does not invoke duji-daily.")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--log-dir", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = repo_root()
    if args.probe:
        from app.research.duji_auto_daily_v1.probe import run_probe

        print(run_probe(root), flush=True)
        return 0
    if args.status:
        print(format_status(root), flush=True)
        return 0
    receipt = run_auto_daily(
        repo=root,
        simulate=bool(args.simulate),
        log_dir=Path(args.log_dir).expanduser() if args.log_dir else None,
    )
    print(
        f"DUJI AUTO DAILY\n"
        f"Decision           {receipt.get('decision')}\n"
        f"Invoked            {'YES' if receipt.get('invoked') else 'NO'}\n"
        f"FINAL_STATUS       {receipt.get('final_status')}",
        flush=True,
    )
    if str(receipt.get("final_status") or "").startswith("SKIP_"):
        return 0
    return 0 if receipt.get("invoked") else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
