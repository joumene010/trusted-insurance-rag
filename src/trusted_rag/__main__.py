"""Command line.

    python -m trusted_rag ask "Quelle est la franchise habitation ?"
    python -m trusted_rag dq-report
    python -m trusted_rag purge-audit
"""

from __future__ import annotations

import argparse
import json
import sys

from . import audit
from .config import Settings
from .ingest import ingest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="trusted_rag")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ask = sub.add_parser("ask", help="ask a question")
    p_ask.add_argument("question")
    p_ask.add_argument("--product", choices=["auto", "habitation"])
    sub.add_parser("dq-report", help="print the ingestion data-quality report")
    p_purge = sub.add_parser("purge-audit", help="delete audit records past the retention period")
    p_purge.add_argument("--days", type=int, default=None)
    args = parser.parse_args(argv)

    settings = Settings()
    if args.cmd == "ask":
        from .graph import Assistant

        ans = Assistant(settings).ask(args.question, args.product)
        print(f"[{ans.status}] {ans.answer}")
        for c in ans.citations:
            print(f"  {c['sid']}: {c['title']} – rév. {c['revision']} ({c['effective_date']}) § {c['section']}")
        print(f"\n{ans.disclosure}")
    elif args.cmd == "dq-report":
        _, report = ingest(settings)
        print(json.dumps(report.as_dict(), indent=2, ensure_ascii=False))
        return 1 if report.rejected else 0
    elif args.cmd == "purge-audit":
        days = args.days if args.days is not None else settings.audit_retention_days
        removed = audit.purge(settings.audit_path, days)
        print(f"{removed} audit record(s) older than {days} days removed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
