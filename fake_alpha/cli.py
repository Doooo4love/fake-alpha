"""Command line entry point: python -m fake_alpha returns.csv --trials 200"""

from __future__ import annotations

import argparse
import json
import sys

from .audit import audit_csv, render_markdown


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fake-alpha",
        description="Audit a backtest return series for the usual ways it lies to you.",
    )
    parser.add_argument("csv", help="CSV with a return column (decimal, e.g. 0.012 = +1.2%)")
    parser.add_argument(
        "--trials", type=int, default=1,
        help="how many strategy variants you tried before picking this one (be honest)",
    )
    parser.add_argument(
        "--periods-per-year", type=float, default=365,
        help="365 for daily crypto, 252 for daily equities, 12 for monthly (default 365)",
    )
    parser.add_argument(
        "--percent", action="store_true",
        help="returns are in percent (1.2 means +1.2%%) instead of decimals",
    )
    parser.add_argument("--format", choices=("md", "json"), default="md")
    parser.add_argument("--out", help="write the report to this file instead of stdout")
    args = parser.parse_args(argv)

    try:
        result = audit_csv(
            args.csv,
            periods_per_year=args.periods_per_year,
            trials=args.trials,
            percent=args.percent,
        )
    except (OSError, ValueError) as exc:
        print(f"fake-alpha: {exc}", file=sys.stderr)
        return 2

    text = (
        json.dumps(result.to_dict(), indent=2)
        if args.format == "json"
        else render_markdown(result)
    )
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    else:
        print(text)
    # Exit code doubles as a CI gate: a failing audit fails the build.
    return 0 if result.score >= 65 else 1


if __name__ == "__main__":
    raise SystemExit(main())
