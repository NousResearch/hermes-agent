"""Offline planning example; compares estimates without running workloads."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from math import ceil
from typing import Literal


@dataclass(frozen=True)
class Estimates:
    required_gib: Decimal
    local_free_gib: Decimal
    local_queue_s: int
    local_run_s: int
    remote_setup_s: int
    remote_run_s: int
    remote_usd_per_hour: Decimal
    budget_usd: Decimal
    privacy: Literal["public", "private", "unknown"]


def _quantity(text: str) -> Decimal:
    if not re.fullmatch(r"[0-9]{1,9}(?:\.[0-9]{1,6})?", text):
        raise argparse.ArgumentTypeError(
            "expected a nonnegative decimal (up to 9 whole and 6 fractional digits)"
        )
    return Decimal(text)


def _required_gib(text: str) -> Decimal:
    value = _quantity(text)
    if not value:
        raise argparse.ArgumentTypeError("required memory must be greater than zero")
    return value


def _seconds(text: str) -> int:
    if not re.fullmatch(r"[0-9]{1,9}", text):
        raise argparse.ArgumentTypeError("expected nonnegative whole seconds (up to 9 digits)")
    return int(text)


def _budget(text: str) -> Decimal:
    value = _quantity(text)
    if value % Decimal("0.01"):
        raise argparse.ArgumentTypeError("budget must be in whole cents")
    return value


def _parse(argv: list[str] | None) -> Estimates:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--required-gib", type=_required_gib, required=True)
    parser.add_argument("--local-free-gib", type=_quantity, required=True)
    parser.add_argument("--local-queue-s", type=_seconds, required=True)
    parser.add_argument("--local-run-s", type=_seconds, required=True)
    parser.add_argument("--remote-setup-s", type=_seconds, required=True)
    parser.add_argument("--remote-run-s", type=_seconds, required=True)
    parser.add_argument("--remote-usd-per-hour", type=_quantity, required=True)
    parser.add_argument("--budget-usd", type=_budget, required=True)
    parser.add_argument("--privacy", choices=("public", "private", "unknown"), default="unknown")
    return Estimates(**vars(parser.parse_args(argv)))


def main(argv: list[str] | None = None) -> None:
    estimate = _parse(argv)
    local_fits = estimate.required_gib <= estimate.local_free_gib
    local_s = estimate.local_queue_s + estimate.local_run_s
    remote_s = estimate.remote_setup_s + estimate.remote_run_s
    fit = "fits" if local_fits else "does not fit"
    print("Dry run only: supplied estimates, no execution or charges.")
    print(
        f"Local: {fit} ({estimate.required_gib:f} GiB required, "
        f"{estimate.local_free_gib:f} GiB available); {local_s} s "
        f"({estimate.local_queue_s} s queue + {estimate.local_run_s} s run)"
    )

    choice = "local" if local_fits else "defer"
    if estimate.privacy != "public":
        print(f"Remote: ineligible (privacy is {estimate.privacy}; requires explicit public)")
    else:
        # Use exact arithmetic so a fractional cent never rounds down into budget.
        hourly_cents = Fraction(estimate.remote_usd_per_hour) * 100
        cost_cents = ceil(hourly_cents * remote_s / 3600)
        cost = Decimal(cost_cents).scaleb(-2)
        within_budget = cost <= estimate.budget_usd
        print(
            f"Remote: {remote_s} s; estimated ${cost:.2f} at "
            f"${estimate.remote_usd_per_hour:f}/h (budget ${estimate.budget_usd:.2f}); "
            f"{estimate.remote_setup_s} s setup + {estimate.remote_run_s} s run; "
            f"{'within' if within_budget else 'over'} budget"
        )
        if within_budget and (not local_fits or remote_s < local_s):
            choice = "remote"
    print(f"Preview: {choice}")


if __name__ == "__main__":
    main()
