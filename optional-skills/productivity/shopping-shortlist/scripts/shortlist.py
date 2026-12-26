#!/usr/bin/env python3
"""Opt-in, profile-local shopping shortlist (stdlib only, no network).

Each record is one exact variant at one seller with an observed all-in price, the time it was
observed, the person's original reasons, trade-offs and notes. Records live in
``$HERMES_HOME/shopping-shortlist/shortlist.json`` so a later chat (a new process) can reopen
them. Nothing is stored until ``enable`` runs, two variants are never merged, and nothing here
creates a price watch, sends a message or buys anything.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import sys
import tempfile
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

VERSION = 1
DEFAULT_STALE_DAYS = 3
FOOTER = (
    "Draft only: not sent to anyone. No price watch, alert or purchase was started; "
    "creating a watch is a separate choice that needs the user's approval."
)


class ShortlistError(Exception):
    """A user-facing refusal; ``code`` is the process exit status."""

    def __init__(self, message: str, code: int = 2):
        super().__init__(message)
        self.code = code


def store_path() -> Path:
    home = os.environ.get("HERMES_HOME") or str(Path.home() / ".hermes")
    return Path(home) / "shopping-shortlist" / "shortlist.json"


def _now() -> datetime:
    return datetime.now(UTC).replace(microsecond=0)


def _parse_time(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ShortlistError(f"not an ISO date/time: {value!r}") from exc
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _money(value: str | None, label: str) -> str:
    if value in (None, ""):
        raise ShortlistError(f"{label} is required; specify 0 only if confirmed")
    try:
        amount = Decimal(str(value))
    except InvalidOperation as exc:
        raise ShortlistError(f"{label} is not a number: {value!r}") from exc
    if not amount.is_finite() or amount.adjusted() > 20:
        raise ShortlistError(f"{label} must be a finite monetary amount within range")
    if amount < 0:
        raise ShortlistError(f"{label} cannot be negative")
    return str(amount.quantize(Decimal("0.01")))


def _clean_url(url: str | None) -> str:
    """Keep scheme, host and path only: query strings and fragments carry session/affiliate tokens."""
    if not url:
        return ""
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ShortlistError(f"URL must be http(s): {url!r}")
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


def _key(text: str) -> str:
    return " ".join(text.split()).casefold()


def load(require_enabled: bool = True) -> dict:
    path = store_path()
    if not path.exists():
        if require_enabled:
            raise ShortlistError(
                "The shopping shortlist is off for this profile. Ask the user first, then run `enable`.", 3
            )
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ShortlistError(f"cannot read {path}: {exc}") from exc
    if data.get("version") != VERSION or not isinstance(data.get("items"), list):
        raise ShortlistError(f"{path} is not a version {VERSION} shortlist")
    return data


def save(data: dict) -> None:
    path = store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".shortlist-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def find(data: dict, item_id: str) -> dict:
    for item in data["items"]:
        if item["id"] == item_id:
            return item
    raise ShortlistError(f"no shortlist item {item_id!r}; run `list`", 4)


def _history(item: dict, as_of: datetime) -> list[dict]:
    return sorted((o for o in item["observations"] if _parse_time(o["observed_at"]) <= as_of),
                  key=lambda o: _parse_time(o["observed_at"]))


def _earlier(row: dict) -> list[str]:
    return [f"{o['observed_at']}: {all_in(o)} {o['currency']} all-in" for o in row["observations"][:-1]]


def all_in(obs: dict) -> Decimal:
    return sum((Decimal(obs[k]) for k in ("price", "shipping", "tax")), Decimal(0))


def _observation(args: argparse.Namespace) -> dict:
    observed = _parse_time(args.observed_at) if args.observed_at else _now()
    return {
        "price": _money(args.price, "price"),
        "shipping": _money(args.shipping, "shipping"),
        "tax": _money(args.tax, "tax"),
        "currency": args.currency.upper(),
        "observed_at": observed.isoformat(),
        "source_url": _clean_url(args.url),
    }


def cmd_enable(_args: argparse.Namespace) -> str:
    if store_path().exists():
        load()
        return f"Shortlist already on: {store_path()}"
    save({"version": VERSION, "enabled_at": _now().isoformat(), "next_id": 1, "items": []})
    return f"Shortlist on for this profile: {store_path()}"


def cmd_status(_args: argparse.Namespace) -> str:
    data = load(require_enabled=False)
    if not data:
        return f"Shortlist off (nothing stored). Store would be: {store_path()}"
    return f"Shortlist on: {len(data['items'])} item(s) in {store_path()}"


def cmd_add(args: argparse.Namespace) -> str:
    data = load()
    for field in ("product", "variant", "seller", "why"):
        if not getattr(args, field).strip():
            raise ShortlistError(f"--{field} is required and cannot be blank")
    ident = (_key(args.product), _key(args.variant), _key(args.seller))
    for item in data["items"]:
        if (_key(item["product"]), _key(item["variant"]), _key(item["seller"])) == ident:
            raise ShortlistError(
                f"{item['id']} already holds this exact variant at this seller; use `reprice {item['id']}` or `note`.",
                5,
            )
    item_id = f"s{data['next_id']}"
    data["next_id"] += 1
    data["items"].append(
        {
            "id": item_id,
            "product": args.product.strip(),
            "variant": args.variant.strip(),
            "seller": args.seller.strip(),
            "rationale": args.why.strip(),
            "pros": [p.strip() for p in args.pro if p.strip()],
            "cons": [c.strip() for c in args.con if c.strip()],
            "notes": [{"at": _now().isoformat(), "text": args.note.strip()}] if args.note else [],
            "added_at": _now().isoformat(),
            "observations": [_observation(args)],
        }
    )
    save(data)
    return f"Saved {item_id}: {args.product.strip()} / {args.variant.strip()} at {args.seller.strip()}"


def cmd_reprice(args: argparse.Namespace) -> str:
    data = load()
    item = find(data, args.id)
    obs = _observation(args)
    prior = _history(item, _parse_time(obs["observed_at"]))
    if prior and not obs["source_url"]:
        obs["source_url"] = prior[-1]["source_url"]
    item["observations"].append(obs)
    save(data)
    return f"{item['id']} repriced: {all_in(obs)} {obs['currency']} all-in at {obs['observed_at']}"


def cmd_note(args: argparse.Namespace) -> str:
    data = load()
    item = find(data, args.id)
    item["notes"].append({"at": _now().isoformat(), "text": args.text.strip()})
    save(data)
    return f"Note added to {item['id']}"


def cmd_remove(args: argparse.Namespace) -> str:
    data = load()
    item = find(data, args.id)
    data["items"].remove(item)
    save(data)
    return f"Removed {item['id']}"


def cmd_forget(args: argparse.Namespace) -> str:
    if not args.yes:
        raise ShortlistError("`forget` deletes every saved item; rerun with --yes after the user confirms")
    path = store_path()
    path.unlink(missing_ok=True)
    return f"Shortlist off; deleted {path}"


def _rows(data: dict, ids: list[str], as_of: datetime, stale_days: float, *, listing: bool = False) -> list[dict]:
    chosen = [find(data, i) for i in ids] if ids else list(data["items"])
    rows = []
    for item in chosen:
        history = _history(item, as_of)
        if not history and listing:
            rows.append({**{k: item[k] for k in ("id", "product", "variant", "seller")},
                         "status": "no_quote_as_of", "observations": [], "price_history": 0, "all_in": None})
            continue
        if not history:
            raise ShortlistError(f"{item['id']}: no price observed by {as_of.isoformat()}; check the date or select other IDs")
        obs = history[-1]
        age = (as_of - _parse_time(obs["observed_at"])).total_seconds() / 86400
        rows.append(
            {
                **{k: item[k] for k in ("id", "product", "variant", "seller", "rationale", "pros", "cons", "notes")},
                "all_in": str(all_in(obs)),
                "price": obs["price"],
                "shipping": obs["shipping"],
                "tax": obs["tax"],
                "currency": obs["currency"],
                "observed_at": obs["observed_at"],
                "age_days": round(age, 1),
                "stale": age > stale_days,
                "source_url": obs["source_url"],
                "price_history": len(history),
                "observations": history,
            }
        )
    return rows


def _summary(rows: list[dict]) -> list[str]:
    lines = []
    stale = [r["id"] for r in rows if r["stale"]]
    if stale:
        lines.append(f"Stale prices (re-check before deciding): {', '.join(stale)}")
    fresh = [r for r in rows if not r["stale"]]
    currencies = {r["currency"] for r in fresh}
    if len(currencies) == 1 and fresh:
        best = min(fresh, key=lambda r: Decimal(r["all_in"]))
        lines.append(f"Lowest fresh all-in price: {best['id']} ({best['all_in']} {best['currency']})")
    elif len(currencies) > 1:
        lines.append("Fresh prices are in different currencies; no lowest price is claimed.")
    return lines


def render_markdown(rows: list[dict], as_of: datetime, stale_days: float) -> str:
    out = [
        "# Shopping shortlist comparison (draft)",
        "",
        f"As of {as_of.isoformat()}; a price older than {stale_days:g} days is marked STALE.",
        "Each row is one exact variant at one seller; rows are never combined.",
        "",
        "| ID | Product | Exact variant | Seller | All-in price | Observed | Price age |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        age = f"{r['age_days']:g} d" + (" STALE" if r["stale"] else "")
        cells = [r["id"], r["product"], r["variant"], r["seller"], f"{r['all_in']} {r['currency']}", r["observed_at"], age]
        out.append("| " + " | ".join(c.replace("|", "/") for c in cells) + " |")
    out.append("")
    out.extend(f"- {line}" for line in _summary(rows))
    for r in rows:
        out += ["", f"## {r['id']}: {r['product']} / {r['variant']} at {r['seller']}", ""]
        out.append(f"- Why it is on the list (original): {r['rationale']}")
        out.append(f"- Price: {r['price']} + shipping {r['shipping']} + tax {r['tax']} = {r['all_in']} {r['currency']}")
        out.extend(f"- Earlier price: {line}" for line in _earlier(r))
        if r["pros"]:
            out.append(f"- Pros: {'; '.join(r['pros'])}")
        if r["cons"]:
            out.append(f"- Trade-offs: {'; '.join(r['cons'])}")
        for note in r["notes"]:
            out.append(f"- Note ({note['at'][:10]}): {note['text']}")
        if r["source_url"]:
            out.append(f"- Seen at: {r['source_url']}")
    out += ["", f"_{FOOTER}_", ""]
    return "\n".join(out)


def render_html(rows: list[dict], as_of: datetime, stale_days: float) -> str:
    e = html.escape
    body = []
    for r in rows:
        extra = "".join(f"<li>Note ({e(n['at'][:10])}): {e(n['text'])}</li>" for n in r["notes"])
        if r["pros"]:
            extra = f"<li>Pros: {e('; '.join(r['pros']))}</li>" + extra
        if r["cons"]:
            extra += f"<li>Trade-offs: {e('; '.join(r['cons']))}</li>"
        if r["source_url"]:
            extra += f'<li><a href="{e(r["source_url"])}" rel="noreferrer">Listing</a></li>'
        extra += "".join(f"<li>Earlier price: {e(line)}</li>" for line in _earlier(r))
        badge = ' <strong class="stale">STALE</strong>' if r["stale"] else ""
        body.append(
            f"<tr><td>{e(r['id'])}</td><td>{e(r['product'])}</td><td>{e(r['variant'])}</td><td>{e(r['seller'])}</td>"
            f"<td>{e(r['all_in'])} {e(r['currency'])}<br><small>{e(r['price'])} + {e(r['shipping'])} ship + "
            f"{e(r['tax'])} tax</small></td><td>{e(r['observed_at'])}<br><small>{r['age_days']:g} d{badge}</small></td>"
            f"<td><p>{e(r['rationale'])}</p><ul>{extra}</ul></td></tr>"
        )
    summary = "".join(f"<li>{e(line)}</li>" for line in _summary(rows))
    return (
        "<!doctype html><html><head><meta charset=\"utf-8\"><title>Shopping shortlist comparison (draft)</title>"
        "<style>body{font:15px system-ui,sans-serif;margin:24px;color:#1b1b1b}table{border-collapse:collapse;width:100%}"
        "td,th{border:1px solid #bbb;padding:6px 8px;vertical-align:top;text-align:left}th{background:#eee}"
        ".stale{color:#a40000}footer{margin-top:16px;font-style:italic}</style></head><body>"
        f"<h1>Shopping shortlist comparison (draft)</h1><p>As of {e(as_of.isoformat())}; a price older than "
        f"{stale_days:g} days is marked STALE. Each row is one exact variant at one seller; rows are never combined.</p>"
        "<table><tr><th>ID</th><th>Product</th><th>Exact variant</th><th>Seller</th><th>All-in price</th>"
        f"<th>Observed</th><th>Why, trade-offs, notes</th></tr>{''.join(body)}</table><ul>{summary}</ul>"
        f"<footer>{e(FOOTER)}</footer></body></html>\n"
    )


def _as_of(args: argparse.Namespace) -> datetime:
    if not math.isfinite(args.stale_days) or args.stale_days < 0:
        raise ShortlistError("stale days must be finite and nonnegative")
    return _parse_time(args.as_of) if args.as_of else _now()


def cmd_list(args: argparse.Namespace) -> str:
    data = load()
    rows = _rows(data, [], _as_of(args), args.stale_days, listing=True)
    if args.json:
        return json.dumps(rows, indent=2, ensure_ascii=False)
    if not rows:
        return "Shortlist is empty."
    lines = []
    for r in rows:
        if r.get("status") == "no_quote_as_of":
            lines.append(f"{r['id']}  {r['product']} / {r['variant']} at {r['seller']}: no price observed by this date")
            continue
        flag = " STALE" if r["stale"] else ""
        lines.append(
            f"{r['id']}  {r['product']} / {r['variant']} at {r['seller']}: "
            f"{r['all_in']} {r['currency']} all-in ({r['age_days']:g} d old{flag})"
        )
    return "\n".join(lines)


def cmd_compare(args: argparse.Namespace) -> str:
    data = load()
    if args.ids and args.all:
        raise ShortlistError("choose item IDs or --all, not both")
    if not args.ids and not args.all:
        raise ShortlistError("name the item IDs to compare (see `list`), or pass --all")
    as_of = _as_of(args)
    rows = _rows(data, [] if args.all else args.ids, as_of, args.stale_days)
    if args.json:
        text = json.dumps({"as_of": as_of.isoformat(), "items": rows, "summary": _summary(rows), "footer": FOOTER}, indent=2)
    elif args.out and args.out.lower().endswith((".html", ".htm")):
        text = render_html(rows, as_of, args.stale_days)
    else:
        text = render_markdown(rows, as_of, args.stale_days)
    if args.out:
        fd = os.open(args.out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as draft:
            draft.write(text)
        return f"Comparison draft written to {args.out} (not sent)"
    return text


def _price_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--price", required=True, help="item price as listed")
    parser.add_argument("--shipping", help="required for every observation; use 0 only if confirmed")
    parser.add_argument("--tax", help="required for every observation; use 0 only if confirmed")
    parser.add_argument("--currency", required=True, help="ISO code, e.g. USD")
    parser.add_argument("--observed-at", help="ISO time the price was seen (default: now)")
    parser.add_argument("--url", help="listing URL; query string and fragment are dropped")


def _view_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--as-of", help="ISO time to judge staleness against (default: now)")
    parser.add_argument("--stale-days", type=float, default=DEFAULT_STALE_DAYS)
    parser.add_argument("--json", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("enable", help="turn the shortlist on for this profile (after the user opts in)")
    sub.add_parser("status")
    add = sub.add_parser("add", help="save one exact variant at one seller")
    for name in ("product", "variant", "seller"):
        add.add_argument(f"--{name}", required=True)
    add.add_argument("--why", required=True, help="the person's reason for considering it, in their words")
    add.add_argument("--pro", action="append", default=[])
    add.add_argument("--con", action="append", default=[], help="a trade-off")
    add.add_argument("--note")
    _price_args(add)
    rep = sub.add_parser("reprice", help="record a newer observed price (rationale untouched)")
    rep.add_argument("id")
    _price_args(rep)
    note = sub.add_parser("note", help="append a user note")
    note.add_argument("id")
    note.add_argument("text")
    rm = sub.add_parser("remove")
    rm.add_argument("id")
    forget = sub.add_parser("forget", help="delete the whole shortlist and turn it off")
    forget.add_argument("--yes", action="store_true")
    lst = sub.add_parser("list")
    _view_args(lst)
    cmp_ = sub.add_parser("compare", help="reopen selected items as a local comparison draft")
    cmp_.add_argument("ids", nargs="*")
    cmp_.add_argument("--all", action="store_true")
    cmp_.add_argument("--out", help="write the draft to a .md or .html file instead of stdout")
    _view_args(cmp_)
    return parser


COMMANDS = {
    "enable": cmd_enable,
    "status": cmd_status,
    "add": cmd_add,
    "reprice": cmd_reprice,
    "note": cmd_note,
    "remove": cmd_remove,
    "forget": cmd_forget,
    "list": cmd_list,
    "compare": cmd_compare,
}


def _run(args: argparse.Namespace) -> str:
    path = store_path()
    if args.cmd != "enable" and not path.parent.exists():
        if args.cmd == "status":
            return cmd_status(args)
        if args.cmd == "forget" and args.yes:
            return "Shortlist already off; nothing stored."
        raise ShortlistError("The shopping shortlist is off for this profile. Ask the user first, then run `enable`.", 3)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Stable lock file, separate from the replaced/deleted JSON. Closing releases the lock.
    with (path.parent / ".lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        return COMMANDS[args.cmd](args)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        print(_run(args))
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ShortlistError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.code
    return 0


if __name__ == "__main__":
    sys.exit(main())
