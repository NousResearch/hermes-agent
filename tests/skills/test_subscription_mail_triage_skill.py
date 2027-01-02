"""Behaviour contracts for the subscription-mail-triage optional skill.

``scripts/mail_charge_review.py`` joins approved mail metadata with an approved subscription export.
The contracts a reader relies on: a merchant's receipts and promotions are separate streams, muting
promotions never touches the paid plan, and links from senders nobody approved are never surfaced
or opened.
"""

from __future__ import annotations

import importlib.util
import json
import socket
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "optional-skills" / "email" / "subscription-mail-triage" / "scripts" / "mail_charge_review.py"
)


@pytest.fixture(scope="module")
def mcr():
    spec = importlib.util.spec_from_file_location("mail_charge_review", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_inputs(tmp_path: Path) -> list[str]:
    mail = [
        {"id": "m1", "from": "billing@streamflix.example", "subject": "Your Streamflix receipt", "date": "2026-12-01",
         "link": "mail://m1"},
        {"id": "m2", "from": "news@streamflix.example", "subject": "New this week: 30% off gift cards",
         "date": "2026-12-03", "link": "mail://m2", "list_unsubscribe": "yes"},
        {"id": "m3", "from": "news@streamflix.example", "subject": "Don't miss our holiday sale", "date": "2026-12-08",
         "link": "mail://m3", "list_unsubscribe": "yes"},
        {"id": "m4", "from": "alerts@streamflix-billing.example.net", "display_name": "Streamflix Billing",
         "subject": "Action needed: update payment", "date": "2026-12-09", "link": "https://lure.example.net/x",
         "link_count": 2},
    ]
    subs = "merchant,domains,amount,currency,cadence,next_charge,status,flags\n" \
           "Streamflix,streamflix.example,15.99,USD,monthly,2027-01-01,active,\n"
    (tmp_path / "mail.json").write_text(json.dumps(mail), encoding="utf-8")
    (tmp_path / "subs.csv").write_text(subs, encoding="utf-8")
    return ["--mail", str(tmp_path / "mail.json"), "--subscriptions", str(tmp_path / "subs.csv")]


def test_muting_promotions_keeps_receipts_and_leaves_the_charge_active(mcr, tmp_path, monkeypatch, capsys) -> None:
    def no_network(*_a, **_k):
        raise AssertionError("the review must not open a network connection")

    monkeypatch.setattr(socket, "socket", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    args = _write_inputs(tmp_path)

    assert mcr.main([*args, "--decide", "Streamflix:promotions=mute", "--format", "json"]) == 0
    review = json.loads(capsys.readouterr().out)

    streams = {(e["sender"], e["stream"]): e for e in review["mail"]}
    receipts, promos = streams[("Streamflix", "receipts")], streams[("Streamflix", "promotions")]
    assert receipts["recommendation"] == "keep" and receipts["decision"] is None
    assert [m["id"] for m in receipts["messages"]] == ["m1"]
    assert promos["recommendation"] == "mute" and promos["decision"] == "mute"
    assert review["mail_rules"] == [{"sender": "Streamflix", "stream": "promotions", "action": "mute",
                                     "matches": ["m2", "m3"]}]

    (charge,) = review["charges"]
    assert charge["status"] == "active" and charge["recommendation"] == "keep"
    assert charge["receipts"] == ["m1"] and charge["mail_streams_muted"] == ["promotions"]

    rows = [{"id": 101, "from": "billing@shop.example", "kind": "receipt"},
            {"id": 0, "from": "news@deals.example", "kind": "promotion", "list_unsubscribe": "yes"},
            {"id": "<https://hidden.example>", "from": "shop.example", "_source": "https://forged.example"}]
    inputs = {"mail": rows, "subscriptions": [{"merchant": "Shop", "status": " active ", "domains": "shop.example"}],
              "aliases": {"deals.example": "shop"}}
    cli = []
    for name, data in inputs.items():
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        cli.extend([f"--{name}", str(path)])
    assert mcr.main(cli) == 0
    md = capsys.readouterr().out
    assert "101" in md and "hidden.example" not in md and "mail.json#3" in md
    assert mcr.main([*cli, "--format", "json"]) == 0
    raw = capsys.readouterr().out
    assert "forged.example" not in raw and "hidden.example" not in raw
    for directory in ("archive", "inbox"):
        (tmp_path / directory).mkdir()
        path = tmp_path / directory / "January Mail.json"
        path.write_text(json.dumps(rows[-1:]), encoding="utf-8")
        cli.extend(["--mail", str(path)])
    assert mcr.main([*cli, "--format", "json"]) == 0
    multi = json.loads(capsys.readouterr().out)
    unknown = next(e for e in multi["mail"] if e["stream"] == "unknown")
    assert len({m["id"] for m in unknown["messages"]}) == 3
    promo = next(e for e in json.loads(raw)["mail"] if e["stream"] == "promotions")
    assert promo["sender"] == "Shop" and promo["recommendation"] == "mute" and promo["messages"][0]["id"] == "0"
    inputs["subscriptions"][0]["merchant"] = "Straße"
    inputs["aliases"]["deals.example"] = "STRASSE"
    for name in ("subscriptions", "aliases"):
        (tmp_path / f"{name}.json").write_text(json.dumps(inputs[name]), encoding="utf-8")
    assert mcr.main([*cli, "--decide", "STRASSE:promotions=mute", "--format", "json"]) == 0
    review = json.loads(capsys.readouterr().out)
    selected = [(e["sender"], e["stream"]) for e in review["mail"] if e["decision"] == "mute"]
    assert selected == [("Straße", "promotions")]


def test_unknown_sender_is_reviewed_with_its_links_withheld(mcr, tmp_path, capsys) -> None:
    args = _write_inputs(tmp_path)

    assert mcr.main(args) == 0
    rendered = capsys.readouterr().out

    assert "lure.example.net/x" not in rendered
    unknown = next(line for line in rendered.splitlines() if line.startswith("| streamflix-billing.example.net | unknown"))
    assert "| review |" in unknown and "2 link(s) not opened" in unknown
    assert "display name claims Streamflix" in unknown
    assert "review-cancellation" not in rendered
    assert mcr.main([*args, "--format", "json"]) == 0
    assert "lure.example.net" not in capsys.readouterr().out
    index = mcr.MerchantIndex([], {"shop.example.org": "Shop"})
    assert index.match("news@other.example.org") is None
    assert index.match("news@shop.example.org") == "Shop"
    assert index.match("Shop <news@shop.example.org>") == "Shop"
    assert index.match('"Shop, Inc." <news@shop.example.org>') == "Shop"
    assert index.match('"Other, Inc." <a@other.example>, b@shop.example.org') is None
    for invalid in ("shop.example.org", "unknown@other.example, a@shop.example.org", "@shop.example.org"):
        assert index.match(invalid) is None
    with pytest.raises(SystemExit, match="unmatched"):
        mcr.main([*args, "--decide", "Streamflx:promotions=mute"])
    with pytest.raises(SystemExit):
        mcr.main([*args, "--decide", "Streamflix:receipts=mute"])
