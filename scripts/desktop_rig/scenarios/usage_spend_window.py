"""Settings > Usage > Custom: a 15-minute burst that crosses local midnight, read from the request ledger.

Seeds the leg's store through the real persistence API with synthetic traffic: a Desktop chat's
requests (one large cache write, one provider-billed), a subagent's, a background compression call,
and a Telegram reply from before request recording (no ledger row). Then picks the 23:50-00:05
window, shoots the itemized table and the missing-data notice, filters one provider, and exports
the window, recording which keys the export carries. A leg whose backend has no request ledger
(main) only records the period choices it offers:

    just desktop-rig shoot scripts/desktop_rig/scenarios/usage_spend_window.py \\
        --expect "main.has_custom=False" --expect "head.has_custom=True" --expect "head.window_requests=10" \\
        --expect "head.export_private_hits=[]"

Set ``USAGE_WINDOW_VIDEO=<dir>`` to also record each leg's screencast frames under ``<dir>/<leg>``.
"""

import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

# Only choices a user can click: the boot splash can cover a mounted Settings page, so each match
# must also be the element hit at its own centre.
PERIOD_OPTIONS = """[...document.querySelectorAll('[role="radio"], [role="tab"], button')]
  .filter(e => { const r = e.getBoundingClientRect();
    return r.width > 0 && /^(7d|30d|90d|Custom)$/.test(e.innerText.trim())
      && e.contains(document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2)) })
  .map(e => e.innerText.trim())"""
TABLE_ROWS = """[...document.querySelectorAll('[data-testid="usage-spend-window"] tbody tr')]
  .map(r => [...r.querySelectorAll('td')].map(c => c.innerText.trim()))"""
SET_INPUT = """((label, value) => {
  const input = document.querySelector(`input[aria-label="${label}"]`);
  Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(input, value);
  input.dispatchEvent(new Event('input', { bubbles: true }));
  input.dispatchEvent(new Event('change', { bubbles: true }));
  return input.value })"""
CAPTURE_EXPORT = """(() => { window.__export = null;
  HTMLAnchorElement.prototype.click = function () {
    const name = this.download;
    fetch(this.href).then(r => r.text()).then(text => { window.__export = { name, text } }) } })()"""
PRIVATE = ("burst-chat", "burst-child", "old-telegram", "secret", "call_")


def _midnight() -> datetime:
    return datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)


def _seed(home) -> None:
    from persistence import SessionId
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession
    from persistence.conversation.usage import BillingRoute, IncludedResult, RequestRecord, TokenCounts, UsageDelta
    from persistence_assembly import open_persistence, profile_scope

    m = _midnight().timestamp()
    with open_persistence(profile_scope(home=home)) as store:
        for sid, source in (("burst-chat", "desktop"), ("burst-child", "subagent"), ("old-telegram", "telegram")):
            store.sessions.create(NewSession(SessionId(sid), source, model="anthropic/claude-sonnet-4.5"))

        def call(sid, minutes, provider, model, *, estimated=None, actual=None, **tokens):
            store.usage.queue_usage(SessionId(sid), UsageDelta(
                tokens=TokenCounts(**tokens), api_call_count=1, estimated_cost_usd=estimated, actual_cost_usd=actual,
                route=BillingRoute(model, provider), request=RequestRecord(
                    m + minutes * 60, (IncludedResult("call_web", "web_extract", carried_chars=40_000),))))

        sonnet = "anthropic/claude-sonnet-4.5"
        call("burst-chat", -12, "openrouter", sonnet, estimated=0.0412, input_tokens=2_100, cache_read_tokens=18_000, output_tokens=420)  # before the window
        call("burst-chat", -8, "openrouter", sonnet, estimated=0.2391, input_tokens=3_200, cache_write_tokens=61_000, output_tokens=610)
        call("burst-chat", -6, "openrouter", sonnet, estimated=0.0388, input_tokens=1_400, cache_read_tokens=64_000, output_tokens=380)
        call("burst-chat", -3, "openrouter", sonnet, actual=0.0517, input_tokens=2_600, cache_read_tokens=65_000, output_tokens=920)
        call("burst-chat", 1, "anthropic", sonnet, estimated=0.0461, input_tokens=1_900, cache_read_tokens=66_000, output_tokens=840)
        call("burst-chat", 3, "anthropic", sonnet, estimated=0.0302, input_tokens=900, cache_read_tokens=67_000, output_tokens=210)
        for minute in (-5, -4, 0, 2):
            call("burst-child", minute, "openrouter", "deepseek/deepseek-v4", estimated=0.0021, input_tokens=4_000,
                 cache_read_tokens=2_000, output_tokens=300)
        assert store.usage.flush_usage()
        with mock.patch("time.time", return_value=m + 60):
            store.usage.record_auxiliary_usage(SessionId("burst-chat"), "compression", model="google/gemini-3-flash",
                                               billing_provider="openrouter", tokens=TokenCounts(input_tokens=52_000,
                                               output_tokens=1_800), estimated_cost_usd=0.0189)
        store.messages.append(SessionId("old-telegram"), NewMessage("assistant", "secret reply text", m - 2 * 60))


def run(leg):
    video = os.environ.get("USAGE_WINDOW_VIDEO")
    if video:
        leg.start_video(Path(video) / leg.name)
    try:
        _drive(leg, leg.hold if video else time.sleep)
    finally:
        if video:
            leg.record("video_frames", str(leg.stop_video()))


def _drive(leg, pause):
    leg.goto("/settings?tab=usage")
    leg.wait_for(f"{PERIOD_OPTIONS}.length > 0", 180, "the period choices, unobstructed")
    options = leg.eval(PERIOD_OPTIONS)
    leg.record("period_options", options)
    leg.record("has_custom", "Custom" in options)
    if "Custom" not in options:
        pause(2)
        leg.wait_for(f"{PERIOD_OPTIONS}.length === {len(options)}", 60, "the period choices before the shot")
        leg.shot("usage-periods")
        return
    _seed(leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes")
    leg.click("Custom")
    leg.wait_for("!!document.querySelector('[data-testid=\"usage-spend-window\"]')", 30, "the custom window")
    start = (_midnight() - timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M")
    end = (_midnight() + timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M")
    leg.record("window", [start, end])
    leg.eval(f"{SET_INPUT}('From', '{start}')")
    leg.eval(f"{SET_INPUT}('To', '{end}')")
    leg.wait_for(f"{TABLE_ROWS}.length === 4", 60, "the itemized table")
    rows = leg.eval(TABLE_ROWS)
    leg.record("table", rows)
    leg.record("window_requests", int(rows[-1][1]))
    leg.record("unrecorded", leg.dom_text('[data-testid="usage-window-unrecorded"]'))
    leg.record("attribution_off", bool(leg.eval('!!document.querySelector(\'[data-testid="usage-window-attribution-off"]\')')))
    pause(1)
    leg.shot("usage-custom-window")
    leg.click(selector='[aria-label="Provider"]')
    leg.click("anthropic")
    leg.wait_for(f"{TABLE_ROWS}.length === 4 && {TABLE_ROWS}[3][1] === '2'", 30, "the provider filter")
    leg.record("anthropic_total", leg.eval(TABLE_ROWS)[-1])
    pause(1)
    leg.shot("usage-custom-provider")
    leg.eval(CAPTURE_EXPORT)
    leg.click("Export")
    leg.wait_for("!!window.__export", 20, "the export")
    exported = leg.eval("window.__export")
    body = json.loads(exported["text"])
    leg.record("export_name", exported["name"])
    leg.record("export_keys", sorted(body))
    leg.record("export_row_keys", sorted(body["rows"][0]) if body["rows"] else [])
    leg.record("export_rows", len(body["rows"]))
    leg.record("export_private_hits", [word for word in PRIVATE if word in exported["text"]])
