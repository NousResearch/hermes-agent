"""ADR-293 raw perf-telemetry acceptance tests (the ADR's forward ``checks:`` pointer).

Pinned contract (Decisions 1-3 + the card's acceptance list):
  (a) gate OFF default — zero telemetry lines, negligible hot-path cost;
  (b) ``HERMES_PERF_TELEMETRY`` truthy is the SOLE trigger, global log level untouched;
  (c) ``logging.level: debug`` alone produces NO records;
  (d) a late pool-thread RPC reply closes at the response write and still reports nonzero ms;
  (e) query strings never reach ``op``;
  (f) a stream produces ONE aggregate record, never per-delta lines;
plus the amended Decision 3 line shape: every record starts ``ts=<RFC3339Nano UTC Z>`` then the
logfmt fields, on a dedicated capped file that never shares agent.log's budget.
"""

import contextlib
import contextvars
import inspect
import json
import logging
import os
import re
import secrets
import threading
import time
import unicodedata
from pathlib import Path

import pytest

import perf_metrics
import perf_telemetry

_TS_LINE_RE = re.compile(r"^ts=\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z ")


class _Capture(logging.Handler):
    """Collects the telemetry logger's records (formatted exactly as the file line would be)."""

    def __init__(self):
        super().__init__(level=logging.INFO)
        self.records = []
        self.formatter = perf_telemetry.TelemetryLogfmtFormatter()

    def emit(self, record):
        self.records.append(self.formatter.format(record))

    def lines(self):
        return list(self.records)


@pytest.fixture
def capture(monkeypatch):
    """Enable the knob without touching the filesystem: capture at the logger, skip the file install.

    Sets up the same IN-MEMORY state ``install()`` establishes (the logger's own INFO level —
    Decision 1's decoupling means telemetry must emit even where the root level is WARNING) minus
    the file handler; the dedicated file test exercises the real ``install()`` end-to-end.
    """
    monkeypatch.setattr(perf_telemetry, "ENABLED", True)
    monkeypatch.setattr(perf_telemetry, "_installed", True)  # skip install(); capture stands in
    sink = _Capture()
    logger = logging.getLogger(perf_telemetry.TELEMETRY_LOGGER_NAME)
    old_level = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(sink)
    try:
        yield sink
    finally:
        logger.removeHandler(sink)
        logger.setLevel(old_level)


@pytest.fixture
def off(monkeypatch):
    monkeypatch.setattr(perf_telemetry, "ENABLED", False)
    sink = _Capture()
    logger = logging.getLogger(perf_telemetry.TELEMETRY_LOGGER_NAME)
    logger.addHandler(sink)
    try:
        yield sink
    finally:
        logger.removeHandler(sink)


class _Transport:
    perf_proto = "ws"

    def __init__(self, peer="10.0.0.9:51234"):
        self._peer = peer

    def write(self, frame):
        return True


# ── (a)(c) gate OFF is silent ────────────────────────────────────────────────


def test_gate_off_produces_zero_records_across_every_completion_point(off):
    # Decision 7 (2026-12-10): now() always stamps — the always-on metrics half needs every
    # exchange's duration. The knob-off guarantee is ZERO LINES; an explicit None stamp stays
    # the caller's opt-out (below) and no-ops BOTH halves.
    t0 = perf_telemetry.now()
    assert t0 is not None
    perf_telemetry.finish_stdio(None, {"id": 1, "method": "sessions.list"}, {"result": {}})
    perf_telemetry.finish_ws(None, {"id": 1, "method": "ping"}, {"result": {}}, _Transport())
    perf_telemetry.finish_pool(None, "session.prompt", _Transport(), {"result": {}})
    perf_telemetry.finish_relay(None, "send_message", "telegram:bot1", "ok")
    perf_telemetry.finish_http(None, surface="dashboard", path="/api/x", route=None,
                               conn="127.0.0.1", status=200)
    perf_telemetry.finish_stream(None, proto="ws", surface="s", op="turn", conn="c",
                                 first_byte_s=None, frames=0)
    assert off.lines() == []


def test_debug_log_level_alone_is_not_a_trigger(off):
    # Decision 1: ``logging.level: debug`` does not enable telemetry. The knob is read from the
    # env at import; the gate check itself must ignore the effective level entirely.
    root_level = logging.getLogger().level
    logging.getLogger().setLevel(logging.DEBUG)
    try:
        perf_telemetry.finish_stdio(perf_telemetry.now(), {"id": 1, "method": "ping"},
                                    {"result": {}})
        assert off.lines() == []
    finally:
        logging.getLogger().setLevel(root_level)


def test_gate_off_hot_path_stays_in_the_always_on_metrics_cost_band(off):
    # Decision 1's "one boolean" band became "clock read + bucket increment" when Decision 7
    # landed (2026-12-10): the metrics half is always-on. The ruled-in ceiling is the rpc_metrics
    # accounting baseline; this budget (15 us/exchange) is a hair-trigger smoke bound for the
    # WHOLE finish_ws pass (stamp + fields + emit + observe), not a contract number. Measured
    # observe()-vs-rpc_metrics.record() numbers ride the PR body.
    start = time.monotonic()
    for _ in range(100_000):
        t0 = perf_telemetry.now()
        perf_telemetry.finish_ws(t0, {"id": 1, "method": "ping"}, {"result": {}}, _Transport())
    assert time.monotonic() - start < 1.5
    assert off.lines() == []


def test_always_on_observe_costs_the_same_order_as_rpc_metrics(off):
    # Decision 7's cost ceiling is the rpc_metrics baseline, so the two accountings run
    # against each other. Generous ratio + floor: CI jitter must never make the cost contract
    # flaky — this catches an order-of-magnitude regression (a lock storm, an O(cap) scan per
    # request), not 20% noise. The PR body carries the actual measured numbers.
    import perf_metrics
    from tui_gateway import rpc_metrics as R

    n = 100_000
    start = time.monotonic()
    for _ in range(n):
        R.record("sessions.list", "pool", 0.001, 0.05)
    rpc_s = time.monotonic() - start

    perf_metrics.reset()
    perf_metrics._writer_started = True  # suppress the thread in-suite
    try:
        start = time.monotonic()
        for _ in range(n):
            perf_metrics.observe(kind="request", proto="ws", surface="s", op="ping",
                                 ms=5.0, status="ok")
        perf_s = time.monotonic() - start
    finally:
        perf_metrics.reset()
    assert perf_s <= 3.0 * rpc_s + 0.05


# ── (b) the knob is the sole trigger; the global level is untouched ──────────


def test_knob_on_emits_and_leaves_the_global_level_alone(capture):
    root_level = logging.getLogger().level
    assert logging.getLogger(perf_telemetry.TELEMETRY_LOGGER_NAME).level == logging.INFO

    perf_telemetry.finish_stdio(0.0, {"id": 7, "method": "sessions.list"}, {"result": {}})
    lines = capture.lines()
    assert len(lines) == 1
    line = lines[0]
    assert _TS_LINE_RE.match(line), line
    assert "proto=stdio" in line and "surface=tui_gateway.rpc" in line
    assert "op=sessions.list" in line and "kind=request" in line and "status=ok" in line
    assert "ms=" in line and "conn=" in line
    assert logging.getLogger().level == root_level  # telemetry never raises the global level


# ── Decision 3: line shape (amendment: ts FIRST, RFC3339Nano UTC) ────────────


def test_every_line_starts_with_rfc3339nano_ts(capture):
    perf_telemetry.finish_ws(0.0, {"id": 1, "method": "ping"}, {"result": {}}, _Transport())
    perf_telemetry.finish_http(0.0, surface="dashboard", path="/api/health", route="/api/health",
                               conn="127.0.0.1", status=200)
    lines = capture.lines()
    assert len(lines) == 2
    for line in lines:
        assert _TS_LINE_RE.match(line), line
        stamp = line.split(" ", 1)[0][len("ts="):]
        assert stamp.endswith("Z")
        # Parseable as UTC (accept any fractional width the sample shows).
        parsed = time.strptime(stamp.rstrip("Z").split(".")[0], "%Y-%m-%dT%H:%M:%S")
        assert parsed.tm_year >= 2026


def test_failing_rpc_records_status_error(capture):
    # A fast-but-failing op is a hotspot too: it must not read as clean.
    perf_telemetry.finish_ws(0.0, {"id": 1, "method": "session.prompt"},
                             {"error": {"code": -32000}}, _Transport())
    assert "status=error" in capture.lines()[0]


# ── error-class attribution (card t_af61cac4) ────────────────────────────────
# The histogram answers HOW MANY resume refusals; only the raw record can answer WHICH
# class. Every JSON-RPC error envelope that closes an exchange carries its contract code
# (session.resume answers 4007/4009/5035/4130/4132/-32603 ...); without the code on the
# line, an error burst during deploy churn is unattributable — the exact blind spot that
# made the 2026-12-13 session.resume incident unresolvable from logs.

def test_ws_error_record_names_the_contract_code(capture):
    # A fast-but-refused session.resume must name its class: the JSON-RPC code rides the
    # raw record (raw-log only — the metrics label set is fixed by ADR-293 Decision 7).
    perf_telemetry.finish_ws(0.0, {"id": 1, "method": "session.resume"},
                             {"error": {"code": 4007, "message": "session not found"}},
                             _Transport())
    line = capture.lines()[0]
    assert "status=error" in line and "err_code=4007" in line, line


def test_pool_error_record_names_the_contract_code(capture):
    # The pool lane closes at the response write; a retirement refusal (5035) must be
    # class-named there exactly as on the inline lane.
    perf_telemetry.finish_pool(perf_telemetry.now(), "session.resume", _Transport(),
                               {"error": {"code": 5035, "message": "backend is retiring"}})
    line = capture.lines()[0]
    assert "status=error" in line and "err_code=5035" in line, line


def test_stdio_error_record_names_the_contract_code(capture):
    perf_telemetry.finish_stdio(perf_telemetry.now(), {"id": 3, "method": "session.resume"},
                                {"error": {"code": 4130, "message": "transcript too large"}})
    line = capture.lines()[0]
    assert "status=error" in line and "err_code=4130" in line, line


def test_parse_error_record_names_the_contract_code(capture):
    # emit_error answers a malformed frame before any method is known; the JSON-RPC parse
    # code (-32700) is the whole class identity there.
    perf_telemetry.emit_error(proto="stdio", surface="tui_gateway.rpc", op="<parse-error>",
                              conn="pid1", ms=None, err_code=-32700)
    line = capture.lines()[0]
    assert "kind=error" in line and "err_code=-32700" in line, line


def test_error_code_never_invents_one_and_never_rides_ok_records(capture):
    # Malformed envelopes stay class-unnamed rather than carrying a bogus code (str/int
    # confusion, a flat string); ok records must never grow the field.
    perf_telemetry.finish_ws(0.0, {"id": 1, "method": "x"},
                             {"error": {"message": "no code"}}, _Transport())
    perf_telemetry.finish_ws(0.0, {"id": 2, "method": "x"},
                             {"error": {"code": "4007"}}, _Transport())
    perf_telemetry.finish_ws(0.0, {"id": 3, "method": "x"}, {"error": "flat string"}, _Transport())
    perf_telemetry.finish_ws(0.0, {"id": 4, "method": "x"}, {"result": {}}, _Transport())
    lines = capture.lines()
    assert len(lines) == 4, lines
    assert all("err_code=" not in ln for ln in lines), lines


def test_error_code_stays_off_the_always_on_metrics_half(capture, monkeypatch):
    # ADR-293 pins the metric labels to proto/surface/op/status_class/proc: the code must
    # ride the RAW line only. Pin the exact kwargs observe() may receive — an err_code
    # sneaking into the always-on half would grow the label set and break the contract.
    seen = []
    monkeypatch.setattr(perf_telemetry.perf_metrics, "observe",
                        lambda **kw: seen.append(kw))
    perf_telemetry.finish_ws(perf_telemetry.now(), {"id": 1, "method": "session.resume"},
                             {"error": {"code": 4007, "message": "session not found"}},
                             _Transport())
    assert seen and "err_code" not in seen[0], seen
    assert set(seen[0]) <= {"kind", "proto", "surface", "op", "ms", "status",
                            "ttfb_ms", "frames"}, seen


# ── session attribution (card t_e145383a, requested on t_96e93eed) ──────────
# A burst of slow/refused session.resume rows is only attributable when every row names
# ITS chat: the same session_id repeated = one client retrying one chat; distinct ids =
# a convoy of unrelated chats. Raw lines carry conn= (the websocket) but no session id
# and the gateway journal logs zero resume lines, so without this field the PE's retry
# question is unanswerable. Raw-log only: session ids are high-cardinality and stay OUT
# of the metrics label set (ADR-293 Decision 8).

_RESUME_SID = "20261213_044800_abc123"  # a minted session-key shape, like live resume traffic


def test_ws_resume_record_carries_session_id(capture):
    # Resume-shaped request+response: the response names the session; the line carries it.
    perf_telemetry.finish_ws(0.0, {"id": 1, "method": "session.resume",
                                   "params": {"session_id": _RESUME_SID}},
                             {"result": {"session_id": _RESUME_SID}}, _Transport())
    line = capture.lines()[0]
    assert f"session_id={_RESUME_SID}" in line, line


def test_pool_resume_record_carries_session_id(capture):
    # session.resume is a pool-lane method (server._LONG_HANDLERS): the resume burst under
    # investigation closes HERE, not on the inline lane.
    perf_telemetry.finish_pool(perf_telemetry.now(), "session.resume", _Transport(),
                               {"result": {"session_id": _RESUME_SID}},
                               {"session_id": _RESUME_SID})
    line = capture.lines()[0]
    assert f"session_id={_RESUME_SID}" in line, line


def test_stdio_resume_record_carries_session_id(capture):
    perf_telemetry.finish_stdio(perf_telemetry.now(),
                                {"id": 3, "method": "session.resume",
                                 "params": {"session_id": _RESUME_SID}},
                                {"result": {"session_id": _RESUME_SID}})
    line = capture.lines()[0]
    assert f"session_id={_RESUME_SID}" in line, line


def test_session_id_prefers_the_response_result(capture):
    # Both sides name a session: the RESULT is authoritative (prefer-response per the
    # card), and the asked-for id never rides the line.
    perf_telemetry.finish_ws(0.0, {"id": 1, "method": "session.resume",
                                   "params": {"session_id": "20260101_000000_asked"}},
                             {"result": {"session_id": _RESUME_SID}}, _Transport())
    line = capture.lines()[0]
    assert f"session_id={_RESUME_SID}" in line and "asked" not in line, line


def test_error_resume_record_falls_back_to_request_params(capture):
    # THE retry-pile-up shape: an error envelope carries no result, so a refusal burst is
    # attributable ONLY through the request params. The same session_id repeated across
    # 4007s names one chat retried; distinct ids name a convoy.
    perf_telemetry.finish_ws(0.0, {"id": 1, "method": "session.resume",
                                   "params": {"session_id": _RESUME_SID}},
                             {"error": {"code": 4007, "message": "session not found"}},
                             _Transport())
    line = capture.lines()[0]
    assert "status=error" in line and f"session_id={_RESUME_SID}" in line, line


def test_session_key_param_is_the_second_source(capture):
    # Params carry session_id OR the minted session_key; session_id wins when both ride.
    perf_telemetry.finish_ws(0.0, {"id": 1, "method": "session.workspace.move",
                                   "params": {"session_key": "20261213_044900_keyed"}},
                             {"result": {}}, _Transport())
    perf_telemetry.finish_ws(0.0, {"id": 2, "method": "x",
                                   "params": {"session_key": "20261213_044900_keyed",
                                              "session_id": _RESUME_SID}},
                             {"result": {}}, _Transport())
    lines = capture.lines()
    assert "session_id=20261213_044900_keyed" in lines[0], lines[0]
    assert f"session_id={_RESUME_SID}" in lines[1] and "keyed" not in lines[1], lines[1]


def test_session_id_omitted_when_no_side_names_a_session(capture):
    # Absence assertions pass trivially on the red head — they pin the FIELD CONTRACT
    # (emitted only when non-empty), not the feature: no params, non-dict params, non-str
    # values, blank values, and the event-count line all stay free of session_id=.
    perf_telemetry.finish_ws(0.0, {"id": 1, "method": "ping"}, {"result": {}}, _Transport())
    perf_telemetry.finish_ws(0.0, {"id": 2, "method": "x", "params": "not-a-dict"},
                             {"error": {"code": 1}}, _Transport())
    perf_telemetry.finish_ws(0.0, {"id": 3, "method": "x", "params": {"session_id": 17}},
                             {"result": {"session_id": ["nope"]}}, _Transport())
    perf_telemetry.finish_ws(0.0, {"id": 4, "method": "x",
                                   "params": {"session_id": "   ", "session_key": ""}},
                             {"result": {}}, _Transport())
    # A notification (event-count line) is not an exchange closure: no id to attribute.
    perf_telemetry.finish_ws(0.0, {"id": None, "method": "notify.x",
                                   "params": {"session_id": _RESUME_SID}}, None,
                             _Transport())
    lines = capture.lines()
    assert len(lines) == 5, lines
    assert all("session_id=" not in ln for ln in lines), lines
    assert "kind=event-count" in lines[4], lines[4]


def test_session_id_value_is_capped_at_128_chars(capture):
    # Same discipline as op[:200]: one hostile field cannot eat the rotating file.
    perf_telemetry.finish_ws(0.0, {"id": 1, "method": "x",
                                   "params": {"session_id": "s" * 300}},
                             {"result": {}}, _Transport())
    line = capture.lines()[0]
    value = re.search(r"\bsession_id=(\S+)", line).group(1)
    assert len(value) == 128 and "s" * 129 not in line, line


def test_session_id_stays_off_the_always_on_metrics_half(capture, monkeypatch):
    # ADR-293 Decision 8 + card acceptance: the registry call-count per completion is
    # UNCHANGED (exactly one observe per exchange) and never sees the field; the metric
    # label set stays proto/surface/op/status_class/proc.
    seen = []
    monkeypatch.setattr(perf_telemetry.perf_metrics, "observe",
                        lambda **kw: seen.append(kw))
    req = {"id": 1, "method": "session.resume", "params": {"session_id": _RESUME_SID}}
    resp = {"result": {"session_id": _RESUME_SID}}
    perf_telemetry.finish_ws(perf_telemetry.now(), req, resp, _Transport())
    perf_telemetry.finish_stdio(perf_telemetry.now(), req, resp)
    perf_telemetry.finish_pool(perf_telemetry.now(), "session.resume", _Transport(), resp,
                               req["params"])
    assert len(seen) == 3, seen
    for kw in seen:
        assert "session_id" not in kw, kw
        assert set(kw) <= {"kind", "proto", "surface", "op", "ms", "status",
                           "ttfb_ms", "frames"}, kw


def test_real_pool_dispatch_forwards_params_session_id(monkeypatch, capture):
    # Wiring receipt for the pool lane: rpc_dispatch hands the request params to
    # finish_pool, so a resume whose error envelope carries no result is STILL attributed.
    from concurrent.futures import ThreadPoolExecutor

    from tui_gateway import server

    def handler(rid, params):
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": 4007, "message": "nope"}}

    monkeypatch.setitem(server._methods, "test.resume_like", handler)
    monkeypatch.setattr(server, "_LONG_HANDLERS", {"test.resume_like"})
    transport = _Transport()
    with ThreadPoolExecutor(max_workers=1) as pool:
        monkeypatch.setattr(server, "_pool", pool)
        assert server.dispatch({"id": "r1", "method": "test.resume_like",
                                "params": {"session_id": _RESUME_SID}}, transport) is None
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not capture.lines():
            time.sleep(0.01)
    lines = capture.lines()
    assert len(lines) == 1, lines
    assert f"session_id={_RESUME_SID}" in lines[0] and "err_code=4007" in lines[0], lines[0]


# ── logfmt quoting: the quote decision must cover what the formatter scrubs ──
#
# (card t_fade5292, found by the PE reviewing #393) TelemetryLogfmtFormatter.format()
# replaces every agent.redact._LOG_UNSAFE_CHARS char with a real space AFTER _value()
# has decided whether to quote. _value() looked only for " " and "=", so a value whose
# only whitespace was a control char was emitted UNQUOTED and then acquired an
# unquoted space: the value terminates at that point and a stray bare token rides the
# line. Line forgery stays impossible (the scrub keeps one physical line per record),
# so this is parse hygiene: a client-sent session.resume session_id must not be able
# to mis-tokenize the record the PE reads.


def _scan_logfmt(line):
    """House-shape logfmt scanner: returns ``(fields, bare_tokens)``.

    Tokens are ``key=`` followed by a bare (up-to-space) or double-quoted value; a
    token without ``=`` is bare. An opening quote whose pair never appears swallows
    the rest of the line — recorded as the synthetic ``<unclosed-quote>`` bare token.
    No escape handling: the producer strips quotes from values (:func:`_value`), so
    decodes only shapes the real serializer can emit.
    """
    fields, bare = {}, []
    i, n = 0, len(line)
    while True:
        while i < n and line[i].isspace():
            i += 1
        if i >= n:
            break
        j = i
        while j < n and not line[j].isspace() and line[j] != "=":
            j += 1
        if j < n and line[j] == "=":
            key, i = line[i:j], j + 1
            if i < n and line[i] == '"':
                end = line.find('"', i + 1)
                if end < 0:  # unclosed: everything after the quote was swallowed
                    fields[key] = line[i + 1:]
                    bare.append("<unclosed-quote>")
                    break
                fields[key], i = line[i + 1:end], end + 1
            else:
                end = i
                while end < n and not line[end].isspace():
                    end += 1
                fields[key], i = line[i:end], end
        else:
            bare.append(line[i:j])
            i = j
    return fields, bare


_QUOTE_SHAPES = [
    pytest.param("\x0a", "a b", id="lf"),      # the scrub class: every one of these
    pytest.param("\x0d", "a b", id="cr"),      # becomes a real SPACE in the
    pytest.param("\x09", "a b", id="tab"),     # formatter, after the quote
    pytest.param("\x00", "a b", id="nul"),     # decision -- each must arrive
    pytest.param("\x7f", "a b", id="del"),     # quoted
    pytest.param("\x85", "a b", id="nel"),
    pytest.param("\u2028", "a b", id="ls"),
    pytest.param("\u2029", "a b", id="ps"),
    pytest.param(" ", "a b", id="space"),      # already quoted at base (pins it)
    pytest.param("=", "a=b", id="equals"),     # already quoted at base (pins it)
    pytest.param('"', "a'b", id="dquote"),     # quotes reach the line ONLY as delimiters
]


@pytest.mark.parametrize("char, expected", _QUOTE_SHAPES)
def test_session_id_shape_keeps_the_exact_parsed_field_set(capture, char, expected):
    def _resume(sid):
        perf_telemetry.finish_ws(0.0, {"id": 1, "method": "session.resume",
                                       "params": {"session_id": sid}},
                                 {"result": {"session_id": sid}}, _Transport())

    _resume(_RESUME_SID)          # reference line: what a CLEAN record parses to
    _resume(f"a{char}b")          # subject line: same record, hostile value
    lines = capture.lines()
    assert len(lines) == 2, lines
    ref_fields, ref_bare = _scan_logfmt(lines[0])
    assert ref_bare == [] and ref_fields, lines[0]
    line = lines[1]
    assert len(line.splitlines()) == 1, line           # forgery net: one physical line
    fields, bared = _scan_logfmt(line)
    assert bared == [], (bared, line)                  # no stray bare token
    assert fields.keys() == ref_fields.keys(), (fields, line)  # no swallowed field
    assert fields["session_id"] == expected, line


def test_every_char_the_scrubber_rewrites_forces_quoting():
    # Drift guard for the card's principle: the quote class must cover AT LEAST the
    # class the formatter scrubs. The oracle is the scrubber itself, imported — not a
    # remembered literal list: for every Unicode control/separator candidate, IF
    # _LOG_UNSAFE_CHARS rewrites it inside a value, _value() must quote that value.
    from agent.redact import _LOG_UNSAFE_CHARS

    offenders = []
    for cp in range(0x10000):
        ch = chr(cp)
        if unicodedata.category(ch) not in ("Cc", "Cf", "Zl", "Zp", "Zs"):
            continue
        if _LOG_UNSAFE_CHARS.sub(" ", f"a{ch}b") == f"a{ch}b":
            continue
        if not perf_telemetry._value(f"a{ch}b").startswith('"'):
            offenders.append(f"U+{cp:04X}")
    assert offenders == [], offenders


# ── (d) late pool replies close at the response WRITE with nonzero ms ────────


def test_late_pool_reply_reports_the_full_round_trip(capture):
    # The pool seam's contract: t0 is the DISPATCH stamp; finish_pool fires at the worker's
    # response write, minutes later for a long handler. ms = queue + handler + write.
    t_submit = time.monotonic() - 12.34
    # health: allow HX013 -- the elapsed gap IS the behaviour under test: a late close must report the full round trip, not ~0 ms
    time.sleep(0.05)  # the "worker" runs after dispatch already returned
    perf_telemetry.finish_pool(t_submit, "session.prompt", _Transport(), {"result": {}})
    line = capture.lines()[0]
    ms = float(re.search(r"\bms=([\d.]+)", line).group(1))
    assert ms >= 12_340  # covers the queue wait closed at the write, not ~0 ms at dispatch return
    assert "op=session.prompt" in line


def test_real_pool_dispatch_writes_telemetry_after_the_reply(monkeypatch, capture):
    # Same harness as tests/tui_gateway/test_rpc_dispatch_pool_errors.py: a slow pool handler
    # answers long after dispatch() returned; the telemetry record must still carry its ms.
    from concurrent.futures import ThreadPoolExecutor

    from tui_gateway import server

    def handler(rid, params):
        # health: allow HX013 -- the delay IS the behaviour under test: the reply must land after dispatch returned
        time.sleep(0.05)
        return {"jsonrpc": "2.0", "id": rid, "result": {}}

    monkeypatch.setitem(server._methods, "test.late_reply", handler)
    monkeypatch.setattr(server, "_LONG_HANDLERS", {"test.late_reply"})
    transport = _Transport()
    with ThreadPoolExecutor(max_workers=1) as pool:
        monkeypatch.setattr(server, "_pool", pool)
        assert server.dispatch({"id": "r1", "method": "test.late_reply"}, transport) is None
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not capture.lines():
            time.sleep(0.01)
    lines = capture.lines()
    assert len(lines) == 1, lines
    ms = float(re.search(r"\bms=([\d.]+)", lines[0]).group(1))
    assert ms >= 40  # nonzero and at least the handler's own sleep
    assert "op=test.late_reply" in lines[0] and "proto=ws" in lines[0]


# ── (e) query strings never ride ─────────────────────────────────────────────


def test_query_string_and_dynamic_segments_are_stripped_from_op(capture):
    perf_telemetry.finish_http(0.0, surface="dashboard",
                               path="/api/sessions/20261209_120000_abcdef?token=***",
                               route=None, conn="127.0.0.1", status=200)
    perf_telemetry.finish_http(0.0, surface="api_server",
                               path="/p/work/v1/models/some/slug/model-x?api_key=***",
                               route=None, conn="10.0.0.2", status=200)
    first, second = capture.lines()
    assert "op=/api/sessions/*" in first and "?" not in first and "sekret" not in first
    assert "op=/p/*" in second and "?" not in second and "hunter2" not in second


def test_normalize_op_folds_profile_prefix_model_slug_and_ids():
    assert perf_telemetry.normalize_op("/p/work/api/sessions?x=1") == "/p/*/api/sessions"
    assert perf_telemetry.normalize_op("/v1/models/claude-opus-4-5") == "/v1/models/*"
    assert perf_telemetry.normalize_op("/api/kanban/tasks/20261209_120000_abcdef") == "/api/kanban/tasks/*"
    assert perf_telemetry.normalize_op("/api/plugins/31337/feed") == "/api/plugins/*/feed"
    assert perf_telemetry.normalize_op("/api/health#frag") == "/api/health"
    assert perf_telemetry.normalize_op("/api/static_routes/stable-list") == "/api/static_routes/stable-list"


def test_normalize_op_folds_minted_base64url_session_keys():
    """Card t_d3ed71a9: the OAuth flows mint ``secrets.token_urlsafe(16)`` session keys (22 chars,
    alphabet ``[A-Za-z0-9_-]``) that ride PATH segments — ``/oauth/{provider}/poll/{session_id}``
    and ``/oauth/sessions/{session_id}``. Every minted key must fold to ``*`` so one interactive
    sign-in never mints a fresh op series. The threshold (20) beats the mint length (22) for EVERY
    draw — deterministic, not probabilistic — and stays above the longest live route literal
    (19 chars, route-table census 2026-12-11: gateway-connections/hermes-achievements/
    advanced-delegation), so real route names keep their spelling."""
    key = "3gZx9Kq0pLmNwRt5vXy1zA"  # a real token_urlsafe(16) shape: 22 base64url chars
    assert len(key) == 22
    assert perf_telemetry.normalize_op(f"/api/providers/oauth/nous/poll/{key}") \
        == "/api/providers/oauth/nous/poll/*"
    assert perf_telemetry.normalize_op(f"/api/providers/oauth/sessions/{key}") \
        == "/api/providers/oauth/sessions/*"
    for _ in range(64):  # every draw of the real mint folds (full-alphabet coverage)
        sid = secrets.token_urlsafe(16)
        assert perf_telemetry.normalize_op(f"/api/providers/oauth/nous/poll/{sid}") \
            == "/api/providers/oauth/nous/poll/*"
    # Route-literal guardrail: 19-char literals are the longest real segments; they stay intact.
    assert perf_telemetry.normalize_op("/api/gateway-connections/last-used") \
        == "/api/gateway-connections/last-used"
    assert perf_telemetry.normalize_op("/api/plugins/advanced-delegation/presets") \
        == "/api/plugins/advanced-delegation/presets"


# ── (f) one aggregate per stream ─────────────────────────────────────────────


def test_turn_stream_emits_one_aggregate_not_per_delta_records(capture):
    from tui_gateway.stream_segments import TurnSegments

    segments = TurnSegments()
    for i in range(200):  # 200 coalesced token deltas -> ZERO per-frame records
        segments.delta(f"chunk-{i} ")
    perf_telemetry.note_turn_stream_closed(segments, "sess-42", {"transport": _Transport()})
    lines = capture.lines()
    assert len(lines) == 1, lines
    line = lines[0]
    assert "kind=stream" in line and "frames=200" in line and "proto=ws" in line
    assert "conn=sess-42" in line
    ttfb = float(re.search(r"\bttfb_ms=([\d.]+)", line).group(1))
    total = float(re.search(r"\bms=([\d.]+)", line).group(1))
    assert 0 <= ttfb <= total


def test_sse_stream_on_real_server_reports_frames_and_ttfb(capture):
    """Round-1 review: a REAL aiohttp TestServer whose handler prepares and writes every frame
    INSIDE itself (the shape of _prepare_sse_response). The e74a326fad middleware wrapped
    write/write_eof only after the handler returned and recorded frames=0 with no ttfb_ms —
    this test fails on that head and pins the prepare-time wrap. One aggregate, never per-frame.
    """
    import asyncio

    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    from gateway.platforms.api_server_perf import api_perf_middleware, build_api_app

    frames_at_first_write = []

    async def _go():
        async def handler(request):
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            for i in range(12):
                await resp.write(f"data: frame {i}\n\n".encode())
                if not frames_at_first_write:
                    frames_at_first_write.append(len(capture.lines()))  # nothing logged mid-stream
                await asyncio.sleep(0.05)  # health: allow HX013 -- the spread IS the behaviour under test: ttfb_ms must be measured strictly inside the stream window
            await resp.write_eof()
            return resp

        app = build_api_app(middlewares=[api_perf_middleware])
        app.router.add_post("/v1/chat/completions", handler)
        async with TestClient(TestServer(app)) as client:
            async with client.post("/v1/chat/completions") as resp:
                assert resp.status == 200
                return (await resp.read()).count(b"data: frame")

    frames_seen = asyncio.run(_go())
    assert frames_seen == 12  # the client really got the stream the record claims to measure
    # Mid-stream witness (rid pair, card t_9b6e840a): at the first frame the ONLY line
    # written is the middleware's method-entry record — still zero aggregates, zero
    # per-frame lines (the e74a326fad bug this test was born to catch).
    assert frames_at_first_write == [1], frames_at_first_write
    assert capture.lines()[0].count("kind=enter") == 1, capture.lines()
    lines = [ln for ln in capture.lines() if "surface=api_server" in ln]
    # rid pair (card t_9b6e840a): the middleware's entry line + the ONE aggregate the
    # eof wrapper closes after the middleware returns (re-bound from the state box).
    assert len(lines) == 2, lines
    entry, line = lines
    assert "kind=enter" in entry, entry
    m = re.search(r"\brid=([0-9a-f]{8})\b", entry)
    assert m is not None and f"rid={m.group(1)}" in line, lines
    assert "kind=stream" in line and "frames=12" in line
    assert "op=/v1/chat/completions" in line and "status=ok" in line
    ttfb = float(re.search(r"\bttfb_ms=([\d.]+)", line).group(1))
    total = float(re.search(r"\bms=([\d.]+)", line).group(1))
    assert 0 <= ttfb < total, line


def test_sse_handler_crash_reports_one_error_stream_record(capture):
    """A stream that dies mid-body is a hotspot too: exactly ONE record, kind=stream,
    status=error, and the frames already flushed still count."""
    import asyncio

    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    from gateway.platforms.api_server_perf import api_perf_middleware, build_api_app

    async def _go():
        async def handler(request):
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(b"data: one\n\n")
            await resp.write(b"data: two\n\n")
            raise RuntimeError("mid-stream boom")

        app = build_api_app(middlewares=[api_perf_middleware])
        app.router.add_post("/v1/responses", handler)
        async with TestClient(TestServer(app)) as client:
            with contextlib.suppress(Exception):  # a cut mid-stream reply may surface either way
                await client.post("/v1/responses")

    asyncio.run(_go())
    lines = [ln for ln in capture.lines() if "surface=api_server" in ln]
    # rid pair (card t_9b6e840a): the crash aggregate (status=error) joins its entry line.
    assert len(lines) == 2, lines
    entry, line = lines
    assert "kind=enter" in entry, entry
    m = re.search(r"\brid=([0-9a-f]{8})\b", entry)
    assert m is not None and f"rid={m.group(1)}" in line, lines
    assert "kind=stream" in line and "status=error" in line and "frames=2" in line


def test_sse_writes_emit_nothing_until_the_stream_closes(off):
    # Gate-off pass-through of the RAW LINE: the surface is always installed (Decision 7), but
    # a non-stream response wraps nothing and logs nothing while the knob is off. (The knob-ON
    # batching is pinned structurally by the one-line assertions in the real-server tests above.)
    import asyncio

    from gateway.platforms.api_server_perf import api_perf_middleware

    calls = []

    class _Resp:
        status = 200
        content_type = "application/json"

        async def write(self, data):
            calls.append(data)

    class _MatchInfo:
        route = None

    class _Req:
        path = "/v1/chat/completions"
        remote = None
        match_info = _MatchInfo()

        def __init__(self):
            self._storage = {}  # the real aiohttp Request is a MutableMapping; the always-on
                                # middleware parks its state box there (Decision 7)

        def __setitem__(self, key, value):
            self._storage[key] = value

        def get(self, key, default=None):
            return self._storage.get(key, default)

    async def handler(request):
        return _Resp()

    resp = asyncio.run(api_perf_middleware(_Req(), handler))
    assert resp.status == 200  # gate off: middleware passes through, wraps nothing
    assert off.lines() == []


def test_prepare_hook_is_registered_even_with_the_knob_off(off):
    """Decision 7 (2026-12-10) supersedes the e74a326fad gate-off shape: the stream families
    need ttfb/frames with the knob OFF too, so the perf surface is always installed and the
    knob drops only the log record (pinned by the zero-lines assertions throughout this file)."""
    from aiohttp import web

    from gateway.platforms.api_server_perf import build_api_app

    app = build_api_app(middlewares=[])
    assert len(list(app.on_response_prepare)) == 1
    assert isinstance(app, web.Application)
    assert off.lines() == []  # the raw-log half is still knob-gated


def test_dashboard_sse_route_records_event_count_not_a_timed_request(capture):
    """Round-1 review: through BaseHTTPMiddleware, call_next returns Starlette's
    _StreamingResponse wrapper whose media_type attribute is None — the e74a326fad check
    (media_type == "text/event-stream") could never fire and timed every dashboard stream as
    kind=request. This drives the REAL production middleware through a real FastAPI stack and
    asserts the header-based check: SSE → kind=event-count, no ms (out-of-scope rule: header
    time says nothing about a stream's duration)."""
    import asyncio

    asyncio.run(_drive_dashboard_sse_route(capture))


async def _drive_dashboard_sse_route(capture):
    import httpx
    from fastapi.responses import StreamingResponse

    from hermes_cli import web_server as W

    # Kept under the 20-char opaque-segment fold (card t_d3ed71a9): a longer probe name would
    # be recorded as op=/* and the capture filter below (path substring) would match nothing.
    probe_path = "/__perf_sse_probe"

    async def _sse_probe():
        async def gen():
            yield b"data: one\n\n"
            yield b"data: two\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")

    W.app.get(probe_path)(_sse_probe)
    # Hoist above the SPA-fallback {path:path} catch-alls (427 import-time routes; a late
    # appended one is shadowed and 404s before ever reaching the handler).
    W.app.router.routes.insert(0, W.app.router.routes.pop())

    try:
        # Loopback base_url so the Host-header boundary middleware accepts it (the self-test
        # precedent); the session header answers the auth middleware the SPA itself uses.
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=W.app),
                                     base_url="http://127.0.0.1") as client:
            async with client.stream("GET", probe_path,
                                     headers={W._SESSION_HEADER_NAME: W._SESSION_TOKEN}) as resp:
                body = b""
                async for chunk in resp.aiter_bytes():
                    body += chunk
                assert resp.status_code == 200
    finally:
        W.app.router.routes[:] = [r for r in W.app.router.routes
                                  if getattr(r, "path", None) != probe_path]
    assert b"data: one" in body  # the stream really streamed through the real middleware stack
    lines = [ln for ln in capture.lines() if probe_path in ln]
    # rid pair (card t_9b6e840a): the middleware writes the entry line too — the SSE
    # exchange is entry + ONE event-count line, joined by rid, still never timed.
    assert len(lines) == 2, lines
    entry, done = lines
    assert "kind=enter" in entry and "kind=event-count" in done, lines
    assert done.count(" ms=") == 0, done  # timed-at-header would be the bug
    assert "surface=dashboard" in done and "status=200" in done
    m = re.search(r"\brid=([0-9a-f]{8})\b", entry)
    assert m is not None and f"rid={m.group(1)}" in done, lines


# ── declared long-poll: stream aggregate, never the request histogram ────────


def test_long_poll_http_finishes_as_one_stream_aggregate(capture):
    """Card 8959 (/pc/next parks 25 s BY DESIGN): a declared long-poll emits kind=stream — one
    aggregate at close (Decision 2) — never kind=request. No ttfb/fields the family carries
    but a long-poll cannot mean: it delivers one body at close, so ttfb_ms/frames stay absent
    and only the park duration rides in ``ms``."""
    t0 = perf_telemetry.now()
    perf_telemetry.finish_http(t0, surface="dashboard",
                               path="/api/plugins/conduit_push/pc/next", route=None,
                               conn="10.0.0.9", status=200, long_poll=True)
    lines = [ln for ln in capture.lines() if "pc/next" in ln]
    assert len(lines) == 1, lines
    assert "kind=stream" in lines[0], lines[0]
    assert " ms=" in lines[0] and "status=200" in lines[0], lines[0]
    assert "frames=" not in lines[0] and "ttfb_ms=" not in lines[0], lines[0]


def test_long_poll_moves_the_metric_to_the_stream_family(capture, metrics):
    """The metrics half (Decision 7): the park lands in hermes_perf_stream_total_seconds and
    adds NOTHING to the request-duration histogram — that pollution is the card's defect."""
    probe_op = "/api/plugins/conduit_push/__perf_family_probe"
    t0 = perf_telemetry.now()
    perf_telemetry.finish_http(t0, surface="dashboard", path=probe_op, route=None,
                               conn="10.0.0.9", status=200, long_poll=True)
    text = perf_metrics.render()
    labels = (f'proto="http",surface="dashboard",op="{probe_op}",status_class="ok",'
              f'proc="{_FIXTURE_PROC}"')
    assert f'hermes_perf_stream_total_seconds_count{{{labels}}}' in text
    assert f'hermes_perf_request_duration_seconds_count{{{labels}}}' not in text


def test_streaming_wins_over_a_long_poll_declaration(capture):
    """An SSE response that also declares long-poll stays kind=event-count: the out-of-scope
    rule (header time says nothing about a stream) must not be downgraded to a timed
    aggregate. streaming is checked first, deliberately."""
    t0 = perf_telemetry.now()
    perf_telemetry.finish_http(t0, surface="dashboard", path="/api/both-shapes", route=None,
                               conn="c", status=200, streaming=True, long_poll=True)
    lines = [ln for ln in capture.lines() if "op=/api/both-shapes" in ln]
    assert len(lines) == 1, lines
    assert "kind=event-count" in lines[0] and " ms=" not in lines[0], lines[0]


def test_dashboard_declared_long_poll_moves_out_of_the_request_histogram(capture):
    """Drives the REAL production middleware (same shape as the SSE middleware test): a route
    whose response carries ``X-Hermes-Perf-Kind: long-poll`` records kind=stream with the
    park duration — the plugin's honest park moves out of request-duration semantics."""
    import asyncio

    asyncio.run(_drive_dashboard_long_poll_route(capture))


async def _drive_dashboard_long_poll_route(capture):
    import httpx
    from fastapi.responses import JSONResponse

    from hermes_cli import web_server as W

    # Kept under the 20-char opaque-segment fold (card t_d3ed71a9), like the SSE probe sibling.
    probe_path = "/__perf_lp_probe"

    async def _lp_probe():
        return JSONResponse({"ok": True, "requests": []},
                            headers={"X-Hermes-Perf-Kind": "long-poll"})

    W.app.get(probe_path)(_lp_probe)
    # Hoist above the SPA-fallback {path:path} catch-alls (the SSE probe test's precedent).
    W.app.router.routes.insert(0, W.app.router.routes.pop())

    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=W.app),
                                     base_url="http://127.0.0.1") as client:
            resp = await client.get(probe_path,
                                    headers={W._SESSION_HEADER_NAME: W._SESSION_TOKEN})
            assert resp.status_code == 200
            assert resp.headers.get("x-hermes-perf-kind") == "long-poll"
    finally:
        W.app.router.routes[:] = [r for r in W.app.router.routes
                                  if getattr(r, "path", None) != probe_path]
    lines = [ln for ln in capture.lines() if probe_path in ln]
    # rid pair (card t_9b6e840a): entry line + the ONE stream-aggregate line.
    assert len(lines) == 2, lines
    entry, done = lines
    assert "kind=enter" in entry and "kind=stream" in done, lines
    assert "surface=dashboard" in done and " ms=" in done and "status=200" in done, done
    m = re.search(r"\brid=([0-9a-f]{8})\b", entry)
    assert m is not None and f"rid={m.group(1)}" in done, lines


# ── relay: send stamp → settle result ────────────────────────────────────────


def test_relay_round_trip_records_settle_status(capture):
    class _Relay:
        _platform = "telegram"
        _bot_id = "bot1"

    t0 = time.monotonic() - 0.5
    perf_telemetry.finish_relay(t0, _Relay(), {"op": "send_message"}, "ok")
    perf_telemetry.finish_relay(time.monotonic(), _Relay(), {}, "timeout")
    ok, timeout = capture.lines()
    assert "proto=relay" in ok and "op=send_message" in ok and "status=ok" in ok
    assert "conn=telegram:bot1" in ok
    assert "status=timeout" in timeout and "op=<no-op>" in timeout
    assert float(re.search(r"\bms=([\d.]+)", ok).group(1)) >= 500


def test_parse_error_is_a_kind_error_record(capture):
    perf_telemetry.emit_error(proto="stdio", surface="tui_gateway.rpc",
                              op="<parse-error>", conn="pid9")
    line = capture.lines()[0]
    assert "kind=error" in line and "op=<parse-error>" in line and "status=error" in line


# ── notifications/push lanes: kind=event-count, no ms ────────────────────────


def test_notification_is_an_event_count_without_ms(capture):
    perf_telemetry.finish_ws(0.0, {"method": "event.ping"}, None, _Transport())
    perf_telemetry.finish_stdio(0.0, {"method": "event.ping"}, None)
    lines = capture.lines()
    assert len(lines) == 2
    for line in lines:
        assert "kind=event-count" in line and "ms=" not in line


def test_pool_lane_reply_is_not_double_recorded(capture):
    # finish_ws sees resp=None with an id when the pool owns the exchange: no record here.
    perf_telemetry.finish_ws(0.0, {"id": 9, "method": "session.prompt"}, None, _Transport())
    assert capture.lines() == []


# ── dedicated file + rotation budget (Decision 3) ────────────────────────────


def test_records_land_in_their_own_file_with_logfmt_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(perf_telemetry, "ENABLED", True)
    monkeypatch.setattr(perf_telemetry, "_installed", False)
    root_level = logging.getLogger().level
    try:
        assert perf_telemetry.install(log_dir=tmp_path) is True
        assert logging.getLogger().level == root_level  # install never raises the global level
        sink = logging.getLogger(perf_telemetry.TELEMETRY_LOGGER_NAME)
        assert sink.propagate is False  # never a copy into root's handlers (stdout is the RPC pipe)
        perf_telemetry.finish_http(0.0, surface="dashboard", path="/api/health",
                                   route="/api/health", conn="127.0.0.1", status=200)
        import hermes_logging

        hermes_logging.flush_log_queue()
        lines = (tmp_path / perf_telemetry.LOG_FILENAME).read_text().splitlines()
    finally:
        monkeypatch.setattr(perf_telemetry, "_installed", False)
    assert len(lines) == 1
    assert _TS_LINE_RE.match(lines[0]), lines[0]
    fields = dict(pair.split("=", 1) for pair in lines[0].split()[1:])
    assert fields["proto"] == "http" and fields["status"] == "200"
    assert json.dumps(fields)  # logfmt values are single-token; nothing broke the line shape


# ── raw-log placement: ONE file, never split by profile routing (card t_564409b9) ─
#
# Production incident (audit 2026-12-13): the multiplexer's record-home routing
# (_ProfileRoutingFileHandler, #97489) treats the perf stream like any other component log and
# rewrites it into a router as soon as the process adopts a second profile home. Worker RPCs
# are served under their profile's HOME override, so the entire worker stream moved out of
# ~/.hermes/logs/perf-telemetry.log into per-profile copies — measured over one identical
# hour: 101,240 prompt.receipt exchanges counted in Prometheus vs 3 lines written to the file
# every grep reads (the profile files held the rest). The metrics half counts PER PROCESS and
# never routes; the ADR-293 raw half is ONE dedicated file per process — the two artefacts are
# only comparable if the raw stream stays whole. Profile attribution rides on the line
# instead (profile=<name> when served under a HOME override).


@pytest.fixture
def routed_logging(tmp_path, monkeypatch):
    """A multiplexer-shaped logging stack: main home logging, one profile home, knob ON.

    Unlike the capture fixture this writes real files through the queue machinery, so it
    tears the whole stack down (queued handlers, telemetry logger, install flag).
    """
    import hermes_logging

    main_home = tmp_path / "main"
    profile_home = tmp_path / "profiles" / "beta"
    profile_home.mkdir(parents=True)
    monkeypatch.setattr(perf_telemetry, "ENABLED", True)
    monkeypatch.setattr(perf_telemetry, "_installed", False)
    hermes_logging.setup_logging(hermes_home=main_home)
    telemetry = logging.getLogger(perf_telemetry.TELEMETRY_LOGGER_NAME)
    old_propagate = telemetry.propagate
    try:
        yield type("Routed", (), {"main": main_home, "profile": profile_home,
                                  "hl": hermes_logging})()
    finally:
        hermes_logging._reset_queued_handlers()
        for handler in list(telemetry.handlers):
            telemetry.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass
        telemetry.propagate = old_propagate
        monkeypatch.setattr(perf_telemetry, "_installed", False)


def _emit_under_profile(ctx, method, n):
    """Fire *n* pool-lane worker RPC completions served under the profile's HOME override."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    for _ in range(n):
        token = set_hermes_home_override(ctx.profile)
        try:
            perf_telemetry.finish_pool(0.0, method, _Transport(), {"result": {"ok": True}})
        finally:
            reset_hermes_home_override(token)


def test_worker_records_stay_in_the_single_raw_log(routed_logging, metrics):
    """Production ordering: perf installs, THEN the second home is adopted (routing on).

    The card's equality, in one assertion pair: N worker exchanges counted == N lines in the
    one raw log the whole fleet greps; no per-profile perf file appears; attribution survives
    the merge as ``profile=``; desktop records under the process home are unaffected.
    """
    assert perf_telemetry.install(log_dir=routed_logging.main / "logs") is True
    assert routed_logging.hl.enable_profile_log_routing(
        [routed_logging.main, routed_logging.profile]) is True

    _emit_under_profile(routed_logging, "prompt.receipt", 5)
    for _ in range(3):
        perf_telemetry.finish_ws(0.0, {"id": 8, "method": "session.active_list"},
                                 {"result": {}}, _Transport())
    routed_logging.hl.flush_log_queue()

    text = (routed_logging.main / "logs" / perf_telemetry.LOG_FILENAME).read_text(
        encoding="utf-8-sig")
    worker_lines = [ln for ln in text.splitlines() if "op=prompt.receipt " in ln]
    assert len(worker_lines) == 5, text
    assert all("profile=beta" in ln for ln in worker_lines)
    assert not (routed_logging.profile / "logs" / perf_telemetry.LOG_FILENAME).exists()
    counted = _count(metrics.render(), "hermes_perf_request_duration_seconds",
                     [("proto", "ws"), ("surface", "tui_gateway.rpc"),
                      ("op", "prompt.receipt"), ("status_class", "ok")])
    assert counted == len(worker_lines) == 5


def test_perf_install_after_routing_stays_single_file(routed_logging, metrics):
    """Late-component ordering: routing already on when perf installs (gateway after-the-fact).

    ``_add_rotating_handler`` must not wrap the raw-log handler into a router for this
    ordering either; the structural check pins WHY (a router would split the stream again),
    not just the symptom.
    """
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    hl = routed_logging.hl
    assert hl.enable_profile_log_routing([routed_logging.main, routed_logging.profile]) is True
    assert perf_telemetry.install(log_dir=routed_logging.main / "logs") is True
    perf_handlers = [h for h in hl._queued_file_handlers
                     if str(getattr(h, "baseFilename", "")).endswith(perf_telemetry.LOG_FILENAME)]
    assert perf_handlers, "install() never reached the queued handlers"
    assert all(not isinstance(h, hl._ProfileRoutingFileHandler) for h in perf_handlers)

    token = set_hermes_home_override(routed_logging.profile)
    try:
        perf_telemetry.finish_stdio(0.0, {"id": 1, "method": "worker.persist"}, {"result": {}})
    finally:
        reset_hermes_home_override(token)
    hl.flush_log_queue()

    text = (routed_logging.main / "logs" / perf_telemetry.LOG_FILENAME).read_text(
        encoding="utf-8-sig")
    assert "op=worker.persist" in text and "profile=beta" in text
    assert not (routed_logging.profile / "logs" / perf_telemetry.LOG_FILENAME).exists()


def test_general_logs_keep_routing_after_the_perf_exemption(routed_logging):
    """Anti-overcorrection: the exemption is the perf STREAM, not profile routing itself.

    agent.log must keep #97489's record-home routing, and records with no HOME override
    must not grow a profile field.
    """
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    assert perf_telemetry.install(log_dir=routed_logging.main / "logs") is True
    assert routed_logging.hl.enable_profile_log_routing(
        [routed_logging.main, routed_logging.profile]) is True
    logger = logging.getLogger("gateway.routing-still-works")

    token = set_hermes_home_override(routed_logging.profile)
    try:
        logger.warning("agent-log-still-routes")
    finally:
        reset_hermes_home_override(token)
    perf_telemetry.finish_stdio(0.0, {"id": 2, "method": "session.active_list"},
                                {"result": {}})
    routed_logging.hl.flush_log_queue()

    routed_agent = (routed_logging.profile / "logs" / "agent.log").read_text(encoding="utf-8-sig")
    assert "agent-log-still-routes" in routed_agent
    plain = (routed_logging.main / "logs" / perf_telemetry.LOG_FILENAME).read_text(
        encoding="utf-8-sig")
    assert "op=session.active_list" in plain and "profile=" not in plain


# ── Decision 7: always-on bounded metrics (t_208de21a acceptance set) ────────
#
# The knob NEVER gates the registry (Evan 2026-12-09: correlation against the other
# hermes_* series is worthless if the metric exists only inside a manual window).
# Labels are exactly proto/surface/op/status_class/proc (proc added 2026-12-11 by
# t_e6042319 — it is the ONLY thing distinguishing the two daemons' series, and what
# keeps the client_golang one-file-per-dir precondition true across per-daemon files).
# The conn tag the raw log carries is deliberately absent. Buckets are the fixed
# 1 ms..300 s ladder (ceiling 30 s -> 300 s by the 2026-12-13 ADR-293 amendment,
# card t_dae96861); the op cap is 500 with the tail folded into "unmatched"; the
# textfile lands atomically in the collector dir.

# Identity source of truth: the argv tails measured LIVE 2026-12-11 from
# /proc/<MainPID>/cmdline of the two user units (argv[1:] is exactly the subcommand
# tail after the launcher program — hermes boots as `python -I -c <bootstrap> …`).
# Pinned by test: if a unit's ExecStart shape changes, the identity map must change
# with it; that is what keeps the writer gate honest.
GATEWAY_ARGV = ["hermes", "gateway", "run"]
SERVE_ARGV = ["hermes", "dashboard", "--skip-build", "--no-open", "--host", "0.0.0.0",
              "--port", "9119"]

# The identity the `metrics` fixture boots every test under (fixture docstring).
_FIXTURE_PROC = "gateway"


@pytest.fixture
def metrics(monkeypatch):
    """Fresh registry per test, writer thread suppressed (exposition is tested through
    explicit ``write_textfile`` calls; the live thread gets its own pinned test).
    Default identity: the gateway unit's argv, so every rendered series carries
    proc="gateway" — tests wanting serve/none swap ``sys.argv`` themselves."""
    monkeypatch.setattr(perf_metrics.sys, "argv", list(GATEWAY_ARGV))
    perf_metrics.reset()
    monkeypatch.setattr(perf_metrics, "_writer_started", True)
    yield perf_metrics
    perf_metrics.reset()


def _count(text, family, labels):
    """Value of the family's _count line for an exact label set (+ the fixture's
    proc identity), or None if absent."""
    base = ",".join(f'{k}="{v}"' for k, v in list(labels) + [("proc", _FIXTURE_PROC)])
    line = next((ln for ln in text.splitlines() if ln.startswith(f"{family}_count{{{base}}}")),
                None)
    return None if line is None else int(line.rsplit(" ", 1)[1])


def _live_writer_threads():
    """Live threads carrying the production writer's exact name (the leak census)."""
    return [t for t in threading.enumerate() if t.name == "perf-metrics-writer"]


def test_metrics_always_on_with_knob_unset(off, metrics, monkeypatch):
    # The card's always-on proof: knob TRULY unset, raw log silent, series present anyway.
    monkeypatch.delenv("HERMES_PERF_TELEMETRY", raising=False)
    assert perf_telemetry.ENABLED is False
    t0 = time.monotonic() - 0.05
    perf_telemetry.finish_ws(t0, {"id": 1, "method": "ping"}, {"result": {}}, _Transport())
    perf_telemetry.finish_http(t0, surface="api_server", path="/v1/chat/completions",
                               route="/v1/chat/completions", conn="10.0.0.2", status=500)
    assert off.lines() == []  # the raw log stays knob-gated
    text = metrics.render()
    assert _count(text, "hermes_perf_request_duration_seconds",
                  [("proto", "ws"), ("surface", "tui_gateway.rpc"),
                   ("op", "ping"), ("status_class", "ok")]) == 1
    assert _count(text, "hermes_perf_request_duration_seconds",
                  [("proto", "http"), ("surface", "api_server"),
                   ("op", "/v1/chat/completions"), ("status_class", "error")]) == 1


def test_status_class_label_is_bounded_ok_or_error(metrics):
    # 4xx is client-caused and reads ok (the server completed the exchange); 5xx, the RPC
    # error dict and the relay timeout/error words read error. Only these two values exist.
    t0 = time.monotonic() - 0.01
    for status in (200, 404, 500, "error"):
        perf_telemetry.finish_http(t0, surface="dashboard", path="/api/x",
                                   route=f"/api/x/{status}", conn="c", status=status)

    class _R:
        _platform = "telegram"
        _bot_id = "b"

    perf_telemetry.finish_relay(t0, _R(), {"op": "send_message"}, "timeout")
    text = metrics.render()
    assert set(re.findall(r'status_class="([^"]+)"', text)) == {"ok", "error"}
    for code, klass in (("200", "ok"), ("404", "ok"), ("500", "error"), ("error", "error")):
        assert _count(text, "hermes_perf_request_duration_seconds",
                      [("proto", "http"), ("surface", "dashboard"),
                       ("op", f"/api/x/{code}"), ("status_class", klass)]) == 1, code
    assert _count(text, "hermes_perf_request_duration_seconds",
                  [("proto", "relay"), ("surface", "relay"),
                   ("op", "send_message"), ("status_class", "error")]) == 1


def test_exposition_shape_and_fixed_bucket_ladder(metrics):
    metrics.observe(kind="request", proto="ws", surface="s", op="ping", ms=0.05, status="ok")
    text = metrics.render()
    assert "# TYPE hermes_perf_request_duration_seconds histogram" in text
    # Fixed buckets 1 ms..300 s, verbatim from the ADR (ceiling raised from 30 s by
    # the 2026-12-13 amendment, card t_dae96861) — never deployment-configurable.
    assert metrics.BUCKETS_S == (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5,
                                 5, 10, 30, 60, 120, 300)
    les = re.findall(r'hermes_perf_request_duration_seconds_bucket\{[^}]*,le="([^"]+)"\}', text)
    assert les[-1] == "+Inf"
    assert set(les[:-1]) <= {repr(b) for b in metrics.BUCKETS_S}


def test_bucket_assignment_inclusive_at_boundary_and_capped_at_inf(metrics):
    metrics.observe(kind="request", proto="ws", surface="s", op="exact", ms=1.0, status="ok")
    metrics.observe(kind="request", proto="ws", surface="s", op="honest", ms=45_000.0,
                    status="ok")
    metrics.observe(kind="request", proto="ws", surface="s", op="over", ms=301_000.0,
                    status="ok")
    text = metrics.render()

    def buckets_of(op):
        pat = (r'hermes_perf_request_duration_seconds_bucket\{[^}]*op="' + re.escape(op)
               + r'"[^}]*,le="([^"]+)"\} (\d+)')
        return dict((m[0], int(m[1])) for m in re.findall(pat, text))

    assert buckets_of("exact")["0.001"] == 1  # le=boundary is INCLUSIVE: 0.001s lands in le=0.001
    # 45 s used to land ONLY in +Inf — the 30 s ceiling could not see it (telemetry
    # lying, card t_dae96861). The extended ladder measures it: le=60 and up.
    assert buckets_of("honest") == {"60": 1, "120": 1, "300": 1, "+Inf": 1}
    assert buckets_of("over") == {"+Inf": 1}  # >300 s lands only in +Inf


def test_stream_families_get_one_observation_per_stream(metrics):
    t0 = time.monotonic() - 0.3
    perf_telemetry.finish_stream(t0, proto="ws", surface="tui_gateway.turn", op="turn",
                                 conn="sess-1", first_byte_s=0.05, frames=12)
    key = [("proto", "ws"), ("surface", "tui_gateway.turn"),
           ("op", "turn"), ("status_class", "ok")]
    text = metrics.render()
    for family in ("hermes_perf_stream_ttfb_seconds", "hermes_perf_stream_total_seconds",
                   "hermes_perf_stream_frames"):
        assert _count(text, family, key) == 1, family  # ONE observation per aggregate
    frames_sum = next(ln for ln in text.splitlines()
                      if ln.startswith("hermes_perf_stream_frames_sum{"))
    assert frames_sum.endswith(" 12.0")  # _sum is the total frames delivered

    # A stream that never flushed a frame: total/frames land, ttfb stays absent (never 0).
    t1 = time.monotonic() - 0.1
    perf_telemetry.finish_stream(t1, proto="http", surface="api_server", op="/v1/x", conn="c",
                                 first_byte_s=None, frames=0)
    key_h = [("proto", "http"), ("surface", "api_server"),
             ("op", "/v1/x"), ("status_class", "ok")]
    text = metrics.render()
    assert _count(text, "hermes_perf_stream_ttfb_seconds", key_h) is None
    assert _count(text, "hermes_perf_stream_total_seconds", key_h) == 1
    assert _count(text, "hermes_perf_stream_frames", key_h) == 1


def test_events_counter_covers_notification_and_sse_lanes(metrics):
    # kind=event-count is counted, never timed: a counter family, no buckets, no ms.
    perf_telemetry.finish_ws(0.0, {"method": "event.ping"}, None, _Transport())
    perf_telemetry.finish_http(0.0, surface="dashboard", path="/api/push", route="/api/push",
                               conn="c", status=200, streaming=True)
    text = metrics.render()
    assert ('hermes_perf_events_total{proto="ws",surface="tui_gateway.rpc",op="event.ping",'
            f'proc="{_FIXTURE_PROC}"}} 1') in text
    assert ('hermes_perf_events_total{proto="http",surface="dashboard",op="/api/push",'
            f'proc="{_FIXTURE_PROC}"}} 1') in text


def test_op_cap_folds_lowest_count_tail_into_unmatched(metrics, caplog):
    with caplog.at_level(logging.WARNING, logger="perf_metrics"):
        for i in range(500):
            metrics.observe(kind="request", proto="ws", surface="s", op=f"op{i}",
                            ms=5.0, status="ok")
        for _ in range(4):  # op0 becomes the standout: the fold keeps TOP ops by count
            metrics.observe(kind="request", proto="ws", surface="s", op="op0",
                            ms=5.0, status="ok")
        assert 'op="unmatched",status_class' not in metrics.render()  # cap not exceeded yet
        # (series lines carry the op label right before status_class; the folds HELP text
        # mentions op="unmatched" in prose and must not be mistaken for a series)
        metrics.observe(kind="request", proto="ws", surface="s", op="op500", ms=5.0, status="ok")
    text = metrics.render()
    assert 'op="op500"' in text and 'op="unmatched"' in text
    assert _count(text, "hermes_perf_request_duration_seconds",
                  [("proto", "ws"), ("surface", "s"),
                   ("op", "op0"), ("status_class", "ok")]) == 5  # the standout survived
    total = sum(int(ln.rsplit(" ", 1)[1]) for ln in text.splitlines()
                if ln.startswith("hermes_perf_request_duration_seconds_count{"))
    assert total == 505  # totals are conserved across the fold
    assert f'hermes_perf_metrics_op_folds_total{{proc="{_FIXTURE_PROC}"}} 1' in text
    warned = lambda: sum(1 for r in caplog.records if "folding the lowest-count" in r.getMessage())
    assert warned() == 1
    metrics.observe(kind="request", proto="ws", surface="s", op="op501", ms=5.0, status="ok")
    assert f'hermes_perf_metrics_op_folds_total{{proc="{_FIXTURE_PROC}"}} 2' in metrics.render()
    assert warned() == 1  # ONE WARN, per the contract


def test_exposition_has_no_conn_session_or_scrape_config_labels(metrics):
    # Cardinality doctrine: connection attribution lives in the raw log ONLY; host/instance
    # come from the node scrape config, never baked into the file.
    t0 = time.monotonic() - 0.02
    perf_telemetry.finish_ws(t0, {"id": 1, "method": "ping"}, {"result": {}},
                             _Transport(peer="peer-secret-42"))
    perf_telemetry.finish_http(t0, surface="dashboard", path="/api/h", route="/api/h",
                               conn="10.9.8.7", status=200)
    text = metrics.render()
    assert text  # sanity: there IS content it could have leaked into
    for banned in ('conn=', 'session=', 'host=', 'instance=', "peer-secret-42", "10.9.8.7"):
        assert banned not in text


def test_textfile_write_is_atomic_rename(metrics, tmp_path, monkeypatch):
    t0 = time.monotonic() - 0.01
    perf_telemetry.finish_http(t0, surface="dashboard", path="/api/h", route="/api/h",
                               conn="c", status=200)
    target = tmp_path / "hermes-perf.prom"
    target.write_text("stale garbage\n", encoding="utf-8")
    seen = []
    real_replace = os.replace

    def spy(src, dst, **kwargs):
        seen.append((Path(src), Path(dst)))
        return real_replace(src, dst, **kwargs)

    monkeypatch.setattr(perf_metrics.os, "replace", spy)
    assert metrics.write_textfile(target) is True
    assert seen and seen[0][1] == target  # landed via rename, never a truncating write
    assert seen[0][0].parent == target.parent and seen[0][0] != target
    assert seen[0][0].name.endswith(".tmp")  # node_exporter ignores *.prom.tmp
    body = target.read_text(encoding="utf-8")
    assert "hermes_perf_request_duration_seconds_count" in body and "garbage" not in body
    assert not list(tmp_path.glob("*.tmp"))  # no temp litter left behind
    assert metrics.write_textfile(target) is True  # the 15-30 s rewrite re-runs cleanly


def test_textfile_default_path_lands_in_the_collector_dir(metrics, tmp_path, monkeypatch):
    # The collector-directory convention (node_exporter's textfile dir under $HOME), with
    # no env knob: a retarget for tests is a module-attribute patch, not a deployment
    # knob. The FILE is per identity (t_e6042319): gateway here, serve under the serve
    # unit's argv — one daemon can never overwrite the other's export.
    monkeypatch.setattr(perf_metrics, "_OUT_DEFAULT", str(tmp_path / "collector" / "hermes-perf.prom"))
    metrics.observe(kind="event-count", proto="stdio", surface="s", op="ev")
    assert metrics.write_textfile() is True
    assert (f'hermes_perf_events_total{{proto="stdio",surface="s",op="ev",'
            f'proc="{_FIXTURE_PROC}"}} 1') in \
        (tmp_path / "collector" / "hermes-perf-gateway.prom").read_text(encoding="utf-8")
    # fresh process booting as SERVE: reset drops the memoized identity, the serve
    # unit's argv re-resolves it — the filename follows the identity.
    metrics.reset()
    monkeypatch.setattr(perf_metrics.sys, "argv", list(SERVE_ARGV))
    assert metrics.out_path().name == "hermes-perf-serve.prom"


def test_writer_thread_starts_on_first_observe(metrics, tmp_path, monkeypatch):
    # The thread itself, live: clears the harness marker, tightens the interval, pins the
    # output under tmp_path (production default is the node_exporter textfile directory).
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(metrics, "_writer_started", False)
    monkeypatch.setattr(metrics, "_INTERVAL_S", 0.05)
    monkeypatch.setattr(metrics, "_OUT_DEFAULT", str(tmp_path / "hermes-perf.prom"))
    out = tmp_path / "hermes-perf-gateway.prom"  # per-identity name (fixture argv = gateway)
    metrics.observe(kind="request", proto="ws", surface="s", op="ping", ms=5.0, status="ok")
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and not out.exists():
        time.sleep(0.05)
    assert metrics._writer_started is True
    assert out.exists(), "writer thread never produced the textfile"
    assert "hermes_perf_request_duration_seconds_count" in out.read_text(encoding="utf-8")
    # Teardown contract: reset() — which the fixture's teardown calls — must retire this
    # live loop. A surviving writer outlives the monkeypatched interval/output and loops
    # at production _INTERVAL_S against the real collector dir; the census proves it died.
    metrics.reset()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and _live_writer_threads():
        time.sleep(0.02)
    assert not _live_writer_threads(), "perf-metrics-writer survived reset()"


def test_exposition_carries_liveness_and_failure_families(metrics, tmp_path):
    # A series that merely AGEING must be distinguishable from a series that is flat
    # (the hermes_gateway_cgroup_metrics_last_write_timestamp_seconds precedent).
    # t_e6042319: these families carry proc too — every hermes_perf_* series does.
    target = tmp_path / "hermes-perf.prom"
    assert metrics.write_textfile(target) is True
    body = target.read_text(encoding="utf-8")
    stamp = float(next(ln for ln in body.splitlines()
                       if ln.startswith("hermes_perf_metrics_last_write_timestamp_seconds"))
                  .split()[-1])
    assert abs(stamp - time.time()) < 120
    assert f'hermes_perf_metrics_op_folds_total{{proc="{_FIXTURE_PROC}"}} 0' in body
    assert f'hermes_perf_metrics_failures_total{{proc="{_FIXTURE_PROC}"}} 0' in body


def test_observe_swallows_junk_and_counts_the_failure(metrics):
    # rpc_metrics doctrine: accounting must never fail the exchange it measures — and a
    # swallow must not be silent either (the failures counter is the proof).
    metrics.observe(kind="stream", proto="ws", surface="s", op="t", frames="banana", ms=None)
    metrics.observe(kind="bogus-kind", proto="ws", surface="s", op="t", ms=1.0)
    metrics.observe(kind="request", proto="ws", surface="s", op="ping", ms=5.0, status="ok")
    text = metrics.render()
    assert f'hermes_perf_metrics_failures_total{{proc="{_FIXTURE_PROC}"}} 1' in text  # junk counted; bogus kind ignored
    assert _count(text, "hermes_perf_request_duration_seconds",
                  [("proto", "ws"), ("surface", "s"),
                   ("op", "ping"), ("status_class", "ok")]) == 1


def test_label_values_are_escaped(metrics):
    # ``op`` can carry an attacker-controlled JSON-RPC method name: quotes, backslashes
    # and newlines must not be able to break out of the label and inject series.
    metrics.observe(kind="request", proto='a"b', surface="s", op="x\\y\nz", ms=5.0, status="ok")
    line = next(ln for ln in metrics.render().splitlines()
                if ln.startswith("hermes_perf_request_duration_seconds_count{"))
    assert 'proto="a\\"b"' in line and 'op="x\\\\y\\nz"' in line
    assert line.count("\n") == 0  # one physical line per series, always


def test_metrics_module_carries_no_knob_read():
    # Structural pin of the card's GATE rule: the knob name may appear in PROSE (it is the
    # documented exception), but no environment read of it may exist in the metrics module,
    # and no ENABLED reference at all. The behavioural pin is the always-on test above.
    src = inspect.getsource(perf_metrics)
    assert re.search(r'(environ\.get|env_var_enabled|getenv)\(\s*["\']HERMES_PERF_TELEMETRY',
                     src) is None
    assert "ENABLED" not in src


# ── t_e6042319: per-daemon textfiles make the holder-switch blackout impossible ─
#
# The 2026-12-11 incident: ONE shared hermes-perf.prom behind a process-lifetime
# exclusive flock. On every daemon restart the flock winner decided which process's
# ENTIRE registry Prometheus saw; the loser kept serving real traffic that stayed
# invisible for hours (three blackout windows, 194+137+75 minutes in one day). The
# three tests below are the acceptance set from the card's RCA: (1) both registries
# export under ANY lock interleaving, (2) the client_golang pair-uniqueness invariant
# across the two files, (3) non-daemon identities never write + boot-sweep semantics.

def test_process_identity_is_the_argv_subcommand_token():
    # PE decision A constraint (1): identity derived ONLY from the argv subcommand
    # token, pinned against BOTH real units' ExecStart (GATEWAY_ARGV/SERVE_ARGV above,
    # measured from /proc). Fail-closed: every other shape -> None -> never a writer.
    assert perf_metrics.process_identity(GATEWAY_ARGV) == "gateway"
    assert perf_metrics.process_identity(SERVE_ARGV) == "serve"  # dashboard subcommand!
    for argv in (["hermes"],                                        # bare REPL/unknown
                 ["hermes", "-p", "code-monkey", "ask", "go"],      # kanban worker
                 ["hermes", "worker", "--run-id", "7"],             # dispatched worker
                 ["hermes", "doctor"], ["hermes", "update"],        # one-shot CLIs
                 ["hermes", "restart", "gateway"],                  # NAMES gateway, isn't it
                 ["hermes", "gateway", "status"],                   # not `gateway run`
                 ["hermes", "serve"]):                              # unit runs `dashboard`!
        assert perf_metrics.process_identity(argv) is None, argv


@pytest.mark.skipif(perf_metrics.fcntl is None, reason="POSIX flock semantics")
def test_both_registries_export_under_any_lock_interleaving(metrics, tmp_path, monkeypatch):
    # THE blackout regression. Old protocol: second writer loses the shared directory
    # lock forever -> its whole registry vanishes from Prometheus (card body: 0 plugin
    # series scraped for 137 min while serve served 3238 exchanges). New protocol:
    # per-identity files, per-identity locks — BOTH always export, in any order.
    collector = tmp_path / "collector"
    monkeypatch.setattr(perf_metrics, "_OUT_DEFAULT", str(collector / "hermes-perf.prom"))

    # (a) export phase: gateway generation renders (fixture argv = gateway)...
    metrics.observe(kind="request", proto="http", surface="dashboard",
                    op="/api/plugins/kanban/next", ms=5.0, status="ok")
    assert metrics.write_textfile() is True
    # ...then a SERVE generation (fresh process => fresh registry) renders the SAME op.
    monkeypatch.setattr(perf_metrics.sys, "argv", list(SERVE_ARGV))
    metrics.reset()
    metrics.observe(kind="request", proto="http", surface="dashboard",
                    op="/api/plugins/kanban/next", ms=5.0, status="ok")
    assert metrics.write_textfile() is True

    gw = (collector / "hermes-perf-gateway.prom").read_text(encoding="utf-8")
    sv = (collector / "hermes-perf-serve.prom").read_text(encoding="utf-8")
    assert 'proc="gateway"' in gw and 'op="/api/plugins/kanban/next"' in gw
    assert 'proc="serve"' in sv and 'op="/api/plugins/kanban/next"' in sv

    # (b) lock phase: gateway holds its writer lock for its lifetime; serve acquires
    # its OWN lock while that holder is alive — the retired shared .hermes-perf.lock
    # made exactly this impossible, and that was the blackout. A second gateway or
    # serve process still cannot take over a live file (one writer per file stays).
    metrics.reset()
    monkeypatch.setattr(perf_metrics.sys, "argv", list(GATEWAY_ARGV))
    assert metrics._acquire_writer_lock() is True
    gw_fd = metrics._lock_handle         # gateway's lock fd: kept open below, alive
    assert hasattr(gw_fd, "close")       # real handle (this test is POSIX-only above)
    metrics._lock_handle = None          # (each fresh daemon starts these clean:)
    metrics._PROC = None
    metrics._proc_resolved = False
    monkeypatch.setattr(perf_metrics.sys, "argv", list(SERVE_ARGV))
    assert metrics._acquire_writer_lock() is True   # serve's OWN lock, holder alive
    second_serve_fd = metrics._lock_handle
    metrics._lock_handle = None
    metrics._PROC = None
    metrics._proc_resolved = False
    assert metrics._acquire_writer_lock() is False  # second serve: live file, refuses
    for handle in (gw_fd, second_serve_fd):         # teardown releases both locks
        handle.close()


@pytest.mark.skipif(perf_metrics.fcntl is None, reason="POSIX flock semantics")
def test_no_metric_labels_pair_repeats_across_the_two_files(metrics, tmp_path, monkeypatch):
    # The client_golang one-file-per-dir precondition (duplicate metric+labels across
    # files fails the WHOLE textfile gather) now holds BY CONSTRUCTION: proc makes
    # every pair unique across files — enforced by this test, not by the retired flock.
    collector = tmp_path / "collector"
    monkeypatch.setattr(perf_metrics, "_OUT_DEFAULT", str(collector / "hermes-perf.prom"))
    for argv in (GATEWAY_ARGV, SERVE_ARGV):
        monkeypatch.setattr(perf_metrics.sys, "argv", list(argv))
        metrics.reset()
        metrics.observe(kind="request", proto="http", surface="dashboard",
                        op="/api/plugins/kanban/next", ms=5.0, status="ok")
        metrics.observe(kind="event-count", proto="ws", surface="s", op="kanban.run")
        assert metrics.write_textfile() is True
    files = sorted(collector.glob("*.prom"))
    assert [p.name for p in files] == ["hermes-perf-gateway.prom", "hermes-perf-serve.prom"]

    def pairs(path):
        # Series identity as client_golang sees it: metric name + full label set.
        return {ln.split(" ", 1)[0] for ln in path.read_text(encoding="utf-8").splitlines()
                if ln and not ln.startswith("#")}

    a, b = pairs(files[0]), pairs(files[1])
    assert a and b                       # both files actually carry series
    assert not (a & b)                   # zero metric+labels collisions across files


@pytest.mark.skipif(perf_metrics.fcntl is None, reason="POSIX flock semantics")
def test_non_daemon_never_writes_and_boot_sweep_respects_flock(metrics, tmp_path, monkeypatch):
    # (a) PE constraint A(2): a process with identity None (here: a kanban worker's
    # argv) never starts the writer thread — closes the latent hijack where any
    # short-lived Hermes process could win the OLD global lock and export nothing.
    monkeypatch.setattr(perf_metrics.sys, "argv", ["hermes", "-p", "code-monkey", "ask", "go"])
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)  # harness suppresses anyway
    metrics.reset()
    assert perf_metrics.start_writer() is False
    assert perf_metrics._writer_started is False
    assert not _live_writer_threads()
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "suppressed-again")

    # (b) PE constraint A(3): the boot sweep deletes hermes-perf*.prom whose flock is
    # FREE — crashed residue AND the legacy shared file (dashboards must never be
    # left reading a dead no-proc file) — and NEVER touches a locked (live) file.
    collector = tmp_path / "collector"
    collector.mkdir()
    legacy = collector / "hermes-perf.prom"
    legacy.write_text("legacy ghost\n", encoding="utf-8")
    residue = collector / "hermes-perf-gateway.prom"
    residue.write_text("crashed generation\n", encoding="utf-8")
    live = collector / "hermes-perf-serve.prom"
    live.write_text("live registry\n", encoding="utf-8")
    live_lock = open(collector / ".hermes-perf-serve.lock", "a+b")
    try:
        perf_metrics.fcntl.flock(live_lock.fileno(),
                                 perf_metrics.fcntl.LOCK_EX | perf_metrics.fcntl.LOCK_NB)
        monkeypatch.setattr(perf_metrics, "_OUT_DEFAULT", str(collector / "hermes-perf.prom"))
        monkeypatch.setattr(perf_metrics.sys, "argv", list(GATEWAY_ARGV))
        assert metrics._sweep_stale_files() == 2  # legacy + crashed residue
        assert not legacy.exists()
        assert not residue.exists()               # own dead generation's file too
        assert live.read_text(encoding="utf-8") == "live registry\n"  # locked: untouched
    finally:
        live_lock.close()


# ── honest clock: the request timer starts at frame receive (card t_9d1433b7) ──
#
# Reported ms must cover lane wait + handler + reply write. The stamp is taken at the
# transport read loop and rides the dispatch context so late-closing seams (finish_pool at
# the worker's write, the turn cursor inside the handler) report from the same start.


def test_receive_stamp_rides_and_leaves_the_dispatch_context():
    """bind_receive/receive_t0/reset_receive: visible to every seam closing a record inside
    the same context, gone after the reset; a None stamp binds nothing and resets safely."""
    t0 = perf_telemetry.now()
    assert perf_telemetry.receive_t0() is None  # unbound default (harness, CLI, raw threads)
    token = perf_telemetry.bind_receive(t0)
    try:
        assert perf_telemetry.receive_t0() == t0
    finally:
        perf_telemetry.reset_receive(token)
    assert perf_telemetry.receive_t0() is None
    assert perf_telemetry.bind_receive(None) is None
    perf_telemetry.reset_receive(None)  # safe no-op


def test_finish_pool_reports_from_the_receive_stamp_when_bound(capture):
    """A pool exchange's reported ms covers the wait BEFORE dispatch was reached (the serial
    lane), not just the pool leg: with the receive stamp bound, finish_pool closes against
    it instead of _t_submit — the 55 s resume reporting q_avg=48 ms class of lie."""
    t_submit = perf_telemetry.now()
    token = perf_telemetry.bind_receive(t_submit - 2.0)  # 2 s already spent queued
    try:
        perf_telemetry.finish_pool(t_submit, "session.resume", _Transport(), {"result": {}}, {})
    finally:
        perf_telemetry.reset_receive(token)
    line = capture.lines()[0]
    ms = float(re.search(r"\bms=([\d.]+)", line).group(1))
    assert ms >= 2000, line  # the submit stamp alone would report ~0
    assert "op=session.resume" in line


def test_finish_pool_keeps_the_submit_stamp_without_a_binding(capture):
    """Contexts that never inherited the binding (stdio pool legs, raw threads) keep the old
    semantics: close against _t_submit, nothing invented."""
    t_submit = perf_telemetry.now()
    perf_telemetry.finish_pool(t_submit, "session.prompt", _Transport(), {"result": {}})
    ms = float(re.search(r"\bms=([\d.]+)", capture.lines()[0]).group(1))
    assert 0 <= ms < 1000  # covers only the (immediate) submit -> write leg


def test_turn_segment_clock_starts_at_the_receive_stamp():
    """Stream ttfb belongs to the user experience: with the frame-receive stamp bound, the
    turn cursor starts THERE, so hermes_perf_stream_ttfb_seconds includes the queue wait
    (child card t_01f94025 stitches the dashboard panel on this)."""
    from tui_gateway.stream_segments import TurnSegments

    t_recv = perf_telemetry.now() - 1.5  # the frame arrived 1.5 s before the handler ran
    token = perf_telemetry.bind_receive(t_recv)
    try:
        segments = TurnSegments()
    finally:
        perf_telemetry.reset_receive(token)
    assert segments.t0_s == t_recv  # the clock rode the context, not the construction site
    assert TurnSegments().t0_s > t_recv  # unbound contexts keep construction time


# ── request id (card t_9b6e840a): one short rid follows a request end to end ──
#
# Evan's ask (2026-12-13, verbatim): "A uuid request-id that follows the a request
# end to end that will let us time individual calls by marrying up the request-ids.
# Means each log entry needs to be very clear where it's being called from. Should
# probably be places like method entry and method exit."
#
# The shape (plan C of wiki/analyses/hermes-perf-telemetry-honesty-2026-12-13.md,
# both accepts landed): rid = uuid4 hex, first 8 chars, minted at dispatch entry and
# carried by ContextVar (the t_9d1433b7 receive-stamp carrier's proven pattern: the
# context copy that ``asyncio.to_thread`` and the RPC pool's ``copy_context()`` make).
# One ``kind=enter`` record at method entry; the EXISTING completion record IS the
# method-exit record (its kind is unchanged — relabelling would break the metrics
# kind routing and every saved query). Evan's volume ruling: "Record all of them" —
# nothing is sampled. Hard rule: rid NEVER becomes a Prometheus label (the audit's
# head-death arithmetic); these tests are the pin.


_RID_IN_LINE_RE = re.compile(r"\brid=([0-9a-f]{8})(?:\s|$)")


def _rid_of(line: str) -> str | None:
    match = _RID_IN_LINE_RE.search(line)
    return match.group(1) if match else None


def test_begin_request_mints_binds_and_resets(capture):
    """rid is 8 hex chars, live between begin and end, gone after; end is None-safe."""
    assert perf_telemetry.current_rid() is None  # unbound default (harnesses, CLI, raw threads)
    token = perf_telemetry.begin_request(proto="http", surface="dashboard",
                                         op="/api/x", conn="1.2.3.4")
    try:
        rid = perf_telemetry.current_rid()
        assert rid is not None and re.fullmatch(r"[0-9a-f]{8}", rid), rid
        entry = capture.lines()[0]
        assert _rid_of(entry) == rid, entry  # the entry record carries the rid it was minted for
        assert "kind=enter" in entry, entry
    finally:
        perf_telemetry.end_request(token)
    assert perf_telemetry.current_rid() is None
    perf_telemetry.end_request(None)  # safe no-op on the None token (knob-off callers)


def test_minted_rids_do_not_collide_at_small_scale(capture):
    """32-bit id space sanity: a sample of mints is distinct. (The documented trade: at
    ~2.7M records/day the 30-day birthday expectation is nonzero — queries join rid
    inside a narrow time window, and conn/op disambiguate the rare same-window twin.)"""
    rids = set()
    for _ in range(2000):
        token = perf_telemetry.begin_request(proto="http", surface="dashboard",
                                             op="/api/x", conn="c")
        rids.add(perf_telemetry.current_rid())
        perf_telemetry.end_request(token)
    assert len(rids) == 2000


def test_entry_and_completion_records_share_one_rid(capture):
    """The marry-up this card exists for: one entry line (no ms/status — nothing has
    happened yet) and one completion line (the method-exit record) carry the SAME rid,
    so ``| logfmt | rid="..."`` returns both ends of one request."""
    t0 = perf_telemetry.now()
    token = perf_telemetry.begin_request(proto="http", surface="dashboard",
                                         op="/api/sessions/*", conn="10.0.0.9")
    try:
        perf_telemetry.finish_http(t0, surface="dashboard", path="/api/sessions/123",
                                   route="/api/sessions/{sid}", conn="10.0.0.9", status=200)
    finally:
        perf_telemetry.end_request(token)
    entry, done = capture.lines()
    rid = _rid_of(entry)
    assert rid is not None and _rid_of(done) == rid, (entry, done)
    assert "kind=enter" in entry and "ms=" not in entry and "status=" not in entry, entry
    assert "op=/api/sessions/{sid}" in done and "status=200" in done, done
    assert "kind=enter" not in done and "kind=request" in done, done


def test_rpc_entry_sugar_names_op_conn_and_session(capture):
    """The ws/stdio seam sugar derives the same fields the completion helper will: an
    entry line for a resume names the method, the socket, and the chat."""
    transport = _Transport()
    req = {"id": 1, "method": "session.resume", "params": {"session_id": _RESUME_SID}}
    token = perf_telemetry.note_request_enter(req, transport)
    try:
        perf_telemetry.finish_ws(perf_telemetry.now(), req, {"result": {}}, transport)
    finally:
        perf_telemetry.end_request(token)
    entry, done = capture.lines()
    rid = _rid_of(entry)
    assert rid is not None and _rid_of(done) == rid, (entry, done)
    assert "op=session.resume" in entry and transport._peer in entry, entry
    assert f"session_id={_RESUME_SID}" in entry, entry


def test_rid_rides_the_pool_context_copy(capture):
    """A pool-lane handler closes its record on ANOTHER thread, minutes after dispatch:
    the rid must survive ``copy_context()`` exactly like the receive stamp (t_9d1433b7),
    or every pool method's exit record is nameless."""
    seen: dict = {}
    transport = _Transport()
    token = perf_telemetry.begin_request(proto="ws", surface="tui_gateway.rpc",
                                         op="session.resume", conn="c")
    ctx = contextvars.copy_context()  # what rpc_dispatch.dispatch() does at submit

    def worker():
        seen["worker_rid"] = perf_telemetry.current_rid()
        perf_telemetry.finish_pool(perf_telemetry.now(), "session.resume", transport,
                                   {"result": {"session_id": _RESUME_SID}},
                                   {"session_id": _RESUME_SID})

    entry_rid = perf_telemetry.current_rid()
    try:
        t = threading.Thread(target=lambda: ctx.run(worker))
        t.start()
        t.join(5)
    finally:
        perf_telemetry.end_request(token)
    assert seen["worker_rid"] == entry_rid, seen
    entry, done = capture.lines()
    assert _rid_of(entry) == entry_rid and _rid_of(done) == entry_rid, (entry, done)


def test_bind_rid_rebinds_a_known_id_for_late_closers(capture):
    """bind_rid/reset_rid: the wrapper sites that close a record after their middleware
    is gone (the api_server stream aggregate) re-bind the minted id without minting a
    second one."""
    assert perf_telemetry.bind_rid(None) is None
    perf_telemetry.reset_rid(None)  # safe no-op
    token = perf_telemetry.bind_rid("deadbeef")
    try:
        assert perf_telemetry.current_rid() == "deadbeef"
        perf_telemetry.finish_http(perf_telemetry.now(), surface="api_server",
                                   path="/v1/chat/completions", route="/v1/chat/completions",
                                   conn="c", status=200)
    finally:
        perf_telemetry.reset_rid(token)
    assert perf_telemetry.current_rid() is None
    assert _rid_of(capture.lines()[0]) == "deadbeef"


def test_rid_never_reaches_the_always_on_metrics_half(capture, monkeypatch):
    """The audit's one hard rule: 2.7M rid/day as Prometheus labels is head death.
    Pin it the way err_code is pinned: emit() reads the rid from the ContextVar and
    NEVER passes it to observe(); the entry record reaches observe only as the unknown
    kind it ignores. One observe per exchange stays unchanged."""
    seen: list = []
    monkeypatch.setattr(perf_telemetry.perf_metrics, "observe",
                        lambda **kw: seen.append(kw))
    token = perf_telemetry.begin_request(proto="http", surface="dashboard",
                                         op="/api/x", conn="c")
    try:
        perf_telemetry.finish_http(perf_telemetry.now(), surface="dashboard", path="/api/x",
                                   route=None, conn="c", status=200)
    finally:
        perf_telemetry.end_request(token)
    assert [kw["kind"] for kw in seen] == ["enter", "request"], seen
    for kw in seen:
        assert "rid" not in kw and "session_id" not in kw, kw
    assert set(seen[1]) <= {"kind", "proto", "surface", "op", "ms", "status",
                            "ttfb_ms", "frames", "error_kind"}, seen


def test_enter_record_bumps_no_series(capture, metrics):
    """An entry record alone grows NOTHING in the rendered textfile: unknown kinds are
    ignored by design (never a new series); the completion alone counts one exchange."""
    token = perf_telemetry.begin_request(proto="http", surface="dashboard",
                                         op="/api/x", conn="c")
    rid = perf_telemetry.current_rid()
    try:
        entry_only = metrics.render()
        assert _count(entry_only, "hermes_perf_request_duration_seconds",
                      [("proto", "http"), ("surface", "dashboard"), ("op", "/api/x"),
                       ("status_class", "ok")]) is None
        assert rid not in entry_only, entry_only
        perf_telemetry.finish_http(perf_telemetry.now(), surface="dashboard", path="/api/x",
                                   route=None, conn="c", status=200)
    finally:
        perf_telemetry.end_request(token)
    after = metrics.render()
    assert _count(after, "hermes_perf_request_duration_seconds",
                  [("proto", "http"), ("surface", "dashboard"), ("op", "/api/x"),
                   ("status_class", "ok")]) == 1
    assert rid not in after, after


def test_knob_off_mints_no_rid_writes_no_entry(off):
    """Decision 1 stands: the knob gates the raw half. Knob-off, begin_request is a
    bool check away from nothing — no rid, no entry line, no leak."""
    token = perf_telemetry.begin_request(proto="http", surface="dashboard",
                                         op="/api/x", conn="c")
    assert token is None
    assert perf_telemetry.current_rid() is None
    assert off.lines() == []
