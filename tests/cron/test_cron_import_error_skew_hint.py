"""Import/attribute-class cron failures name gateway code skew when it exists (#95294 + sibling).

Field incident: an interrupted `hermes update` (pull done, restart never ran)
left the gateway on stale code for two days; every agent cron job failed with
`ImportError: cannot import name 'user_originated_turn_view'` and the operator
had no way to know the fix was one `hermes gateway restart`. The failure
summarizer runs inside the gateway process, which knows its own boot
fingerprint — when boot SHA != disk HEAD, the delivered error must say so and
name the command.

Two sibling shapes carry the same mixed-``sys.modules`` failure:
- an ``AttributeError`` when the fresh caller wants an attribute the stale cached class never had
  (``'AIAgent' object has no attribute '_adopted_turn'`` after an update whose restart stayed
  pending behind live work);
- the crash path, where the exception escapes ``run_job`` (its lazy imports and the gateway
  handoff sit before its ``try``, and ``run_job_unless_cancelled`` re-raises what does escape).
  That notice is built from ``str(e)``, which carries no class name, so the shape gate needs the
  exception class as well as the text.
"""

import pytest

from cron import scheduler
from cron.scheduler import _deliver_crash_failure, _summarize_cron_failure_for_delivery

IMPORT_ERROR = (
    "ImportError: cannot import name 'user_originated_turn_view' "
    "from 'agent.context_compressor'"
)
IMPORT_SYMBOL = "cannot import name 'user_originated_turn_view'"
ATTRIBUTE_ERROR = "AttributeError: 'AIAgent' object has no attribute '_adopted_turn'"
ATTRIBUTE_SYMBOL = "'AIAgent' object has no attribute '_adopted_turn'"

# The same stale-gateway failure in the two shapes the field has produced.
SKEW_SHAPES = [
    pytest.param(IMPORT_ERROR, IMPORT_SYMBOL, id="import-error"),
    pytest.param(ATTRIBUTE_ERROR, ATTRIBUTE_SYMBOL, id="attribute-error"),
]


@pytest.mark.parametrize("error,symbol", SKEW_SHAPES)
def test_skew_shape_names_shas_and_the_restart_command(monkeypatch, error, symbol):
    monkeypatch.setattr(
        scheduler,
        "_detect_gateway_code_skew",
        lambda: ("7e67f64fce", "ec5e369fe6"),
    )
    job = {"name": "morning-brief", "id": "aaa111"}
    msg = _summarize_cron_failure_for_delivery(job, error)
    # The raw error text (with the failing symbol) must survive — the hint
    # is APPENDED, never a replacement.
    assert symbol in msg
    assert "stale code" in msg
    assert "booted on 7e67f64fce" in msg
    assert "disk is at ec5e369fe6" in msg
    assert "hermes gateway restart" in msg


@pytest.mark.parametrize("error,symbol", SKEW_SHAPES)
def test_without_skew_the_shape_stays_a_plain_message(monkeypatch, error, symbol):
    """No skew (or non-git install): message is byte-identical to today's."""
    monkeypatch.setattr(scheduler, "_detect_gateway_code_skew", lambda: None)
    job = {"name": "morning-brief", "id": "aaa111"}
    msg = _summarize_cron_failure_for_delivery(job, error)
    assert symbol in msg
    assert "stale code" not in msg
    assert "hermes gateway restart" not in msg


@pytest.mark.parametrize(
    "error",
    ["ImportError: cannot import name 'requests'",
     "AttributeError: 'ScriptOutput' object has no attribute 'exit_code'"],
)
def test_no_agent_script_failure_never_blames_gateway_skew(monkeypatch, error):
    """A no_agent script runs in a fresh subprocess — its failure is the script's own
    problem and must reach the generic cleaner untouched."""
    monkeypatch.setattr(
        scheduler,
        "_detect_gateway_code_skew",
        lambda: ("aaaa111111", "bbbb222222"),
    )
    job = {"name": "disk-watchdog", "id": "ddd444", "no_agent": True}
    msg = _summarize_cron_failure_for_delivery(job, error)
    assert "stale code" not in msg
    assert "hermes gateway restart" not in msg


def test_skew_probe_failure_degrades_to_the_plain_message(monkeypatch):
    """The seam swallowing an exception must behave exactly like no-skew."""

    def boom():
        raise RuntimeError("git exploded")

    monkeypatch.setattr(scheduler, "_detect_gateway_code_skew", boom)
    job = {"name": "morning-brief", "id": "aaa111"}
    try:
        msg = _summarize_cron_failure_for_delivery(job, IMPORT_ERROR)
    except RuntimeError:
        raise AssertionError(
            "summarizer must not propagate a skew-probe failure"
        ) from None
    assert "cannot import name" in msg


# --- the crash-delivery path: str(e) carries no class name, only the exception does ---


def _crash_notice(job, exc, monkeypatch):
    """Run the real crash-delivery seam with ledger + egress stubbed; return the sent notice."""
    sent = []
    monkeypatch.setattr(
        scheduler, "_detect_gateway_code_skew", lambda: ("7e67f64fce", "ec5e369fe6")
    )
    monkeypatch.setattr(
        scheduler, "_upsert_incident_for_failure", lambda job, err_text: (False, None)
    )
    monkeypatch.setattr(scheduler, "_mark_incident_alerted", lambda incident_id: None)

    def capture(job, content, **kwargs):
        sent.append(content)

    monkeypatch.setattr(scheduler, "_deliver_result", capture)
    _deliver_crash_failure(job, str(exc), adapters=None, loop=None, exc=exc)
    assert len(sent) == 1, "crash delivery must produce exactly one notice"
    return sent[0]


def test_crash_delivery_names_skew_for_a_class_nameless_attribute_error(monkeypatch):
    """``str(e)`` of a bare AttributeError is only the message, so the text gate alone misses the
    skew this gateway really has; the notice the operator reads must still name the restart."""
    exc = AttributeError("'AIAgent' object has no attribute '_adopted_turn'")
    assert "AttributeError" not in str(exc)  # the crash-path gap, stated
    msg = _crash_notice({"name": "morning-brief", "id": "aaa111"}, exc, monkeypatch)
    assert ATTRIBUTE_SYMBOL in msg
    assert "stale code" in msg
    assert "hermes gateway restart" in msg


def test_crash_delivery_names_skew_for_a_custom_importerror_subclass(monkeypatch):
    """An ImportError subclass named nothing like the text markers is still import skew."""

    class _LockedCheckoutImportError(ImportError):
        pass

    exc = _LockedCheckoutImportError("module 'agent.turn' is half-updated")
    msg = _crash_notice({"name": "morning-brief", "id": "aaa111"}, exc, monkeypatch)
    assert "half-updated" in msg
    assert "stale code" in msg
    assert "hermes gateway restart" in msg


@pytest.mark.parametrize(
    "exc",
    [RuntimeError("database is locked"), ValueError("'AIAgent' object is not iterable")],
)
def test_crash_delivery_of_an_unrelated_crash_stays_a_plain_notice(monkeypatch, exc):
    """The class gate must not turn every crash into a stale-code accusation."""
    msg = _crash_notice({"name": "morning-brief", "id": "aaa111"}, exc, monkeypatch)
    assert str(exc) in msg
    assert "stale code" not in msg
    assert "hermes gateway restart" not in msg


def test_crash_delivery_bookkeeping_text_is_unchanged_by_the_classification(monkeypatch):
    """The exception is forwarded for the COPY only: what is matched and persisted stays
    ``str(e)``, so incident dedupe and execution rows are unaffected."""
    exc = AttributeError("'AIAgent' object has no attribute '_adopted_turn'")
    booked = []
    monkeypatch.setattr(scheduler, "_detect_gateway_code_skew", lambda: ("a1", "b2"))
    monkeypatch.setattr(
        scheduler,
        "_upsert_incident_for_failure",
        lambda job, err_text: booked.append(err_text) or (False, None),
    )
    monkeypatch.setattr(scheduler, "_mark_incident_alerted", lambda incident_id: None)
    monkeypatch.setattr(scheduler, "_deliver_result", lambda job, content, **kw: None)
    _deliver_crash_failure(
        {"name": "morning-brief", "id": "aaa111"}, str(exc), adapters=None, loop=None, exc=exc
    )
    assert booked == ["'AIAgent' object has no attribute '_adopted_turn'"]
