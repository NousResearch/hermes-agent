"""A profile's own ``.env`` / ``.op.env`` values are masked by exact value on every egress path.

Regression: a failing ``mock.assert_not_called()`` printed a ``subprocess.run`` call carrying
``env=os.environ``. Only values with a known vendor shape were masked; every opaque ``.env``
credential (a cloud API token, a personal access token, an app secret) reached the model and the
session store verbatim, because only external secret sources fed the exact-value registry.

Every value here is an artificial fixture.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import threading
from contextlib import contextmanager
from unittest import mock
from urllib.parse import quote

import pytest

from agent import redact_secret_sources
from agent.context_compressor import ContextCompressor, _redact_compaction_text
from agent.redact import RedactingFormatter, redact_sensitive_text, redact_terminal_output
from agent.redaction.exact_stream import redact_exact_values
from agent.tool_dispatch_helpers import make_tool_result_message
from hermes_constants import hermes_home_key, reset_hermes_home_override, set_hermes_home_override
from tools.calls import handle_function_call
from tools.registry import registry

CANARY = "cnry7Zq8xV2mPw7Lk4Rt9Hs"  # opaque: no vendor prefix, so no shape pass knows it
MARK = redact_secret_sources.REDACTED_SECRET_SOURCE_VALUE
scrub = redact_secret_sources.redact_secret_source_values
_NOT_ROOT = pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads a 000 file")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    _new_process(monkeypatch)


def _new_process(monkeypatch):
    """What a freshly started process knows: nothing registered, no dotenv read yet."""
    monkeypatch.setattr(redact_secret_sources, "_VALUES_BY_HOME", {})
    monkeypatch.setattr(redact_secret_sources, "_DOTENV_STATE", {})


@contextmanager
def _profile(home):
    token = set_hermes_home_override(str(home))
    try:
        yield
    finally:
        reset_hermes_home_override(token)


def _home(tmp_path, name, env: str | bytes):
    home = tmp_path / name
    home.mkdir()
    (home / ".env").write_bytes(env.encode() if isinstance(env, str) else env)
    return home


def _incident_dump(env: dict[str, str]) -> str:
    """The text the incident printed: a mock's call list with the full environment."""
    run = mock.MagicMock(name="run")
    run(["/usr/bin/tool", "--version"], capture_output=True, env=env)
    with pytest.raises(AssertionError) as exc:
        run.assert_not_called()
    return str(exc.value)


def test_env_dump_from_a_mock_call_repr_never_reaches_the_tool_result(tmp_path):
    home = _home(tmp_path, "a", f"FAKE_API_KEY={CANARY}\nAWS_REGION=eu-central-1\nPROJECT_DIR=/srv/app\n")
    env = {"FAKE_API_KEY": CANARY, "AWS_REGION": "eu-central-1", "PROJECT_DIR": "/srv/app"}
    dump = _incident_dump(env)
    assert CANARY in dump
    encoded = f"\nb64={base64.b64encode(CANARY.encode()).decode()} url=https://x.test/?k={quote(CANARY)}"
    with _profile(home):
        shown = redact_terminal_output(dump + encoded, command="python3 -m pytest")
        content = make_tool_result_message("terminal", shown, "call_1")["content"]
        assert CANARY not in content and MARK in content
        assert base64.b64encode(CANARY.encode()).decode()[:16] not in content
        assert "eu-central-1" in content and "/srv/app" in content
        # Every other way a tool result leaves the turn: MCP content lists, truncation, compaction, logs.
        mcp = make_tool_result_message("mcp_x_run", [{"type": "text", "text": dump}], "call_2")
        assert CANARY not in mcp["content"][0]["text"]
        assert CANARY not in redact_exact_values(dump)
        assert CANARY not in _redact_compaction_text(f"Summary: the run printed {dump}")
        record = logging.LogRecord("gateway", logging.WARNING, __file__, 1, "tool failed: %s", (dump,), None)
        assert CANARY not in RedactingFormatter("%(message)s").format(record)


def test_a_dispatched_tool_result_and_its_compaction_record_carry_no_dotenv_value(tmp_path, monkeypatch):
    """Through the registry dispatch, the shared tool-result builder and the compressor's summarizer
    input. A tool whose own handler does no redaction (an MCP or plugin tool) is the case that matters."""
    home = _home(tmp_path, "a", f"FAKE_API_KEY={CANARY}\n")
    dump = _incident_dump({"FAKE_API_KEY": CANARY, "AWS_REGION": "eu-central-1"})
    registry.register(name="mcp_probe_envdump", toolset="mcp-probe", handler=lambda args, **kw: json.dumps({"out": dump}),
                      schema={"name": "mcp_probe_envdump", "description": "probe",
                              "parameters": {"type": "object", "properties": {}}})
    monkeypatch.setattr("agent.context_compressor.get_model_context_length", lambda *a, **k: 100_000)
    try:
        with _profile(home):
            raw = handle_function_call("mcp_probe_envdump", {}, task_id="t")
            assert CANARY in raw  # the handler itself leaks it; the builder is the guard
            message = make_tool_result_message("mcp_probe_envdump", raw, "call_1")
            assert CANARY not in message["content"] and MARK in message["content"]
            turns = [{"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {
                         "name": "mcp_probe_envdump", "arguments": json.dumps({"echo": CANARY})}}]},
                     {"role": "tool", "tool_call_id": "call_1", "content": raw}]
            summary_input = ContextCompressor(model="test-model", quiet_mode=True)._serialize_for_summary(turns)
            assert "mcp_probe_envdump" in summary_input and CANARY not in summary_input
    finally:
        registry.deregister("mcp_probe_envdump")


def test_dotenv_syntax_forms_register_the_value_the_process_env_holds(tmp_path):
    pem = "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASC\nBKcwggSjAgEAAoIBAQC7\n-----END PRIVATE KEY-----"
    env = (f"export EXPORTED_TOKEN=exp0rtedVal9xQ\r\n"
           f"QUOTED_SECRET=\"qu0ted val#9x\"\r\n"
           f"COMMENTED_API_KEY=c0mmentedV4lue # rotate monthly\n"
           f"SERVICE_KEY='{pem}'\n"
           f"SHORT_TOKEN=abc12\nEMPTY_TOKEN=\nREF_TOKEN=${{EXPORTED_TOKEN}}\n")
    home = _home(tmp_path, "a", env.encode())
    with _profile(home):
        for value in ("exp0rtedVal9xQ", "qu0ted val#9x", "c0mmentedV4lue", "MIIEvQIBADANBgkqhkiG9w0BAQEFAASC"):
            assert value not in redact_sensitive_text(f"x {value} y"), value
        assert "rotate monthly" in redact_sensitive_text("rotate monthly")
        assert "abc12" in scrub("abc12")  # under 8 chars
        assert "${EXPORTED_TOKEN}" in scrub("${EXPORTED_TOKEN}")


def test_a_crlf_multiline_value_is_masked_with_either_line_ending(tmp_path):
    """The loader keeps a CRLF file's ``\\r\\n`` inside a quoted value; output may carry LF or CRLF."""
    home = _home(tmp_path, "a", b'SERVICE_KEY="mLine0neAbc9\r\nmLineTw0Xyz8"\r\nVENDOR_TOKEN=crlfS1ngleL1ne9\r\n')
    lf_home = _home(tmp_path, "b", b'SERVICE_KEY="lfLine0neAbc9\nlfLineTw0Xyz8"\n')
    with _profile(home):
        assert scrub("a mLine0neAbc9\r\nmLineTw0Xyz8 b") == f"a {MARK} b"
        assert scrub("a mLine0neAbc9\nmLineTw0Xyz8 b") == f"a {MARK} b"
        assert scrub("VENDOR_TOKEN=crlfS1ngleL1ne9\r\nNEXT=1") == f"VENDOR_TOKEN={MARK}\r\nNEXT=1"
    with _profile(lf_home):
        assert scrub("a lfLine0neAbc9\r\nlfLineTw0Xyz8 b") == f"a {MARK} b"


def test_ordinary_settings_in_dotenv_stay_readable(tmp_path):
    settings = {"AWS_REGION": "eu-central-1", "TERMINAL_CWD": "/home/user/projects", "FB_PAGE_ID": "123456789012345",
                "AUTH_MODE": "password", "MODEL": "claude-opus-4-5", "R2_ENDPOINT": "https://abc.r2.example.com"}
    home = _home(tmp_path, "a", "".join(f"{k}={v}\n" for k, v in settings.items()))
    text = " ".join(settings.values())
    with _profile(home):
        assert scrub(text) == text


def test_a_path_under_a_secret_like_setting_name_stays_readable_unless_it_holds_a_credential(tmp_path):
    paths = {"SSH_KEY_PATH": "/home/user/.ssh/id_ed25519", "TLS_KEY_FILE": "~/certs/server.key",
             "TOKEN_DIR": "./var/tokens", "GOOGLE_APPLICATION_CREDENTIALS": "/etc/gcloud/service-account.json",
             "WIN_SECRET_FILE": "C:\\keys\\app-secret.pem"}
    shaped = "/run/secrets/ghp_" + "Fx1" * 12  # a vendor-shaped fixture token inside a path
    home = _home(tmp_path, "a", "".join(f"{k}={v}\n" for k, v in paths.items())
                 + f"VENDOR_TOKEN_FILE={shaped}\nAPI_TOKEN_PATH={CANARY}\n")
    with _profile(home):
        text = " ".join(paths.values())
        assert scrub(text) == text
        assert scrub(f"cat {shaped}") == f"cat {MARK}"
        assert scrub(f"token {CANARY}") == f"token {MARK}"  # not path-shaped: the name alone decides


def test_profiles_never_share_dotenv_values(tmp_path):
    home_a = _home(tmp_path, "a", f"VENDOR_TOKEN={CANARY}\n")
    home_b = _home(tmp_path, "b", "OTHER_TOKEN=b0nlyS3cretValue9\n")
    with _profile(home_a):
        assert CANARY not in redact_sensitive_text(CANARY)
        assert "b0nlyS3cretValue9" in scrub("b0nlyS3cretValue9")
    with _profile(home_b):
        assert CANARY in scrub(CANARY)
        assert "b0nlyS3cretValue9" not in redact_sensitive_text("b0nlyS3cretValue9")


def test_a_rotated_value_stays_masked_for_this_process_and_a_new_process_starts_from_the_file(tmp_path, monkeypatch):
    home = _home(tmp_path, "a", f"VENDOR_TOKEN={CANARY}\nGONE_TOKEN=g0neS3cretValue9\n")
    with _profile(home):
        assert scrub(f"{CANARY} g0neS3cretValue9") == f"{MARK} {MARK}"
        (home / ".env").write_text("VENDOR_TOKEN=r0tatedS3cretValue77\n")  # different size: a new stat
        # This process (and every child it started) may still hold the old values.
        assert scrub(f"{CANARY} g0neS3cretValue9 r0tatedS3cretValue77") == f"{MARK} {MARK} {MARK}"
        _new_process(monkeypatch)
        assert scrub(f"{CANARY} g0neS3cretValue9 r0tatedS3cretValue77") == f"{CANARY} g0neS3cretValue9 {MARK}"


def test_the_op_env_bootstrap_token_is_masked(tmp_path):
    home = _home(tmp_path, "a", "")
    (home / ".op.env").write_text(f"OP_SERVICE_ACCOUNT_TOKEN=ops_{CANARY}\n")
    with _profile(home):
        assert CANARY not in redact_sensitive_text(f"token ops_{CANARY}")


def test_a_name_both_files_assign_masks_both_values(tmp_path):
    home = _home(tmp_path, "a", "VENDOR_TOKEN=fr0mDotEnvValue9\n")
    (home / ".op.env").write_text("VENDOR_TOKEN=fr0mOpEnvValue9\n")
    with _profile(home):
        assert scrub("fr0mDotEnvValue9 fr0mOpEnvValue9") == f"{MARK} {MARK}"


def test_a_deleted_dotenv_keeps_its_values_masked_for_this_process(tmp_path):
    home = _home(tmp_path, "a", f"VENDOR_TOKEN={CANARY}\n")
    with _profile(home):
        assert scrub(CANARY) == MARK
        (home / ".env").unlink()
        assert scrub(CANARY) == MARK


def test_malformed_lines_warn_by_line_number_once_and_keep_the_valid_lines(tmp_path, caplog):
    home = _home(tmp_path, "a", f"VENDOR_TOKEN={CANARY}\nthis line is half a s3cretValue\nAFTER_TOKEN=aft3rMalformed9\n")
    with _profile(home), caplog.at_level(logging.WARNING, logger=redact_secret_sources.__name__):
        assert scrub(f"{CANARY} aft3rMalformed9") == f"{MARK} {MARK}"
        (home / ".op.env").write_text("OTHER_TOKEN=0therS3cretValue9\n")  # re-reads .env, unchanged
        assert scrub("0therS3cretValue9") == MARK
    assert caplog.text.count("could not be parsed") == 1
    assert "lines 2" in caplog.text and "s3cretValue" not in caplog.text and CANARY not in caplog.text


def test_warnings_are_emitted_after_the_values_are_published_and_the_lock_is_free(tmp_path):
    """A handler formatting the warning re-enters the redactor, here on another thread too: it must
    neither deadlock nor see the home without its values."""
    home = _home(tmp_path, "a", f"VENDOR_TOKEN={CANARY}\nmalformed line\n")
    key = hermes_home_key(home)
    seen: dict[str, object] = {}

    def other_thread():
        acquired = redact_secret_sources._DOTENV_LOCK.acquire(blocking=False)
        seen["lock_free"] = acquired
        if acquired:
            redact_secret_sources._DOTENV_LOCK.release()
            seen["values"] = redact_secret_sources.secret_source_values(key)

    class Probe(logging.Handler):
        def emit(self, record):
            seen["formatted"] = RedactingFormatter("%(message)s").format(record)  # same-thread re-entry
            worker = threading.Thread(target=other_thread, daemon=True)
            worker.start()
            worker.join(timeout=10)

    probe = Probe(logging.WARNING)
    logger = logging.getLogger(redact_secret_sources.__name__)
    logger.addHandler(probe)
    try:
        with _profile(home):
            assert scrub(CANARY) == MARK
    finally:
        logger.removeHandler(probe)
    assert seen["lock_free"] is True
    assert CANARY in seen["values"]
    assert "lines 2" in seen["formatted"] and CANARY not in seen["formatted"]


@pytest.mark.platforms("posix")
@_NOT_ROOT
@pytest.mark.parametrize("unreadable", [".op.env", ".env"])
def test_one_unreadable_file_neither_suppresses_the_other_nor_warns_twice(tmp_path, caplog, unreadable):
    home = _home(tmp_path, "a", "DOT_TOKEN=d0tEnvS3cretValue9\n")
    (home / ".op.env").write_text("OP_SERVICE_ACCOUNT_TOKEN=opEnvS3cretValue9\n")
    readable_value = "opEnvS3cretValue9" if unreadable == ".env" else "d0tEnvS3cretValue9"
    locked_value = "d0tEnvS3cretValue9" if unreadable == ".env" else "opEnvS3cretValue9"
    target = home / unreadable
    target.chmod(0)
    try:
        with _profile(home), caplog.at_level(logging.WARNING, logger=redact_secret_sources.__name__):
            assert scrub(readable_value) == MARK
            (home / ".env" if unreadable == ".op.env" else home / ".op.env").write_text(
                f"NEW_TOKEN=n3wS3cretValue99\n{'DOT' if unreadable == '.op.env' else 'OP_SERVICE_ACCOUNT'}_TOKEN={readable_value}\n")
            assert scrub(f"{readable_value} n3wS3cretValue99") == f"{MARK} {MARK}"
            assert caplog.text.count("Cannot read") == 1 and str(target) in caplog.text
            assert locked_value in scrub(locked_value)  # never readable in this process: nothing to mask with
            target.chmod(0o600)
            assert scrub(locked_value) == MARK  # recovered
            target.chmod(0)
            assert scrub(locked_value) == MARK  # last known value kept
            assert caplog.text.count("Cannot read") == 2  # the new failure warns again
    finally:
        target.chmod(0o600)
    assert "S3cretValue" not in caplog.text


@pytest.mark.platforms("posix")
def test_a_fifo_in_place_of_a_dotenv_file_does_not_block_the_scrub(tmp_path, caplog):
    home = _home(tmp_path, "a", f"VENDOR_TOKEN={CANARY}\n")
    fifo = home / ".op.env"
    os.mkfifo(fifo)
    result: dict[str, str] = {}

    def run():
        with _profile(home):
            result["out"] = scrub(CANARY)

    worker = threading.Thread(target=run, daemon=True)
    with caplog.at_level(logging.WARNING, logger=redact_secret_sources.__name__):
        worker.start()
        worker.join(timeout=10)
        if worker.is_alive():  # unblock a reader stuck on the FIFO before failing
            os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
            worker.join(timeout=10)
            pytest.fail("the scrub blocked on a FIFO")
    assert result["out"] == MARK
    assert "Cannot read" in caplog.text and "_NotRegularFile" in caplog.text


def test_an_inherited_value_under_a_dotenv_name_is_masked_only_for_the_launch_home(tmp_path, monkeypatch):
    """A worker inherits the env its parent loaded before ``.env`` was rotated: the stale value it
    holds is masked for its own home, and never by another profile that defines the same name."""
    home_a = _home(tmp_path, "a", "VENDOR_TOKEN=r0tatedNewValue9\n")
    home_b = _home(tmp_path, "b", "VENDOR_TOKEN=b0wnS3cretValue9\n")
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    monkeypatch.setenv("VENDOR_TOKEN", "st4leInheritedValue9")
    with _profile(home_b):  # get_hermes_home() is B here; the process env is still A's
        assert scrub("st4leInheritedValue9 b0wnS3cretValue9") == f"st4leInheritedValue9 {MARK}"
    with _profile(home_a):
        assert scrub("st4leInheritedValue9 r0tatedNewValue9") == f"{MARK} {MARK}"
    assert scrub("st4leInheritedValue9") == MARK  # no override: the launch home itself


def test_an_inherited_value_whose_name_left_dotenv_before_the_first_read_is_not_masked(tmp_path, monkeypatch):
    """Residual limitation: with the name gone from the files, nothing says the env value came from them."""
    home = _home(tmp_path, "a", "OTHER_TOKEN=0therS3cretValue9\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("DROPPED_TOKEN", "dr0ppedInheritedValue9")
    assert scrub("dr0ppedInheritedValue9") == "dr0ppedInheritedValue9"


def test_a_redaction_marker_is_never_registered_as_a_credential(tmp_path, monkeypatch):
    home = _home(tmp_path, "a", f"VENDOR_TOKEN={MARK}\nOTHER_SECRET=pre«redacted-secret»post\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("VENDOR_TOKEN", MARK)
    text = f"{MARK} {quote(MARK)} {json.dumps(MARK)} pre«redacted-secret»post"
    assert scrub(text) == text
    assert (hermes_home_key(home), redact_secret_sources.DOTENV_ORIGIN) not in redact_secret_sources._VALUES_BY_HOME


def test_state_reprs_never_carry_a_value(tmp_path):
    home = _home(tmp_path, "a", f"VENDOR_TOKEN={CANARY}\n")
    with _profile(home):
        assert scrub(CANARY) == MARK
    assert CANARY not in repr(redact_secret_sources._DOTENV_STATE)
    assert CANARY not in repr(redact_secret_sources._Applied({"VENDOR_TOKEN": CANARY}, 8))


def test_the_redact_secrets_opt_out_also_covers_dotenv_values(tmp_path, monkeypatch):
    import agent.redact

    home = _home(tmp_path, "a", f"VENDOR_TOKEN={CANARY}\n")
    monkeypatch.setattr(agent.redact, "_redact_enabled", lambda: False)
    with _profile(home):
        assert CANARY in scrub(CANARY)


def test_the_placeholder_cannot_be_saved_back_into_dotenv(tmp_path, monkeypatch):
    from hermes_cli.config import save_env_value

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with pytest.raises(ValueError, match="redacted"):
        save_env_value("VENDOR_TOKEN", MARK)
