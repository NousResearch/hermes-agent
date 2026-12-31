"""Declarations and offline fakes for the core parity additions, without loading a plugin."""

import subprocess
import sys
from pathlib import Path

import pytest

from hermes_sdk import CliArgument, CliUI, Plugin, ToolCall, hooks
from hermes_sdk.services import Choice, is_default_soul
from hermes_sdk.testing import FakePolicy, FakeRedaction, FakeServices, TestHost


def test_short_options_reach_the_handler_by_letter():
    plugin = Plugin()

    @plugin.cli_command("tidy", arguments=(
        CliArgument("-y", flag=True), CliArgument("-n", kind=int, default=2), CliArgument("-t", repeat=True),
        CliArgument("--dry-run", flag=True), CliArgument("target"),
    ))
    def tidy(ctx, args):
        return repr(dict(args))

    with TestHost(plugin) as host:
        assert host.run_command("tidy", ["-y", "-n5", "-t", "a", "-t", "b", "home"]) == repr(
            {"y": True, "n": 5, "t": ("a", "b"), "dry_run": False, "target": "home"})


@pytest.mark.parametrize("name", ["-h", "-p", "-c", "-r", "-yes", "-1", "-_", "-", "---y"])
def test_short_option_names_hermes_cannot_deliver_are_refused(name):
    with pytest.raises(ValueError):
        CliArgument(name)


def test_short_options_keep_the_option_and_collision_rules():
    with pytest.raises(ValueError, match="positional"):
        CliArgument("-n", optional=True)
    with pytest.raises(ValueError, match="long name"):
        CliArgument("-y", flag=True, negatable=True)
    plugin = Plugin()
    with pytest.raises(ValueError, match="Duplicate"):
        plugin.cli_command("one", arguments=(CliArgument("-y", flag=True), CliArgument("--y")))(lambda ctx, args: None)
    plugin.cli_command("two", "Parent", arguments=(CliArgument("-v", flag=True),))(lambda ctx, args: None)
    with pytest.raises(ValueError, match="parent command"):
        plugin.cli_command("two sub", arguments=(CliArgument("-v", flag=True),))(lambda ctx, args: None)


def test_pickers_built_with_the_earlier_callables_still_work():
    ui = CliUI(lambda title, items, index: 0, lambda *a: None, lambda *a: None, lambda *a: False,
               lambda models, current, title: models[0])
    assert ui.choose("Pick", [Choice("a", "A")]) == "a"
    assert ui.prompt_model(["m1", "m2"]) == "m1"


def test_tool_metadata_defaults_to_none_and_carries_the_callers_values():
    plugin = Plugin()

    @plugin.tool(default_platforms=[" Telegram ", "feishu"])
    def whoami(ctx: ToolCall) -> list:
        """Report the call."""
        return [ctx.conversation_id, ctx.user_task]

    @plugin.tool
    def anywhere() -> str:
        """Run anywhere."""
        return ""

    assert [t.default_platforms for t in plugin.tools] == [("telegram", "feishu"), ()]
    with TestHost(plugin) as host:
        assert host.call_tool("whoami") == [None, None]
        assert host.call_tool("whoami", conversation_id="root", user_task="ship it") == ["root", "ship it"]
    for names in ("telegram", b"", iter(["telegram"]), (name for name in ["telegram"]), {"telegram"}, [""], [1]):
        with pytest.raises(TypeError, match="default_platforms"):
            plugin.tool(default_platforms=names)  # type: ignore[arg-type]


def test_turn_end_carries_the_conversation():
    end = hooks.turn.end
    assert end.snapshot({"session_id": "s2", "completed": True, "conversation_id": "s1"}).conversation_id == "s1"
    assert end.snapshot({"session_id": "s2", "completed": True}).conversation_id is None


def test_fake_services_cover_the_new_members():
    services = FakeServices(
        curated_memory={"user": "Likes tea"}, redaction=FakeRedaction(secrets=["hunter2"]),
        policy=FakePolicy(denied_writes={"/b", "/a"}, connected_platforms=["telegram", "discord"]),
    )
    bound = services.to_services()
    assert bound.curated_memory("user") == "Likes tea" and bound.curated_memory("memory") == ""
    with pytest.raises(ValueError):
        bound.curated_memory("soul")  # type: ignore[arg-type]
    assert bound.legacy_data_dir != bound.data_dir and not bound.legacy_data_dir.exists()
    assert bound.policy.protected_paths() == ("/a", "/b")
    assert bound.policy.connected_platforms() == ("discord", "telegram")
    assert bound.policy.check_runs_here() is None
    assert FakeServices(policy=FakePolicy(runs_elsewhere="In a sandbox")).to_services().policy.check_runs_here() == "In a sandbox"
    assert bound.redaction.redact_value({"k": ("hunter2", 1)}) == {"k": ["[REDACTED]", 1]}
    assert bound.redaction.redact_value({"a hunter2": 1, "a [REDACTED]": 2}) == {"a [REDACTED] (2)": 1, "a [REDACTED]": 2}
    assert bound.redaction.proxy_error(OSError("no hunter2")) == "no [REDACTED]"
    assert bound.redaction.proxy_error(OSError("no hunter2"), proxy="http://proxy:8080") == "no [REDACTED]"
    assert bound.redaction.proxy_error(OSError("bad pw"), proxy="http://bob:pw@proxy:8080") == "OSError via http://proxy:8080"
    assert bound.redaction.proxy_error("bad pw", proxy="http://proxy:8080/pw") == "ProxyError via http://proxy:8080"
    assert bound.events.emit("sound.done", {"n": 1}) is True
    assert services.events.emitted == [("sound.done", {"n": 1})]
    with pytest.raises(ValueError):
        bound.events.emit("other:event")
    assert bound.oauth.sign_in("tunes", scopes=["play"]).scopes == ("play",)
    services.dispose()
    for call in (lambda: bound.curated_memory("user"), lambda: bound.legacy_data_dir, lambda: bound.events.emit("x")):
        with pytest.raises(RuntimeError, match="disposed"):
            call()


@pytest.mark.parametrize("reverse", [False, True])
def test_fake_redaction_numbers_masked_keys_around_unchanged_ones(reverse):
    items = [("pw-a", 1), ("pw-b", 2), ("[REDACTED]", 3), ("[REDACTED] (2)", 4)]
    masked = FakeRedaction(secrets=["pw-a", "pw-b"]).redact_value(dict(items[::-1] if reverse else items))
    first, second = (2, 1) if reverse else (1, 2)
    assert masked == {"[REDACTED] (3)": first, "[REDACTED] (4)": second, "[REDACTED]": 3, "[REDACTED] (2)": 4}


@pytest.mark.parametrize("proxy", [
    "", "http://proxy:8080", "HTTP://Proxy:03128/", "proxy:8080", "proxy", "http://[::1]:8080", "socks5://proxy",
    "http://bob:pw@proxy:8080", "http://bob:pw@[::1]:80", "http://proxy:8080/pw", "http://proxy/pw.json", "http://proxy?pw",
    "http://proxy#pw", "http://user:pw", "http://bob:p/w@proxy:80", "http://bob:12/pw@proxy", "http://bob:#pw@proxy",
    "bob:pw@proxy:80", "proxy:8080/pw", "//bob:pw", "http:bob:pw", "http://[bob:pw", "http://proxy:99999", "http://",
    "http://pw!x", "file:///pw", "file://proxy/pw", "file://proxy", "http://proxy:8080\n", " http://proxy:8080"])
def test_fake_proxy_error_answers_like_the_host(proxy):
    from gateway.platforms.base_log_safety import describe_proxy_error

    error = OSError("refused")
    assert FakeRedaction().proxy_error(error, proxy=proxy) == (describe_proxy_error(error, proxy) or "refused")


def test_fake_proxy_error_needs_no_hermes_install():
    code = ("import sys; sys.modules.update(dict.fromkeys(['gateway', 'hermes_cli', 'agent', 'tools']))\n"
            "from hermes_sdk.testing import FakeRedaction\n"
            "print(FakeRedaction().proxy_error('bad pw', proxy='http://proxy:8080/pw'))")
    done = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parents[2], capture_output=True, text=True,
                          timeout=60, check=False)
    assert (done.returncode, done.stdout.strip()) == (0, "ProxyError via http://proxy:8080"), done.stderr


def test_default_soul_is_only_text_hermes_wrote():
    from hermes_cli.default_soul import _LEGACY_TEMPLATE_SOULS, DEFAULT_SOUL_MD

    assert is_default_soul(DEFAULT_SOUL_MD) and is_default_soul("\ufeff" + DEFAULT_SOUL_MD.replace("\n", "\r\n") + "\n")
    assert all(is_default_soul(text) for text in _LEGACY_TEMPLATE_SOULS)
    assert not is_default_soul("") and not is_default_soul(DEFAULT_SOUL_MD + "\nCall me Sam.")


def test_interrupt_check_and_soul_helper_import_no_core():
    code = (
        "import sys\nfrom hermes_sdk.providers import interrupted\nimport hermes_sdk.services\n"
        "assert interrupted() is False\n"
        "core = {'hermes_cli', 'agent', 'gateway', 'providers', 'tools', 'persistence'}\n"
        "assert not core & set(sys.modules), core & set(sys.modules)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).parents[2], timeout=60)


def test_interrupt_check_reads_the_running_threads_signal():
    from hermes_sdk.providers import interrupted
    from tools.context import set_interrupt

    assert interrupted() is False
    set_interrupt(True)
    try:
        assert interrupted() is True
    finally:
        set_interrupt(False)
