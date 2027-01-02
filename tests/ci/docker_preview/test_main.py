"""The CLI: one subcommand per workflow step; the admission and comment steps delegate.

``admission`` and ``comments`` are stood in for by stub modules: the subcommands import them
when they run, pass the process environment and a GitHub transport bound to the API host and
``GH_TOKEN``, and exit with exactly the int they return; any other answer exits 1.
"""
from __future__ import annotations

import os
import sys
import time
import types

import pytest

from scripts.ci.docker_preview import __main__ as cli
from scripts.ci.docker_preview import github

PACKAGE = "scripts.ci.docker_preview"
DELEGATES = {"admit": ("admission", "main"), "ack": ("comments", "main_ack"),
             "notify": ("comments", "main_notify"), "finish": ("comments", "main_finish")}


@pytest.fixture
def stubs(monkeypatch, tmp_path):
    """Stub ``admission``/``comments`` modules whose functions record their arguments and return
    ``state["result"]`` (or raise it); ``http_fetch`` records ``(base, token)``."""
    state = {"result": 0, "calls": [], "built": []}

    def http_fetch(base, token=None, **kwargs):
        fetch = object()
        state["built"].append((base, token, fetch))
        return fetch

    def function(name):
        def call(*args):
            state["calls"].append((name, args))
            if isinstance(state["result"], BaseException):
                raise state["result"]
            return state["result"]
        return call

    package = sys.modules[PACKAGE]
    for module_name in ("admission", "comments"):
        module = types.ModuleType(f"{PACKAGE}.{module_name}")
        for _, (owner, attr) in DELEGATES.items():
            if owner == module_name:
                setattr(module, attr, function(f"{module_name}.{attr}"))
        monkeypatch.setitem(sys.modules, f"{PACKAGE}.{module_name}", module)
        monkeypatch.setattr(package, module_name, module, raising=False)
    monkeypatch.setattr(github, "http_fetch", http_fetch)
    monkeypatch.setenv("GH_TOKEN", "gh-token")
    output = tmp_path / "out"
    output.write_text("earlier=1\n", encoding="utf-8")
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    state["output"] = output
    return state


@pytest.mark.parametrize("command", sorted(DELEGATES))
@pytest.mark.parametrize("result", [0, 1])
def test_each_step_exits_with_exactly_what_its_delegate_returns(stubs, command, result):
    stubs["result"] = result

    assert cli.main([command]) == result
    owner, attr = DELEGATES[command]
    assert [name for name, _ in stubs["calls"]] == [f"{owner}.{attr}"]


@pytest.mark.parametrize("command", sorted(DELEGATES))
@pytest.mark.parametrize("result", [None, False, "0", 0.0], ids=["none", "false", "string", "float"])
def test_a_delegate_answer_that_is_not_an_int_exits_1(stubs, command, result):
    stubs["result"] = result

    code = cli.main([command])

    assert (type(code), code) == (int, 1)
    assert len(stubs["calls"]) == 1


@pytest.mark.parametrize("command", sorted(DELEGATES))
def test_each_step_passes_the_process_environment_and_an_api_transport(stubs, command):
    cli.main([command])

    assert (len(stubs["calls"]), len(stubs["built"])) == (1, 1)
    [(_, args)] = stubs["calls"]
    [(base, token, fetch)] = stubs["built"]
    assert (base, token) == ("https://api.github.com", "gh-token")
    assert args[0] is os.environ
    assert args[1] is fetch


def test_admit_gets_the_monotonic_clock(stubs):
    cli.main(["admit"])

    assert len(stubs["calls"]) == 1
    [(_, args)] = stubs["calls"]
    assert len(args) == 3
    assert args[2] is time.monotonic


@pytest.mark.parametrize("command", ["ack", "notify", "finish"])
def test_comment_steps_get_no_clock(stubs, command):
    cli.main([command])

    assert len(stubs["calls"]) == 1
    [(_, args)] = stubs["calls"]
    assert len(args) == 2


@pytest.mark.parametrize("command", sorted(DELEGATES))
def test_a_delegate_exception_is_never_turned_into_success(stubs, command):
    stubs["result"] = RuntimeError("broken")

    with pytest.raises(RuntimeError):
        cli.main([command])
    assert stubs["output"].read_text(encoding="utf-8") == "earlier=1\n"


def test_without_gh_token_the_transport_has_no_token(stubs, monkeypatch):
    monkeypatch.delenv("GH_TOKEN")

    cli.main(["ack"])

    assert [(base, token) for base, token, _ in stubs["built"]] == [("https://api.github.com", None)]


@pytest.mark.parametrize("argv", [[], ["unknown"], ["gate", "extra"]])
def test_an_unknown_subcommand_is_a_usage_error(argv, capsys):
    assert cli.main(argv) == 2
    assert "usage:" in capsys.readouterr().err
