"""F01: env views and their generation are captured together, as private immutable copies.

The spike kept a caller-owned dict inside its env inputs: mutating it changed the effective
document while the snapshot token stayed the same. Here a capture copies both views at once and
assigns one new generation; nothing the caller keeps can reach the snapshot afterwards.
"""
from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType

import pytest

from hermes_cli.config_observer.file import acquire_file
from hermes_cli.config_observer.inputs import EnvInputs, capture_env
from hermes_cli.config_observer.model import Ready
from tests.hermes_cli.config_observer.support import context


def test_capture_copies_the_callers_mapping(tmp_path):
    (tmp_path / "config.yaml").write_text("display:\n  name: ${env:OBS_NAME}\n  managed: ${env:OBS_NAME}\n", encoding="utf-8")
    caller_env = {"OBS_NAME": "first"}
    # The caller's own dict goes straight into capture_env (no builder copy in between).
    ctx = replace(context(tmp_path), env=capture_env(caller_env, caller_env))
    first = acquire_file(ctx)
    caller_env["OBS_NAME"] = "second"  # the caller mutates its dict after capture
    again = acquire_file(ctx)

    assert ctx.env.user["OBS_NAME"] == ctx.env.managed["OBS_NAME"] == "first"
    assert isinstance(first, Ready) and isinstance(again, Ready)
    assert first.snapshot.document["display"]["name"] == "first"
    assert again.snapshot.document["display"]["name"] == "first"
    assert first.snapshot.env_generation == again.snapshot.env_generation == ctx.env.generation


def test_a_mutated_caller_mapping_never_pairs_a_new_document_with_an_old_generation(tmp_path):
    (tmp_path / "config.yaml").write_text("display:\n  name: ${env:OBS_NAME}\n", encoding="utf-8")
    caller_env = {"OBS_NAME": "first"}
    ctx = replace(context(tmp_path), env=capture_env(caller_env, {}))
    before = acquire_file(ctx).snapshot
    caller_env["OBS_NAME"] = "second"
    after = acquire_file(ctx).snapshot
    # Same env generation must mean the same expanded document (the spike's defect broke this).
    assert after.env_generation == before.env_generation
    assert after.document == before.document


def test_views_are_immutable():
    inputs = capture_env({"A": "1"}, {"B": "2"})
    with pytest.raises(TypeError):
        inputs.user["A"] = "x"  # type: ignore[index]
    with pytest.raises(TypeError):
        inputs.managed["C"] = "y"  # type: ignore[index]


def test_each_capture_is_a_new_generation_even_with_equal_contents():
    one, two = capture_env({"A": "1"}, {}), capture_env({"A": "1"}, {})
    assert one.generation != two.generation


def test_a_new_value_needs_a_new_capture_and_changes_the_token(tmp_path):
    (tmp_path / "config.yaml").write_text("display:\n  name: ${env:OBS_NAME}\n", encoding="utf-8")
    old = acquire_file(context(tmp_path, user_env={"OBS_NAME": "first"}))
    new = acquire_file(context(tmp_path, user_env={"OBS_NAME": "second"}))
    assert new.snapshot.document["display"]["name"] == "second"
    assert old.snapshot.token != new.snapshot.token
    assert old.snapshot.token.env_generation != new.snapshot.token.env_generation


@pytest.mark.parametrize("bad", [{"A": 1}, {1: "a"}, {"A": None}])
def test_views_hold_strings_only(bad):
    with pytest.raises(TypeError):
        capture_env(bad, {})


def test_direct_construction_copies_the_callers_mappings(tmp_path):
    (tmp_path / "config.yaml").write_text("display:\n  name: ${env:OBS_NAME}\n", encoding="utf-8")
    caller = {"OBS_NAME": "one"}
    env = EnvInputs(user=caller, managed=caller)  # no capture_env in between
    ctx = replace(context(tmp_path), env=env)
    before = acquire_file(ctx).snapshot
    caller["OBS_NAME"] = "two"
    after = acquire_file(ctx).snapshot
    assert isinstance(env.user, MappingProxyType) and isinstance(env.managed, MappingProxyType)
    assert env.user["OBS_NAME"] == env.managed["OBS_NAME"] == "one"
    assert before.document == after.document and before.env_generation == after.env_generation


def test_a_generation_cannot_be_chosen_by_the_caller():
    with pytest.raises(TypeError):
        EnvInputs(user={}, managed={}, generation=1)  # type: ignore[call-arg]
    one, two = EnvInputs(user={"A": "1"}, managed={}), EnvInputs(user={"A": "1"}, managed={})
    assert one.generation != two.generation
    changed = replace(one, user={"A": "2"})  # new contents always come with a new generation
    assert changed.generation not in (one.generation, two.generation)
    with pytest.raises((TypeError, ValueError)):  # dataclasses refuses an init=False field in replace()
        replace(one, generation=one.generation)  # type: ignore[call-arg]


@pytest.mark.parametrize("bad", [{"A": 1}, {1: "a"}, {"A": None}])
def test_direct_construction_holds_strings_only(bad):
    with pytest.raises(TypeError):
        EnvInputs(user={}, managed=bad)


def test_equal_tokens_imply_the_same_document(tmp_path):
    (tmp_path / "config.yaml").write_text("a: 1\n", encoding="utf-8")
    ctx = context(tmp_path)
    first = acquire_file(ctx)
    (tmp_path / "config.yaml").write_text("a: 2\n", encoding="utf-8")
    second = acquire_file(ctx)
    assert first.snapshot.token != second.snapshot.token
    assert (first.snapshot.document["a"], second.snapshot.document["a"]) == (1, 2)
