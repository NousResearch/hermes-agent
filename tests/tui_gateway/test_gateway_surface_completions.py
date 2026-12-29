"""Gateway-surface scoping of ``complete.slash`` arg completions.

The gateway ``/skills`` handler answers only the write-approval review slice (the hub stays
CLI-only), but the completion payload carried the registry's full subcommand tuple, so
gateway-only clients (the mobile app) advertised ``browse``/``install`` the handler then
refused. A ``surface="gateway"`` request must narrow arg completions to the command's
``gateway_subcommands`` slice; the plain (unscoped) TUI behavior stays byte-identical.
"""

import tui_gateway.command_discovery as cd

REVIEW = {"pending", "approve", "reject", "diff", "approval"}
HUB = {"search", "browse", "inspect", "install", "audit"}


def _subtexts(result) -> set[str]:
    return {item["text"].strip().lstrip("/").lower() for item in result["items"]}


def test_unscoped_completions_keep_the_full_registry_tuple():
    texts = _subtexts(cd.slash_completions("/skills "))
    assert HUB | REVIEW <= texts


def test_gateway_surface_offers_only_the_review_slice():
    texts = _subtexts(cd.slash_completions("/skills ", surface="gateway"))
    assert REVIEW <= texts
    assert not (texts & HUB)


def test_gateway_surface_keeps_prefix_filtering():
    texts = _subtexts(cd.slash_completions("/skills p", surface="gateway"))
    assert "pending" in texts
    assert not (texts & HUB)


def test_gateway_surface_leaves_unscoped_commands_alone():
    assert cd.slash_completions("/worktree ", surface="gateway") == cd.slash_completions("/worktree ")


def test_unknown_surface_keeps_the_unscoped_behavior():
    assert cd.slash_completions("/skills ", surface="tui") == cd.slash_completions("/skills ")


def test_catalog_meta_advertises_the_gateway_slice():
    from hermes_cli.commands import command_desktop_meta, resolve_command
    cmd = resolve_command("skills")
    assert cmd is not None
    subs = command_desktop_meta(cmd)["gateway_subcommands"]
    assert isinstance(subs, list)
    assert {s.lower() for s in subs} == REVIEW


def test_catalog_meta_omits_unset_gateway_scope():
    from hermes_cli.commands import command_desktop_meta, resolve_command
    cmd = resolve_command("worktree")
    assert cmd is not None
    assert "gateway_subcommands" not in command_desktop_meta(cmd)
