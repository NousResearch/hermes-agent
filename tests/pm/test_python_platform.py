"""uv gets an explicit ``--python-platform`` where the interpreter's tag names no arch.

A kernel can report a machine the userland does not share — Android's Samsung
3.18 reports ``armv8l`` for a 64-bit aarch64 Ubuntu chroot — so
``sysconfig.get_platform()`` is not always the architecture of the wheels this
host runs. uv trusts that tag, which made ``uv sync`` resolve a source-only
platform (``pillow-heif``) and ``uv pip check`` call 22 installed wheels "built
for a different platform".
"""

from __future__ import annotations

import pytest

from pm.environment import _python_platform_args, python_platform


@pytest.mark.parametrize(
    ("target", "tag", "expected"),
    [
        # The bug: a 32-bit name on a 64-bit aarch64 userland.
        ("linux-arm64", "linux-armv8l", "aarch64-unknown-linux-gnu"),
        ("linux-arm64", "linux-arm64", "aarch64-unknown-linux-gnu"),
        # Hosts whose tag already names the architecture keep uv's own answer.
        ("linux-arm64", "linux-aarch64", ""),
        ("linux-x64", "linux-x86_64", ""),
        ("linux-arm64-musl", "linux-aarch64", ""),
        ("linux-x64-musl", "linux-x86_64", ""),
        # Non-Linux targets have no triple to hand uv, and Windows never gets here.
        ("win32-arm64", "win-arm64", ""),
        ("darwin-arm64", "macosx-15.0-arm64", ""),
    ],
)
def test_python_platform_names_the_real_target_only_when_the_tag_is_wrong(
    target: str, tag: str, expected: str
) -> None:
    assert python_platform(target=target, tag=tag) == expected


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (["sync", "--locked", "--all-packages"], ["--python-platform", "triple"]),
        (["pip", "install", "--python", "venv/bin/python"], ["--python-platform", "triple"]),
        (["pip", "check", "--no-config", "--python", "venv/bin/python"], ["--python-platform", "triple"]),
        # These reject the flag, and `lock` must keep resolving against the host.
        (["venv", "--relocatable", "--python", "tools/python"], []),
        (["lock", "--python", "tools/python"], []),
        (["lock", "--check", "--python", "tools/python"], []),
        (["export", "--frozen", "--python", "tools/python"], []),
        (["cache", "prune", "--no-config"], []),
        # Already named by the caller: never doubled.
        (["sync", "--python-platform", "x86_64-unknown-linux-gnu"], []),
    ],
)
def test_python_platform_args_cover_only_the_commands_that_accept_it(command: list[str], expected: list[str]) -> None:
    assert _python_platform_args(command, triple="triple") == expected


@pytest.mark.platforms("linux")
def test_a_host_whose_tag_names_its_arch_gets_no_flag() -> None:
    """The fix must be a no-op wherever ``uname -m`` is already the real machine."""
    import sysconfig

    from pm.environment import _PLATFORM_TAGS
    from pm.store import current_target

    if sysconfig.get_platform() == _PLATFORM_TAGS.get(current_target()):
        assert python_platform() == ""
