"""``_defines_memory_provider()`` memoization: the cached verdict must track the package's content.

The AST scan is ~35 ms per package and discovery runs on every dashboard plugins-hub rebuild, so the
result is memoized on the package's ``(name, sha1)`` module signature. A cache here is only safe if a
rewritten package can never reuse an old verdict — that is what these tests pin down.
"""

from __future__ import annotations

import plugins.memory as mem_memory

_PROVIDER = """
from plugins.memory.types import MemoryProvider


class Mine(MemoryProvider):
    pass
"""

_NOT_PROVIDER = '''
"""A docstring that mentions MemoryProvider but defines nothing."""


def helper():
    return 1
'''

_REGISTER = """
from somewhere import register_memory_provider

register_memory_provider("thing")
"""


def _provider_dir(tmp_path, body):
    d = tmp_path / "prov"
    d.mkdir()
    (d / "__init__.py").write_text(body, encoding="utf-8")
    return d


def test_second_call_does_not_rescan(tmp_path, monkeypatch):
    d = _provider_dir(tmp_path, _PROVIDER)
    mem_memory._DEFINES_MEMO.clear()

    calls = []
    real = mem_memory._scan_for_memory_provider
    monkeypatch.setattr(mem_memory, "_scan_for_memory_provider", lambda path: (calls.append(path), real(path))[1])

    assert mem_memory._defines_memory_provider(d) is True
    assert mem_memory._defines_memory_provider(d) is True
    assert len(calls) == 1, "the verdict must come from the memo on the second call"


def test_rewriting_the_package_invalidates_the_verdict(tmp_path):
    d = _provider_dir(tmp_path, _PROVIDER)
    assert mem_memory._defines_memory_provider(d) is True

    # Content changes, mtimes may not (same second) — the key is the hash, not the mtime.
    (d / "__init__.py").write_text(_NOT_PROVIDER, encoding="utf-8")
    assert mem_memory._defines_memory_provider(d) is False


def test_adding_a_module_invalidates_the_verdict(tmp_path):
    d = _provider_dir(tmp_path, _NOT_PROVIDER)
    assert mem_memory._defines_memory_provider(d) is False

    (d / "extra.py").write_text(_REGISTER, encoding="utf-8")
    assert mem_memory._defines_memory_provider(d) is True


def test_docstring_mention_is_not_a_provider(tmp_path):
    d = _provider_dir(tmp_path, _NOT_PROVIDER)
    assert mem_memory._defines_memory_provider(d) is False


def test_register_call_counts_as_a_provider(tmp_path):
    d = _provider_dir(tmp_path, _REGISTER)
    assert mem_memory._defines_memory_provider(d) is True


def test_unreadable_dir_still_answers_and_is_not_memoized(tmp_path, monkeypatch):
    """An OSError while hashing disables memoization for that call — it never yields a wrong verdict."""
    d = _provider_dir(tmp_path, _PROVIDER)
    mem_memory._DEFINES_MEMO.clear()

    monkeypatch.setattr(type(d), "read_bytes", lambda self: (_ for _ in ()).throw(OSError("boom")))

    # The signature is unavailable, so the scan runs unmemoized and still reports the truth.
    assert mem_memory._defines_memory_provider(d) is True
    assert mem_memory._DEFINES_MEMO == {}, "an unreadable dir must not poison the memo"


def test_memo_is_bounded(tmp_path):
    mem_memory._DEFINES_MEMO.clear()
    for i in range(mem_memory._DEFINES_MEMO_MAX + 1):
        d = tmp_path / f"p{i}"
        d.mkdir()
        (d / "__init__.py").write_text(_NOT_PROVIDER, encoding="utf-8")
        mem_memory._defines_memory_provider(d)

    assert len(mem_memory._DEFINES_MEMO) <= mem_memory._DEFINES_MEMO_MAX
