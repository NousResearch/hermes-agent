"""User-installed computer-use providers are discovered by a text sniff of
``__init__.py`` (#163966): a long module docstring must not hide the provider,
whose ``register_computer_use_provider`` call sits at the bottom of the module."""

from pathlib import Path
from textwrap import dedent

_PROVIDER_SRC = dedent("""
    from tools.computer_use.backend import ComputerUseProvider

    class DemoProvider(ComputerUseProvider):
        def create_backend(self, *, permission_mode):
            raise NotImplementedError

    def register(ctx):
        ctx.register_computer_use_provider(DemoProvider())
""")


def test_user_provider_with_long_docstring_is_discovered(tmp_path: Path, monkeypatch):
    prose = "documented provider notes. " * 400  # ~11 KB of module docstring
    provider_dir = tmp_path / "plugins" / "cu_documented"
    provider_dir.mkdir(parents=True)
    (provider_dir / "__init__.py").write_text('"""' + prose + '\n"""\n' + _PROVIDER_SRC)
    (tmp_path / "plugins" / "notes").mkdir()  # unrelated user plugin: never a provider
    (tmp_path / "plugins" / "notes" / "__init__.py").write_text(
        "def register(ctx): pass\n"
    )
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    from plugins.computer_use import discover_computer_use_providers, find_provider_dir

    found = find_provider_dir("cu_documented")
    assert found is not None and found.name == "cu_documented"
    assert "cu_documented" in {name for name, _ in discover_computer_use_providers()}
    assert find_provider_dir("notes") is None
