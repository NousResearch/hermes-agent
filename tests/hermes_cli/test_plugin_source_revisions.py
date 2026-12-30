"""Code identity on an equal-size install with preserved timestamps."""
import os

import pytest

from hermes_cli.plugins_loader import _evict_modules, load_package


def test_category_versions_freeze_lazy_imports_and_survive_broken_update(tmp_path):
    package = tmp_path / "engine"
    package.mkdir()
    init = package / "__init__.py"
    init.write_text("def value():\n    from .nested.word import WORD\n    return WORD\n")
    nested = package / "nested"
    nested.mkdir()
    word = nested / "word.py"
    name = "hermes_plugins.revision_engine"
    modules = []

    def load(value):
        word.write_text(f"WORD = {value!r}\n")
        os.utime(word, (1700000000, 1700000000))
        module = load_package(package, name, category=True)
        modules.append(module)
        return module

    try:
        old = load("one")
        assert load("one") is old
        new = load("two")
        assert new.value() == "two"
        assert old.value() == "one"
        init.write_text("raise ValueError('broken update')")
        with pytest.raises(ValueError, match="broken update"):
            load("bad")
        assert new.value() == "two"
    finally:
        for module in modules:
            _evict_modules(module.__name__)
