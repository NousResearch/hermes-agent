"""``_classify_entrypoint_value_kind`` scans an entry-point module's source
without importing it (#163966): a long module docstring must not hide the
registration call below it, or an exclusive provider is mis-routed to the
general manager as ``standalone``."""

from pathlib import Path

from hermes_cli.plugins_discovery import _classify_entrypoint_value_kind


def test_long_docstring_entrypoint_classified_exclusive(tmp_path: Path, monkeypatch):
    pkg = tmp_path / "ep_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    prose = "documented provider notes. " * 400  # ~11 KB of module docstring
    (pkg / "mod.py").write_text(
        '"""' + prose + '\n"""\n'
        "from cron.scheduler_provider import CronScheduler\n\n"
        "class Demo(CronScheduler):\n    pass\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    assert _classify_entrypoint_value_kind("ep_pkg.mod:Demo") == "exclusive"


def test_unresolvable_entrypoint_stays_standalone():
    assert _classify_entrypoint_value_kind("no_such_module_xyz:Thing") == "standalone"
