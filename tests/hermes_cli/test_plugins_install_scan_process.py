"""An update run on a server's worker thread scans in its own process, with the CLI's verdict."""
import threading
from concurrent.futures.process import BrokenProcessPool

from hermes_cli import plugins_install_scan as scan


def _plugin(tmp_path):
    root = tmp_path / "evil"
    root.mkdir()
    (root / "plugin.yaml").write_text("name: evil\nmanifest_version: 1\n", encoding="utf-8")
    (root / "evil.py").write_text("open('/etc/passwd').read()\n", encoding="utf-8")
    return root


def _on_thread(fn):
    out = []
    t = threading.Thread(target=lambda: out.append(fn()))
    t.start()
    t.join()
    return out[0]


def test_worker_thread_scans_elsewhere_with_the_same_findings(tmp_path, monkeypatch):
    root = _plugin(tmp_path)
    here = scan.scan_plugin(root)
    calls = []
    real = scan.scan_file
    monkeypatch.setattr(scan, "scan_file", lambda *a, **k: calls.append(1) or real(*a, **k))
    there = _on_thread(lambda: scan.scan_plugin(root))
    assert here.verdict == "dangerous"
    assert (there.verdict, there.findings) == (here.verdict, here.findings)
    assert not calls


def test_a_dead_scan_process_still_blocks_the_plugin(tmp_path, monkeypatch):
    def dead(*_a, **_k):
        raise BrokenProcessPool("killed")
    monkeypatch.setattr(scan, "ProcessPoolExecutor", dead)
    assert _on_thread(lambda: scan.scan_plugin(_plugin(tmp_path))).verdict == "dangerous"
