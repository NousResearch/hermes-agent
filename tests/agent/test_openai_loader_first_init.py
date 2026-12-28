"""The shared ``openai.OpenAI`` loader hands out the class only once the SDK's resources are imported.

A second thread asking for the class while the first one is still importing ``openai.resources.chat``
used to get it at once and build a client mid-import. The first initialization is serialized and the
class is published after the resource import; a failed import publishes nothing, so the next call retries.
Each case runs in a subprocess so it starts with a clean ``sys.modules``; a ``sys.meta_path`` finder
holds or fails the real import at the chosen module.
"""

import subprocess
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

GATE = textwrap.dedent("""
    import importlib.abc, sys, threading
    class Gate(importlib.abc.MetaPathFinder):
        def __init__(self, name, fail_times=0):
            self.name, self.fail_times = name, fail_times
            self.entered, self.release = threading.Event(), threading.Event()
        def find_spec(self, fullname, path, target=None):
            if fullname != self.name:
                return None
            if self.fail_times:
                self.fail_times -= 1
                raise ImportError(f"injected failure for {fullname}")
            self.entered.set()
            self.release.wait(30)
            return None  # fall through to the real import
""")

CONCURRENT = GATE + textwrap.dedent("""
    import time
    gate = Gate("openai.resources.chat")
    sys.meta_path.insert(0, gate)
    from agent import process_bootstrap as pb
    got = {}
    first = threading.Thread(target=lambda: got.setdefault("first", pb._load_openai_cls()))
    first.start()
    assert gate.entered.wait(60), "first loader never reached the resource import"
    calling = threading.Event()
    def second_caller():
        calling.set()  # about to enter the loader while the first is held mid-import
        got.setdefault("second", pb._load_openai_cls())
    second = threading.Thread(target=second_caller)
    second.start()
    assert calling.wait(60), "second caller never reached the loader"
    second.join(2.0)
    early = "second" in got
    gate.release.set()
    first.join(60); second.join(60)
    assert not early, "a concurrent caller got the class while the resources were still importing"
    assert got["first"] is got["second"]
    assert "openai.resources.chat" in sys.modules and "openai.resources.responses" in sys.modules
""")

FAIL_RETRY = GATE + textwrap.dedent("""
    from agent import process_bootstrap as pb
    sys.meta_path.insert(0, Gate("openai", fail_times=1))
    try:
        pb._load_openai_cls()
    except ImportError:
        pass
    else:
        raise AssertionError("injected SDK import failure did not surface")
    assert pb._OPENAI_CLS_CACHE is None
    gate = Gate("openai.resources.chat", fail_times=1)
    gate.release.set()
    sys.meta_path.insert(0, gate)
    cls = pb._load_openai_cls()  # the SDK imports; its chat resources fail once
    assert cls.__name__ == "OpenAI" and pb._OPENAI_CLS_CACHE is None, "published before resources imported"
    assert pb._load_openai_cls() is cls and pb._OPENAI_CLS_CACHE is cls  # retry completes and publishes
    assert "openai.resources.chat" in sys.modules
""")


def _run(script):
    proc = subprocess.run([sys.executable, "-c", script], cwd=REPO, capture_output=True, text=True, check=False,
                          encoding="utf-8", timeout=300, stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]


def test_concurrent_caller_waits_for_resource_import():
    _run(CONCURRENT)


def test_failed_first_import_publishes_nothing_and_retries():
    _run(FAIL_RETRY)
