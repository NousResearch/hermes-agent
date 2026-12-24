"""``page_list`` / ``click_ref`` / ``fill_ref`` (tools/browser_use_page.py).

The page side only means something in a real browser, so ``TestLivePage`` drives one through browser_exec and is
opt-in like tests/browser/test_browser_supervisor.py:
``HERMES_E2E_BROWSER=1 scripts/run_tests.sh -m integration tests/tools/test_browser_use_page.py``.
"""

import functools
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

import tools.browser_use_cli as bu_cli
from agent.redact_browser_input import _TYPING_CALLS
from tools import browser_use_page


def test_a_workspace_helper_of_the_same_name_is_kept():
    def mine(ref):  # stands in for one agent_helpers.py defined
        return ref

    helpers = SimpleNamespace(click_ref=mine)
    browser_use_page.install(helpers)
    assert helpers.click_ref is mine
    assert callable(helpers.page_list) and callable(helpers.fill_ref)


def test_refs_of_two_documents_do_not_share_a_prefix():
    tags = {browser_use_page._document_tag(f"LOADER{i}") for i in range(50)}
    assert len(tags) == 50 and all(re.fullmatch("[a-z]{3}", tag) for tag in tags)


def test_text_typed_by_fill_ref_is_masked_like_fill_input():
    assert _TYPING_CALLS["fill_ref"] == _TYPING_CALLS["fill_input"]


_PAGE = """<!doctype html><title>Form</title>
<label for=n>Full name</label><input id=n value=old>
<label>City <select><option>Paris<option>Rome</select></label>
<label><input type=checkbox style="position:absolute;opacity:0;width:0;height:0">Dark mode</label>
<input id=cardNumber aria-label="Pay with"><input autocomplete="section-a one-time-code" aria-label=Digits>
<input type=date aria-label="Start date"><input type=password aria-label=Password>
<p>Card on file: <b>Visa 4242</b></p><button id=save disabled>Save</button>
<button onclick="setTimeout(()=>{msg.textContent='Saved!'},200)">Slow</button>
<button onclick="cover.style.display='block'">Cookies</button>
<div id=msg role=status></div><div id=host></div><a href="second.html">Next page</a>
<div id=list></div><button onclick="draw()">Redraw</button>
<div style="height:3000px"></div><button onclick="this.textContent='Hit'">Far down</button>
<div id=cover style="display:none;position:fixed;inset:0"><button onclick="cover.style.display='none'">Accept</button></div>
<script>
let rows = 3;
const draw = () => { list.innerHTML = '<button>Only one</button>' + '<button>Delete</button>'.repeat(rows--); };
draw();
n.addEventListener('input', e => { save.disabled = !(e.isTrusted && n.value === 'Ana'); });
host.attachShadow({mode: 'open'}).innerHTML = '<button onclick="this.textContent=\\'Shadow hit\\'">Shadow</button>';
</script>"""


@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("HERMES_E2E_BROWSER", "").strip() != "1",
                    reason="real-browser E2E: set HERMES_E2E_BROWSER=1 to opt in")
class TestLivePage:
    @pytest.fixture
    def page(self, tmp_path, monkeypatch):
        """``run(code)`` in browser_exec on a real page, with ``ref(text)`` defined for the code."""
        chrome = next(filter(None, map(shutil.which, ("google-chrome", "chromium", "chromium-browser"))), None)
        if not chrome:
            pytest.skip("Chrome/Chromium not installed")
        site = tmp_path / "site"
        site.mkdir()
        (site / "index.html").write_text(_PAGE, encoding="utf-8")
        (site / "second.html").write_text("<title>Second</title><button>Only here</button>", encoding="utf-8")
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(site))
        web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=web.serve_forever, daemon=True).start()
        profile = tmp_path / "chrome"
        proc = subprocess.Popen([chrome, "--headless=new", "--no-sandbox", "--remote-debugging-port=0",
                                 f"--user-data-dir={profile}", "about:blank"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            port_file, deadline = profile / "DevToolsActivePort", time.monotonic() + 20
            while not (port_file.exists() and port_file.read_text().strip()) and time.monotonic() < deadline:
                time.sleep(0.1)
            monkeypatch.setenv("BU_CDP_URL", f"http://127.0.0.1:{port_file.read_text().splitlines()[0]}")
            monkeypatch.setattr(bu_cli, "_find_cli", lambda: [sys.executable, "-m", "browser_harness.run"])

            def run(code: str) -> dict:
                prelude = ("import re\ndef ref(text):\n"
                           "    return re.search(r'^([a-z]{3}\\d+) .*' + text, page_list(), re.MULTILINE)[1]\n")
                return json.loads(bu_cli.browser_exec(prelude + code, task_id="t", timeout_s=60))

            opened = run(f"new_tab('http://127.0.0.1:{web.server_port}/index.html'); wait_for_load(); print(page_list())")
            assert opened["success"], opened
            yield run
        finally:
            proc.kill()
            proc.wait()
            web.shutdown()

    def test_actions_reach_the_page_and_report_what_changed(self, page):
        out = page("print(fill_ref(ref('Full name'), 'Ana'))\nprint(fill_ref(ref('City'), 'rome'))\n"
                   "print(click_ref(ref('Dark mode')))\nprint(fill_ref(ref('Start date'), '2026-12-31'))\n"
                   "print(fill_ref(ref('Password'), 'hunter2'))\nprint(click_ref(ref('Shadow')))\n"
                   "print(click_ref(ref('Far down')))\nprint(click_ref(ref('Slow')))\nprint(page_list())")["output"]
        for line in ('textbox "Full name" = "Ana"', 'select "City" = "Rome"', 'checkbox "Dark mode" checked',
                     'textbox "Start date" = "2026-12-31"', 'button "Shadow hit"', 'button "Hit"'):
            assert re.search(rf"changed: \w+ {re.escape(line)}", out), (line, out)
        assert re.search(r'changed: \w+ button "Save"$', out, re.MULTILINE)  # trusted input enabled it
        # A 200 ms timer in a background tab, where Chrome otherwise runs timers once a second.
        assert "notice: Saved!" in out
        assert "hunter2" not in out

    def test_a_card_number_or_code_is_shown_only_as_filled(self, page):
        out = page("js(\"cardNumber.value='4242 4242 4242 4242'\")\nprint(fill_ref(ref('Digits'), '918273'))\nprint(page_list())")["output"]
        assert "4242 4242" not in out and "918273" not in out
        assert re.search(r'"Pay with" filled$', out, re.MULTILINE) and re.search(r'"Digits" filled$', out, re.MULTILINE), out

    def test_a_covered_or_outdated_ref_clicks_nothing(self, page, tmp_path):
        kept = str(tmp_path / "ref.txt")
        covered = page(f"open({kept!r}, 'w').write(ref('Full name'))\nfar = ref('Slow')\nclick_ref(ref('Cookies'))\nclick_ref(far)")
        assert not covered["success"] and "covered by" in covered["stderr"]
        moved = page("click_ref(ref('Accept'))\nprint(click_ref(ref('Next page')))")["output"]
        assert "second.html" in moved and 'button "Only here"' in moved
        stale = page(f"click_ref(open({kept!r}).read())")
        assert not stale["success"] and "is gone" in stale["stderr"]

    def test_a_redrawn_control_keeps_its_ref_unless_another_has_its_name(self, page):
        """An app that rebuilds its list: the refs of "Delete" buttons must not slide to other rows."""
        out = page("refs = lambda text: re.findall(r'^([a-z]{3}\\d+) button \"' + text, page_list(), re.MULTILINE)\n"
                   "one, many = refs('Only one'), refs('Delete')\nclick_ref(ref('Redraw'))\n"
                   "print(refs('Only one') == one, len(many), len(refs('Delete')), set(many) & set(refs('Delete')))")
        assert out["output"].split("\n")[0] == "True 3 2 set()", out

    def test_the_list_reads_the_page_and_keeps_usable_controls_under_its_limit(self, page):
        out = page("print(page_list(max_items=9))")["output"]
        assert re.search(r'"Password"\nCard on file: Visa 4242\n', out), out  # in place, and not split by <b>
        assert 'button "Save" disabled' not in out and "more controls" in out  # the disabled one gave way
        assert out.count("Full name") == 1  # a label is not repeated as text
