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
from types import SimpleNamespace

import pytest

import tools.browser_use_cli as bu_cli
from agent import vault_login_classifier as classifier
from agent.redact_browser_input import _TYPING_CALLS
from tests.waiting import wait_until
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
    assert len(tags) == 50 and all(re.fullmatch("[a-z]{5}", tag) for tag in tags)


def test_a_dialog_that_opens_while_the_page_is_read_is_reported():
    def held(*_args, **_kwargs):  # a page behind a dialog answers nothing
        raise TimeoutError("timed out")

    dialogs = iter([None, {"type": "alert", "message": "Revoked"}])
    helpers = SimpleNamespace(cdp=held, _send=lambda _request: {"dialog": next(dialogs)})
    browser_use_page.install(helpers)
    assert "alert dialog is open: 'Revoked'" in helpers.page_list()


def test_text_typed_by_fill_ref_is_masked_like_fill_input():
    assert _TYPING_CALLS["fill_ref"] == _TYPING_CALLS["fill_input"]


def test_a_field_browser_vault_fills_with_a_card_or_code_is_recognised_by_the_same_words():
    """The helper runs where agent/ can't be imported, so it carries copies."""
    secret = {"cc-number", "cc-csc", "cc-exp", "cc-exp-month", "cc-exp-year"}
    words = {p.pattern for p, token in classifier._CHECKOUT_HEURISTICS if token in secret} | {classifier._RE_OTP.pattern}
    assert len(words) == 6 and words <= set(browser_use_page._SECRET_WORDS)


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
            port_file = profile / "DevToolsActivePort"
            wait_until(lambda: port_file.exists() and port_file.read_text().strip(), timeout=20, what="Chrome's port")
            monkeypatch.setenv("BU_CDP_URL", f"http://127.0.0.1:{port_file.read_text().splitlines()[0]}")
            monkeypatch.setattr(bu_cli, "_find_cli", lambda: [sys.executable, "-m", "browser_harness.run"])

            def run(code: str) -> dict:
                prelude = ("import json, re\ndef ref(text):\n"
                           "    return re.search(r'^([a-z]{5}\\d+) .*' + text, page_list(), re.MULTILINE)[1]\n")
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

    def test_a_ref_never_moves_to_a_redrawn_control(self, page):
        """Record A's only "Delete" becomes record B's: the old ref must not delete B."""
        out = page("""
js("document.body.innerHTML = `<button onclick=\\"this.outerHTML=this.outerHTML\\">Redraw</button><p id=log></p>"
   "<div id=rec><button onclick=\\"log.textContent+='A'\\">Delete</button></div>`")
old = ref('Delete')
js("history.pushState(0, '', '#b'); rec.innerHTML = `<button onclick=\\"log.textContent+='B'\\">Delete</button>`")
try: click_ref(old)
except RuntimeError as e: print(e)
print('log:', js("log.textContent"), '.')
print(click_ref(ref('Redraw')))
click_ref(ref('Delete')); print('then:', js("log.textContent"))
""")["output"]
        assert "is gone" in out and "log:  ." in out and "then: B" in out, out
        assert re.search(r'new ref: [a-z]{5}\d+ button "Redraw"', out) and "\ngone: " not in out, out

    @pytest.mark.parametrize("html, change, then", [
        ("<button id=a aria-label='Delete Alice'>x</button>", "a.ariaLabel = 'Delete Bob'", "click"),
        ("<label id=l for=a>Email</label><input id=a>", "l.textContent = 'Public comment'", "fill"),
        ("<input id=a placeholder='Message Alice'>", "a.placeholder = 'Message Bob'", "fill"),
        ("<div id=a contenteditable aria-label='Note on Alice'>old</div>", "a.ariaLabel = 'Note on Bob'", "fill"),
        ("<input id=a aria-label=Email onfocus='a.ariaLabel = `Public comment`'>", "", "fill"),
        ("<button id=a>Pay invoice 1001</button>", "a.textContent = 'Pay invoice 1002'", "click"),
        ("<button id=a>Delete row 1</button><button>Delete row 2</button>", "a.textContent = 'Delete row 2'", "click"),
        ("<button id=a>Yes</button>", "a.setAttribute('role', 'link')", "click"),
        ("<button id=a>Pay $29.99</button>", "a.textContent = 'Pay $79.99'", "click"),
        (f"<button id=a>{'Card ' * 20}Alice</button>", "a.textContent = a.textContent.replace('Alice', 'Bob')", "click"),
        ("<button id=a>Pay 30 EUR</button>", "a.textContent = 'Pay 80 EUR'", "click"),
        ("<label id=l><input id=a type=checkbox name=del><b id=t>Alice</b></label>", "t.textContent = 'Bob'", "click"),
        ("<input id=a name=qty aria-label='Seats for Alice'><input name=qty aria-label='Seats for Bob'>", "a.ariaLabel = 'Seats for Bob'", "fill"),
    ])
    def test_a_ref_is_refused_once_the_page_uses_its_element_for_something_else(self, page, html, change, then):
        out = page(f"""
js({json.dumps("document.body.innerHTML = " + json.dumps(html + "<button>Other</button><p id=log></p>")
               + "; for (const e of ['click', 'input']) a.addEventListener(e, () => log.textContent += 'hit');")})
kept = re.search(r'^([a-z]{{5}}\\d+)', page_list(), re.MULTILINE)[1]
js({json.dumps(change)})
click_ref(re.search(r'^(\\w+) button .Other', page_list('Other'), re.MULTILINE)[1])  # its report says nothing of a change made before it
act = lambda: click_ref(kept) if {then!r} == 'click' else fill_ref(kept, 'x')
for _ in range(2):  # asking again is not a yes
    try: act(); print('DONE')
    except RuntimeError as e: print('refused:', e)
print('log:', js("log.textContent"), '.')
page_list(); act(); print('then:', js("log.textContent"), '.')
""")
        assert out["success"], out
        assert "DONE" not in out["output"] and out["output"].count("is now") == 2 and "log:  ." in out["output"], out
        assert "then: hit" in out["output"], out

    @pytest.mark.parametrize("change, relist", [("b.textContent = 'Delete row 3'", ""), ("b.textContent = 'Delete row 1'", "page_list('Other')"), ("b.remove()", "")])
    def test_rows_a_filtered_list_left_out_still_tell_a_row_apart(self, page, change, relist):
        out = page("""
js("document.body.innerHTML = `<button id=a onclick=\\"log.textContent='hit'\\">Delete row 1</button><button id=b>Delete row 2</button><p id=log></p>`")
kept = re.search(r'^([a-z]{5}\\d+) button', page_list(find='row 1'), re.MULTILINE)[1]
js("a.textContent = 'Delete row 2'; CHANGE"); RELIST
try: click_ref(kept)
except RuntimeError as e: print(e)
print('log', js("log.textContent"), '.')
""".replace("CHANGE", change).replace("RELIST", relist))
        assert "is now button" in out["output"] and "log  ." in out["output"], out

    @pytest.mark.parametrize("html, change, then", [
        ("<button id=a>Cart (2)</button><button>Page 1</button>", "a.textContent = 'Cart (3)'", "click"),
        ("<a id=a href='#c'>Cart</a>", "a.textContent = 'Cart 1'", "click"),
        ("<button id=a>1 item</button>", "a.textContent = '1,204 items'", "click"),
        ("<button id=a>Skip in 0:59</button>", "a.textContent = 'Skip in 0:58'", "click"),
        ("<button id=a>Save  all</button>", "a.innerHTML = '\\n Save <b> all</b> '", "click"),
        ("<label><input id=a type=checkbox>Dark</label>", "a.checked = true", "click"),
        ("<button id=a aria-pressed=false>Mute</button>", "a.ariaPressed = 'true'; a.className = 'on'", "click"),
        ("<input id=a aria-label=City value=Rome>", "a.value = 'Oslo'", "fill"),
        ("<div id=a contenteditable>draft</div>", "a.textContent = 'another draft'", "fill"),
        ("<input id=a placeholder=Email onfocus='a.placeholder = ``'>", "", "fill"),
        ("<input id=a aria-label=City>", "a.setAttribute('role', 'combobox')", "fill"),
        ("<label id=l for=a>Email (required)</label><input id=a onfocus='l.textContent = `Email`'>", "", "fill"),
        ("<input id=a role=combobox aria-label=Destination onfocus='a.ariaLabel = `Destination, type to search`'>", "", "fill"),
        ("<input id=a name=q placeholder='Search for shoes'>", "a.placeholder = 'Search for hats'", "fill"),
        ("<button id=a>2 replies</button>", "a.textContent = '1 reply'", "click"),
        ("<button id=a>Cart (2)</button><button id=b>Cart (2)</button>", "a.textContent = b.textContent = 'Cart (3)'", "click"),
        ("<button id=a>1.2K likes</button>", "a.textContent = '1.3K likes'", "click"),
        ("<button id=a>Show password</button>", "a.textContent = 'Hide password'", "click"),
        ("<button id=a onclick='a.textContent = a.textContent == `Follow` ? `Following` : `Follow`'>Follow</button>", "a.click(); a.click()", "click"),
    ])
    def test_an_ordinary_change_of_the_same_control_keeps_its_ref(self, page, html, change, then):
        out = page(f"""
js({json.dumps("document.body.innerHTML = " + json.dumps(html + "<p id=log></p>")
               + "; for (const e of ['click', 'input']) a.addEventListener(e, () => log.textContent += 'hit ');")})
kept = re.search(r'^([a-z]{{5}}\\d+)', page_list(), re.MULTILINE)[1]
js({json.dumps(change)}); js("log.textContent = ''")
act = lambda: click_ref(kept) if {then!r} == 'click' else fill_ref(kept, 'x')
act(); act(); print('log:', js("log.textContent"))
""")
        assert out["success"] and out["output"].count("hit") >= 2, out

    @pytest.mark.parametrize("html, why", [
        ("<input id=a value=Alice><input id=b value=old aria-label=B style='display:none'>", "not visible"),
        ("<input id=a value=Alice><input id=b value=old aria-label=B onfocus='a.focus()'>", "did not keep the focus"),
        ("<input id=a value=Alice><input id=b value=old aria-label=B onfocus='setTimeout(()=>a.focus())'>", "did not keep"),
        ("<input id=a value=Alice><input id=b value=old aria-label=B onfocus='this.readOnly=true'>", "read-only"),
        ("<input id=a value=Alice><input id=b value=old aria-label=B><div style='position:fixed;inset:0'>Cover</div>", "covered"),
        ("<input id=a value=Alice><input id=b type=date aria-label=B style='visibility:hidden'>", "not visible"),
    ])
    def test_text_never_goes_to_another_field(self, page, html, why):
        shown = re.sub(r" (style|onfocus)='[^']*'|<div.*", "", html)
        out = page(f"""
js({json.dumps("document.body.innerHTML = " + json.dumps(shown))})
kept = ref('"B"')
js({json.dumps("(() => { const t = document.createElement('template'); t.innerHTML = " + json.dumps(html)
               + "; for (const n of [...t.content.querySelectorAll('#b')]) for (const x of n.attributes) b.setAttribute(x.name, x.value);"
               + " const d = t.content.querySelector('div'); if (d) document.body.append(d); })()")})
before = js("a.value + '|' + b.value")
try: print(fill_ref(kept, '2026-12-31'))
except RuntimeError as e: print('refused:', e)
print(before == js("a.value + '|' + b.value"))
""")["output"]
        assert "refused:" in out and why in out and "\nTrue" in out, out

    def test_a_click_in_a_frame_lands_on_its_control_or_not_at_all(self, page):
        out = page("""
js("document.body.innerHTML = `<iframe id=f style='width:400px;height:200px;transform:scale(.5);transform-origin:0 0;padding:20px'></iframe>"
   "<div id=lid style='display:none;position:fixed;inset:0'>Lid</div><p id=log></p>`")
js("f.contentDocument.body.innerHTML = '<button onclick=\\"parent.log.textContent+=1\\">One</button>"
   "<br><br><button onclick=\\"parent.log.textContent+=2\\">Two</button>'")
two = ref('"Two"'); click_ref(two); print('log', js("log.textContent"))
js("lid.style.display='block'")
try: click_ref(two)
except RuntimeError as e: print(e)
print('log', js("log.textContent"))
""")["output"]
        assert out.count("log 2") == 2 and "covered" in out, out

    def test_a_button_that_moves_when_scrolled_to_is_followed(self, page):
        """An endless list loads rows above "Load more" once it comes into view, and drops the button at the end."""
        out = page("""
js("document.body.innerHTML = `<div id=rows style='height:3000px'></div><button id=more onclick=\\"log.textContent+='hit'\\">Load more</button><p id=log></p>`;"
   "window.grown = 0; setInterval(() => { if (!more.isConnected || more.getBoundingClientRect().top > innerHeight) return;"
   " if (window.last) more.remove(); else if (!grown++) rows.style.height = '6000px'; }, 10)")
print(click_ref(ref('Load more'))); print('log', js("log.textContent"))
print('grown', js("grown > 0")); js("scrollTo(0, 0)"); more = ref('Load more'); js("window.last = 1")
try: click_ref(more)
except RuntimeError as e: print(e)
print('then', js("log.textContent"))
""")["output"]
        assert "log hit\ngrown True" in out and "then hit\n" in out + "\n" and "scrolled into view" in out, out

    def test_the_wait_for_a_control_to_stop_does_not_shorten_the_wait_for_an_answer(self, page):
        out = page("""
js("document.body.innerHTML = `<style>@keyframes go{from{transform:translateX(0)}to{transform:translateX(400px)}}</style><button style='animation:go 1s linear'"
   " onclick=\\"setTimeout(()=>{msg.textContent='Sent!'},250)\\">Send</button><div id=msg role=status></div>`")
print(click_ref(ref('Send')))
""")["output"]
        assert "notice: Sent!" in out, out

    def test_a_control_that_ignores_the_mouse_does_not_click_what_contains_it(self, page):
        out = page("""
js("document.body.innerHTML = `<div onclick=\\"log.textContent='hit'\\"><button style='pointer-events:none'>Inert</button></div><p id=log></p>`")
try: click_ref(ref('Inert'))
except RuntimeError as e: print(e)
print('log', js("log.textContent"), '.')
""")["output"]
        assert "covered" in out and "log  ." in out, out

    def test_a_click_never_goes_to_a_control_inside_the_one_named(self, page):
        out = page("""
js("document.body.innerHTML = `<p id=log></p><style>.w{width:300px;height:80px}.w>*{width:100%;height:100%}</style>"
   "<div role=button aria-label=Card style='width:300px;padding:30px 0;text-align:center' onclick=\\"log.textContent+='card '\\">"
   "<button onclick=\\"event.stopPropagation();log.textContent+='delete '\\">Delete</button></div>"
   "<div role=button aria-label=Full class=w onclick=\\"log.textContent+='full '\\"><button onclick=\\"log.textContent+='inner '\\">Inner</button></div>"
   "<label style='display:block;width:300px;text-align:center'><input id=agree type=checkbox style='display:none'>I agree to <a href='#terms'>the terms</a> now</label>"
   "<button onclick=\\"log.textContent+='span '\\"><span>Plain</span></button>`")
click_ref(ref('"Card"')); click_ref(ref('I agree')); click_ref(ref('Plain'))
try: click_ref(ref('"Full"'))
except RuntimeError as e: print(e)
print('log', js("log.textContent"), js("agree.checked"), js("location.hash"), '.')
""")["output"]
        assert "log card span  True  ." in out and "covered by 'Inner'" in out, out

    def test_whatever_has_its_own_ref_is_never_pressed_through_another(self, page):
        """Each kind of control around each kind the list gives a ref to: beside free space, and filling it."""
        out = page("""
js('''window.build = (outer, inner, full) => {
  document.body.innerHTML = '<p id=log></p>' + outer;
  const o = document.getElementById('o'), t = document.createElement('template');
  t.innerHTML = inner; const i = t.content.firstChild;
  o.style.cssText = 'display:block;width:300px;height:60px;padding:0;text-align:center;line-height:60px';
  i.style.cssText = full ? 'display:block;width:100%;height:60px' : 'display:inline-block;width:60px;height:20px;line-height:20px';
  i.setAttribute('aria-label', 'Inner'); o.append(i);
  i.addEventListener('click', e => { e.stopPropagation(); log.textContent += 'inner'; });
  (document.getElementById('box') || o).addEventListener('click', () => log.textContent += 'outer');
}''')
outers = ['<div id=o role=button aria-label=Outer></div>', '<a id=o href="#x" aria-label=Outer></a>', '<button id=o aria-label=Outer></button>',
          '<div id=o tabindex=0 role=option aria-label=Outer></div>', '<label id=o><input id=box type=checkbox aria-label=Outer style="display:none"></label>']
inners = ['<span onclick="1">x</span>', '<span tabindex=0>x</span>', '<span role=button>x</span>', '<button>x</button>', '<a href="#y">x</a>',
          '<span contenteditable=plaintext-only>x</span>', '<span contenteditable=TRUE>x</span>', '<input value=x>']
for o in outers:
    for i in inners:
        for full in (False, True):
            js(f"build({json.dumps(o)}, {json.dumps(i)}, {json.dumps(full)})")
            both = 'Outer' in page_list() and 'Inner' in page_list()
            try: click_ref(ref('"Outer"')); said = 'clicked'
            except RuntimeError as e: said = "refused" if "covered by 'Inner'" in str(e) else str(e)
            got = (both, said, js("log.textContent"))
            if got != ((True, 'refused', '') if full else (True, 'clicked', 'outer')): print('WRONG', o, i, full, got)
            click_ref(ref('"Inner"'))
            if 'inner' not in js("log.textContent"): print('UNREACHABLE', o, i, full)
print('checked')
""")
        assert out["success"] and out["output"].strip() == "checked", (out["output"], out.get("stderr"))

    @pytest.mark.parametrize("editable", ["true", "plaintext-only"])
    @pytest.mark.parametrize("inner", ["<input id=inner value=keep>", "<span id=inner contenteditable=plaintext-only tabindex=0>keep</span>"])
    def test_text_never_goes_to_a_field_inside_the_one_named(self, page, editable, inner):
        out = page(f"""
js({json.dumps("document.body.innerHTML = " + json.dumps(f"<div id=ed contenteditable={editable} aria-label=Editor onfocus='inner.focus()'>Body <b contenteditable=false>{inner}</b></div>"))})
try: print(fill_ref(ref('Editor'), 'x'))
except RuntimeError as e: print(e)
print('inner', js("inner.value || inner.textContent"))
""")["output"]
        assert "inner keep" in out and "did not keep the focus" in out, out

    def test_a_moving_control_is_clicked_once_it_stops_and_not_before(self, page):
        out = page("""
js("document.body.innerHTML = `<div id=col style='position:absolute;top:0'></div><p id=log></p>`; window.step = 0; window.stop = 14;"
   "for (let i = 0; i < 12; i++) { const b = document.createElement('button'); b.textContent = i == 6 ? 'Keep' : 'Delete ' + i;"
   " b.style = 'display:block;height:40px'; b.onclick = () => log.textContent += b.textContent + ' '; col.append(b); }"
   "setInterval(() => { if (step < stop) col.style.top = (step++ % 5) * 40 + 'px'; }, 30)")
click_ref(ref('Keep')); print('log', js("log.textContent"), '.')
js("window.stop = Infinity")
try: click_ref(ref('Keep'))
except RuntimeError as e: print(e)
print('then', js("log.textContent"), '.')
""")["output"]
        assert "log Keep  ." in out and "then Keep  ." in out and "keeps moving" in out, out

    def test_controls_drawn_around_slotted_content_work(self, page):
        out = page("""
js("document.body.innerHTML = `<p id=log></p><x-b><span>Save</span></x-b><br><x-b>Bare</x-b><br><x-b id=lidded>Lidded</x-b><br><x-f>Card number</x-f><x-i><button>Asleep</button></x-i>`;"
   "const add = (sel, html) => document.querySelectorAll(sel).forEach(e => { e.attachShadow({mode:'open'}).innerHTML = html;"
   " e.shadowRoot.querySelector('button')?.addEventListener('click', () => log.textContent += e.textContent + ' '); });"
   "add('x-b', '<button><slot></slot></button>'); add('x-f', '<label><slot></slot><input value=4111></label>'); add('x-i', '<div inert><slot></slot></div>')")
print(page_list())
click_ref(ref('button "Save"')); click_ref(ref('button "Bare"')); lidded = ref('button "Lidded"')
js("const d = document.createElement('div'); d.style = 'position:fixed;inset:0'; d.textContent = 'Lid'; document.body.append(d)")
try: click_ref(lidded)
except RuntimeError as e: print(e)
print('log', js("log.textContent"), '.')
""")["output"]
        assert "log Save Bare  ." in out and "covered by 'Lid'" in out, out
        listed = out.split("log ")[0]
        assert listed.count("Save") == 1 and listed.count("Bare") == 1 and "Asleep\"" not in listed, out
        assert '"Card number" filled' in listed and "4111" not in out, out

    def test_a_value_the_field_cannot_hold_changes_nothing(self, page):
        out = page("""
js("document.body.innerHTML = `<input type=date aria-label=Day value=2026-01-01><input type=range aria-label=Level value=20>"
   "<input type=color aria-label=Tint value='#112233'><input type=number aria-label=Count value=42><p id=log></p>`;"
   "for (const t of ['input','change']) document.addEventListener(t, () => log.textContent += t)")
values = "[...document.querySelectorAll('input')].map(e => e.value).join()"
for name, bad in (('Day', '31/12/2026'), ('Level', 'abc'), ('Tint', 'bad'), ('Count', '12abc')):
    try: print('FILLED', fill_ref(ref(name), bad))
    except RuntimeError as e: print(e)
print('kept', js(values), js("log.textContent"), '.')
for name, good in (('Day', ''), ('Level', '70'), ('Tint', '#AABBCC'), ('Count', '-1.5')): fill_ref(ref(name), good)
print('then', js(values))
""")["output"]
        assert "FILLED" not in out and "kept 2026-01-01,20,#112233,42  ." in out and "then ,70,#aabbcc,-1.5" in out, out
        assert "such as #3366ff" in out, out

    def test_a_fill_keeps_the_exact_value_or_changes_nothing(self, page):
        """Values a browser would shorten, round, clamp or drop, against each kind of field."""
        out = page("""
fields = {'<input>': ['Alexandra', ' a  b ', 'a\\nb', ''], '<input maxlength=4>': ['Alexandra', 'Alex', '\U0001f600\U0001f600', '\U0001f600\U0001f600x', 'a\\n'],
  '<textarea maxlength=4></textarea>': ['a\\r\\nbc', 'a\\nbcd', 'abcde'], '<input type=search maxlength=2>': ['abc', 'ab'], '<input type=tel maxlength=3>': ['1234', '123'],
  '<input type=url>': ['http://a.b/c', 'x\\ny'], '<input type=email maxlength=5>': ['a@b.c', ' x@y.z', 'x@y.z '], '<input type=url maxlength=12>': [' http://a.b/c'], '<input type=password maxlength=3>': ['abcd', 'abc'],
  '<input type=number min=0 max=10 step=2>': ['15', '3', '1.50', '1e2', '1,5', 'x', ''],
  '<input type=range min=0 max=10 step=2>': ['9', '15', '-1', '8', '8.0', 'x', ''], '<input type=range min=-1 max=1 step=any>': ['0.25', '1.01', ''],
  '<input type=range min=0 max=1 step=0.1>': ['0.3', '0.35'], '<input type=color>': ['#ABCDEF', 'red', '#abc'],
  '<input type=date min=2026-01-01>': ['2025-02-28', '2026-02-30', ''], '<input type=time>': ['14:30', '14:30:05', '25:00'],
  '<input type=month>': ['2026-12', '2026-13'], '<input type=week>': ['2026-W52', '2026-W60'], '<input type=datetime-local>': ['2026-12-31T14:30', '2026-12-31']}
start = {'number': '4', 'range': '0', 'color': '#112233', 'date': '2026-01-01', 'time': '01:01', 'month': '2026-01', 'week': '2026-W01', 'datetime-local': '2026-01-01T01:01'}
for html, values in fields.items():
    kind = (re.search('type=([a-z-]+)', html) or [0, 'text'])[1]; old = start.get(kind, 'old'[:2])
    for value in values:
        js("document.body.innerHTML = " + json.dumps(html) + "; window.edits = 0; window.f = document.body.firstChild; f.setAttribute('aria-label', 'F'); f.value = "
           + json.dumps(old) + "; f.oninput = f.onchange = () => edits++")
        try: fill_ref(ref('"F"'), value); said = 'filled'
        except RuntimeError as e: said = 'refused' if 'was not changed' in str(e) else str(e)
        kept, edits = js("[f.value, edits]")
        same = kept == value.replace('\\r\\n', '\\n') or kind == 'color' and kept == value.lower() or (kind, value, kept) == ('range', '8.0', '8')
        print(said, html, repr(value), kept) if said == 'filled' else None
        if not (same if said == 'filled' else said == 'refused' and kept == old and not edits): print('WRONG', html, repr(value), said, repr(kept), edits)
print('checked')
""")
        assert out["success"] and "WRONG" not in out["output"] and "checked" in out["output"], (out["output"], out.get("stderr"))
        assert out["output"].count("filled ") == 28, out["output"]

    def test_choosing_in_a_list_that_allows_several_keeps_the_others(self, page):
        out = page("""
js("document.body.innerHTML = `<select id=s multiple aria-label=Tags><option selected>Red<option>Green<option selected>Blue</select>`; window.edits = 0; s.onchange = () => edits++")
print(page_list()); print(fill_ref(ref('Tags'), 'green')); print('kept', js("[...s.selectedOptions].map(o => o.label).join()"), js('edits'))
""")["output"]
        assert '"Tags" several allowed = "Red", "Blue"' in out and "kept Red,Green,Blue 1" in out, out
        assert re.search(r'changed: \w+ select "Tags" several allowed = "Red", "Green", "Blue"', out) and "but the page" not in out, out

    def test_text_never_goes_to_a_frame_that_took_the_focus(self, page):
        out = page("""
js("document.body.innerHTML = `<div contenteditable=true aria-label=Editor onfocus='f.focus()'>Body <iframe id=f sandbox='allow-scripts' srcdoc='<input autofocus>'></iframe></div>`")
import time; time.sleep(0.5)
try: print('FILLED', fill_ref(ref('Editor'), 'x'))
except RuntimeError as e: print(e)
""")["output"]
        assert "FILLED" not in out and "did not keep the focus" in out, out

    def test_a_value_the_page_changes_afterwards_is_reported(self, page):
        out = page("""
js("document.body.innerHTML = `<input aria-label=Phone oninput=\\"this.value='(' + this.value + ')'\\"><input aria-label=Fixed value=keep oninput=\\"this.value='keep'\\">"
   "<input type=password aria-label=Password oninput=\\"this.value='other1'\\"><select aria-label=Plan onchange='this.selectedIndex=0'><option>Free<option>Pro</select><input aria-label=Plain>`")
for name, value in (('Phone', '555'), ('Fixed', 'new'), ('Password', 'hunter2'), ('Plan', 'Pro'), ('Plain', 'ok')): print('--', fill_ref(ref(name), value))
""")["output"].split("--")
        assert "holds '(555)'" in out[1] and "holds 'keep'" in out[2] and "holds '\"Free\"'" in out[4], out
        assert "it is not what was given" in out[3] and "other1" not in out[3] and "but the page" not in out[5], out

    def test_an_option_and_a_text_are_found_as_they_are_printed(self, page):
        out = page("""
js("document.body.innerHTML = `<select id=s aria-label=Town><option>Los Angeles<option value=' la '>New&nbsp; York<option>Department of extremely long names, east"
   "<option>Department of extremely long names, west<option>A single option that is much too long to be printed whole</select>"
   "<p>Terms and&nbsp;conditions ${'word '.repeat(200)} needle</p><button>${'Long '.repeat(30)} pin</button>`")
listed = page_list(); long = re.search('A single[^|\\n]*\u2026', listed)[0]
for value in ('New York', 'la', long, 'los angeles'): fill_ref(ref('Town'), value); print('picked', js("s.selectedIndex"))
try: fill_ref(ref('Town'), 'Department of\u2026')
except RuntimeError as e: print(e)
for text in ('terms and conditions', 'word  needle', 'pin'): print(text, '=>', page_list(find=text)[-60:])
""")
        assert out["success"], out["stderr"]
        out = out["output"]
        assert re.findall(r"picked (\d)", out) == ["1", "1", "4", "0"], out
        assert "Options: Department of extremely long names, east | Department of extremely long names, west" in out, out
        assert "nothing matches" not in out and out.count("needle") == 2, out

    @pytest.mark.parametrize("field", ["<input id=b aria-label=B value=old>", "<select id=b aria-label=B><option>old<option>new</select>"])
    def test_a_dialog_opened_by_moving_the_focus_is_reported_and_nothing_filled(self, page, field):
        out = page(f"""
js({json.dumps("document.body.innerHTML = " + json.dumps("<input id=a>" + field) + "; a.focus(); a.onblur = () => alert('Required'); b.onfocus = () => document.title = 'resumed'")})
print(fill_ref(ref('"B"'), 'new'))
""")
        assert out["success"] and "Required" in out["output"] and "was not filled" in out["output"], out.get("stderr")
        # The held script goes on from the focus event to its end before the page can answer anything else.
        after = page("cdp('Page.handleJavaScriptDialog', accept=True)\nimport time\nend = time.monotonic() + 20\n"
                     "while js('document.title') != 'resumed' and time.monotonic() < end: time.sleep(0.02)\n"
                     "print('value', js('b.value'), js('document.title'))")
        assert "value old resumed" in after["output"], after

    def test_a_dialog_a_fill_opens_is_reported(self, page):
        out = page("""
js("document.body.innerHTML = `<select aria-label=Plan onchange=\\"confirm('Sure?')\\"><option>Free<option>Pro</select>`")
print(fill_ref(ref('Plan'), 'pro'))
""")
        assert out["success"] and "Sure?" in out["output"], out.get("stderr")
        done = page("""
cdp('Page.handleJavaScriptDialog', accept=True)
js("document.body.innerHTML = `<input aria-label=Note oninput=\\"alert('Typed')\\">`")
print(fill_ref(ref('Note'), 'x'))
""")
        assert done["success"] and "Typed" in done["output"], done["stderr"]
        page("cdp('Page.handleJavaScriptDialog', accept=True)")

    def test_an_option_is_looked_up_in_the_list_the_select_shows_once_focused(self, page):
        out = page("""
js("document.body.innerHTML = `<select id=s aria-label=Pick onfocus=\\"this.innerHTML='<option>new<option>old<option>x'\\"><option>old<option>x</select>`")
fill_ref(ref('Pick'), 'x'); print('picked', js("s.value"))
""")["output"]
        assert "picked x" in out, out

    def test_an_option_goes_by_the_label_the_page_shows(self, page):
        out = page("""
js("document.body.innerHTML = `<select id=s aria-label=Plan><option>Choose</option>"
   "<option label=Free value=free>Basic</option><option label=Basic value=basic>Standard</option></select>`")
print(page_list())
fill_ref(ref('Plan'), 'Basic'); print('picked', js('s.value'))
""")["output"]
        assert "Choose | Free | Basic" in out and "picked basic" in out, out

    @pytest.mark.parametrize("event", ["onclick", "onmousedown"])
    def test_a_click_that_closes_its_tab_is_reported_as_done(self, page, event):
        out = page("""
js("document.body.innerHTML = `<button onclick=\\"window.open('second.html','w','width=400,height=300')\\">Open</button>`")
switch_tab(re.search(r'new tab (\\w+)', click_ref(ref('Open')))[1]); wait_for_load()
js("document.body.innerHTML = `<button EVENT=\\"opener.document.title='Done'; window.close()\\">Finish</button>`")
print(click_ref(ref('Finish')))
print([tab['title'] for tab in list_tabs()])
""".replace("EVENT", event))
        assert out["success"] and "'Done'" in out["output"] and "clicked" in out["output"], out
        assert "this tab closed" in out["output"], out

    def test_a_page_element_named_like_the_helper_does_not_stop_it(self, page):
        out = page("""
goto_url("data:text/html,<h2 id=H>Letter H</h2><button>Go</button>"); wait_for_load()
print(page_list())
""")
        assert out["success"] and "# Letter H" in out["output"] and '"Go"' in out["output"], out

    def test_text_in_a_clickable_or_focusable_wrapper_is_listed(self, page):
        out = page("""
js("document.body.innerHTML = `<div tabindex=0><p>Total: $42</p><button>Buy</button></div><div onclick=''><p>Tax: $3</p><button>Pay</button></div>`")
print(page_list())
""")["output"]
        assert "Total: $42" in out and "Tax: $3" in out and out.count("Buy") == 1, out

    def test_card_and_code_fields_show_no_value_whatever_part_of_the_label_says_so(self, page):
        out = page("""
js("document.body.innerHTML = `<label>Valid until<input placeholder='MM/YY' value='07/29'></label>"
   "<input aria-label=Digits title='Card number' value='4111 1111 1111 1111'><input name=pan value=5500><input name=cc_number value=6011>"
   "<input aria-label='Enter digits' placeholder='Verification code' value=918273><input name=totp value=112233>"
   "<select name=exp_month><option>01<option selected>07</select><input aria-label=City value=Rome>`")
print(page_list())
""")["output"]
        for value in ("07/29", "4111", "5500", "6011", "918273", "112233", '= "07"'):
            assert value not in out, (value, out)
        assert out.count("filled") == 7 and '= "Rome"' in out, out

    def test_the_list_reads_the_page_and_keeps_usable_controls_under_its_limit(self, page):
        out = page("print(page_list(max_items=9))")["output"]
        assert re.search(r'"Password"\nCard on file: Visa 4242\n', out), out  # in place, and not split by <b>
        assert 'button "Save" disabled' not in out and "more controls" in out  # the disabled one gave way
        assert out.count("Full name") == 1  # a label is not repeated as text
