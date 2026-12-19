"""Exercise vault payments in a fresh headless Chrome profile with two loopback origins.

Run: <test-venv>/bin/python evals/vault_payment_iframe_live_e2e.py <chrome-executable>
"""
from __future__ import annotations

import http.server
import io
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
TASK = "vault-payment-iframe-e2e"
CARD = {"card_number": "4111111111111111", "exp_month": "07", "exp_year": "2029", "cvc": "987"}
FIELDS = "Array.from(document.querySelectorAll(\"input\"), (element) => element.value)"


@contextmanager
def serve(body: str):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, format: str, *args: object) -> None:
            pass

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            worker.join()


def devtools_socket(profile: Path) -> str:
    active = profile / "DevToolsActivePort"
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if active.exists():
            lines = active.read_text().splitlines()
            if len(lines) == 2:
                return f"ws://127.0.0.1:{lines[0]}{lines[1]}"
        time.sleep(0.05)
    raise RuntimeError("The isolated Chrome instance did not start CDP")


def assert_card_fill(endpoint: str, shop: str, gateway: str) -> None:
    from agent.vault_store import get_vault_store
    from browser.supervisor import SUPERVISOR_REGISTRY
    from tools.browser_cdp_tool import _browser_cdp_via_supervisor
    from tools.browser_vault_tool import _handle_vault

    supervisor = SUPERVISOR_REGISTRY.get_or_start(task_id=TASK, cdp_url=endpoint)

    def checked_session() -> str:
        session = supervisor.current_page_session()
        assert session is not None, "The supervisor lost the checkout tab"
        return session

    try:
        card = get_vault_store().add_item("payment", "Synthetic test card", CARD)
        page_session = checked_session()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if any(not f.is_top and f.session_id != page_session for f in supervisor.page_frame_contexts(page_session)):
                break
            time.sleep(0.05)
        else:
            raise AssertionError("Expected a separate CDP session for the cross-site iframe")

        def fill(choice: str, *, before_reply=None):
            with patch("approval.prompt.request_elicitation_consent", return_value=choice, side_effect=before_reply) as prompt:
                result = _handle_vault({"action": "fill", "handle": card.id}, task_id=TASK)
            prompt.assert_called_once()
            message = prompt.call_args.args[0]
            assert all(value in message for value in ("Synthetic test card", shop, gateway)), message
            return result

        def frame_values(expected: list[str]):
            session = checked_session()
            frame = next(f for f in supervisor.page_frame_contexts(session) if not f.is_top)
            assert frame.session_id != session, "The gateway must be an out-of-process iframe"
            verified = supervisor.evaluate_runtime(
                f"JSON.stringify({FIELDS}) === JSON.stringify({json.dumps(expected)})",
                session_id=session, frame=frame, secret=True, await_promise=False,
            )
            assert verified.get("result") is True, "Gateway field values did not match"
            return frame

        declined = json.loads(fill("decline"))
        assert declined.get("error_type") == "payment_declined", declined
        frame_values(["", "", ""])
        print(f"Decline left the gateway empty. The prompt named the card, {shop} and {gateway}.")

        def navigate_during_prompt(*args, **kwargs):
            previous = frame_values(["", "", ""])
            session = checked_session()
            supervisor.evaluate_runtime('location.search = "?reloaded=1"', session_id=session, frame=previous)
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                for frame in supervisor.page_frame_contexts(session):
                    if frame.frame_id == previous.frame_id and frame.context_id != previous.context_id:
                        if supervisor.evaluate_runtime('location.search === "?reloaded=1"',
                                                       session_id=session, frame=frame).get("result") is True:
                            return "accept"
                time.sleep(0.05)
            raise AssertionError("Expected the approved gateway document to be replaced")

        moved = json.loads(fill("accept", before_reply=navigate_during_prompt))
        assert moved.get("error_type") == "origin_changed", moved
        frame_values(["", "", ""])
        print("Replacing the gateway document during confirmation invalidated the approval and wrote nothing.")

        raw = fill("accept")
        result = json.loads(raw)
        assert result.get("fields") == ["cc-csc", "cc-exp", "cc-number"] and result.get("filled_fields") == 3, result
        values = ["4111 1111 1111 1111", "07 / 29", CARD["cvc"]]
        frame = frame_values(values)
        cdp = _browser_cdp_via_supervisor(TASK, frame.frame_id, "Runtime.evaluate",
                                          {"expression": FIELDS, "returnByValue": True}, 5)
        assert json.loads(cdp)["result"]["result"]["value"] == ["«redacted-vault-secret»"] * 3
        numeric = _browser_cdp_via_supervisor(TASK, frame.frame_id, "Runtime.evaluate", {
            "expression": f"{FIELDS}.map((v) => Number(v.replaceAll(' ', ''))).filter(Number.isFinite)",
            "returnByValue": True,
        }, 5)
        assert json.loads(numeric)["result"]["result"]["value"] == ["«redacted-vault-secret»"] * 2
        assert all(value not in raw + cdp + numeric for value in (*values, CARD["card_number"], "07/29"))
        top = supervisor.evaluate_runtime("document.querySelector('input').value")
        assert top.get("result") == "", "The parent field must be left empty"
        print("Approval filled all three fields in the gateway CDP session. Vault output and model-facing CDP reads redacted the card values.")
    finally:
        SUPERVISOR_REGISTRY.stop(TASK)


def main(chrome: str) -> None:
    sys.path.insert(0, str(ROOT))
    # Keep even devtools wire logging at DEBUG to exercise the supervisor logging boundary.
    logs = io.StringIO()
    logging.basicConfig(level=logging.DEBUG, stream=logs, force=True)
    with tempfile.TemporaryDirectory(prefix="hermes-payment-iframe-", dir=os.environ.get("TMPDIR")) as root:
        base = Path(root)
        os.environ["HERMES_HOME"] = str(base / "hermes")
        profile = base / "chrome"
        with serve("""<!doctype html><input name="creditCard[number]">
                   <input name="cardExpiry"><input name="creditCard[securityCode]">
                   <script>
                   const [number, expiry] = document.querySelectorAll('input');
                   number.addEventListener('input', () => { number.value = number.value.match(/.{1,4}/g).join(' '); });
                   expiry.addEventListener('input', () => { expiry.value = expiry.value.replace('/', ' / '); });
                   </script>""") as payment_port:
            gateway = f"http://localhost:{payment_port}"
            with serve(f'<!doctype html><input name="unrelated"><iframe src="{gateway}"></iframe>') as shop_port:
                shop = f"http://127.0.0.1:{shop_port}"
                with subprocess.Popen([
                    chrome, "--headless", "--site-per-process", "--no-first-run",
                    "--disable-background-networking", "--remote-debugging-port=0", f"--user-data-dir={profile}", shop,
                ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as browser:
                    try:
                        assert_card_fill(devtools_socket(profile), shop, gateway)
                    finally:
                        browser.terminate()
    assert all(value not in logs.getvalue() for value in (CARD["card_number"], "4111 1111 1111 1111", "07/29", "07 / 29", CARD["cvc"]))
    assert "Runtime.evaluate" not in logs.getvalue(), "DEBUG output included a CDP wire payload"
    print("DEBUG logging contained no payment values or CDP wire payloads.")


if __name__ == "__main__":
    main(sys.argv[1])
