"""Test an MCP draft in Connections, edit during the handshake, then retry the edited draft."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def run(leg):
    started, release, answered = threading.Event(), threading.Event(), threading.Event()

    class ProtectedEndpoint(BaseHTTPRequestHandler):
        def do_POST(self):
            started.set()
            release.wait(15)
            self.send_error(401)
            answered.set()

        def do_GET(self):
            self.send_error(401)

    leg.goto("/connections")
    leg.dismiss_first_run()
    if leg.eval('!!document.querySelector("[data-slot=add-server-form]")'):
        leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    leg.wait_for('!!document.querySelector(".conn-add-btn:not(:disabled)")')
    leg.click(selector=".conn-add-btn")
    with ThreadingHTTPServer(("127.0.0.1", 0), ProtectedEndpoint) as http:
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{http.server_port}/mcp"
            leg.click(selector="[data-slot=add-server-form] textarea")
            leg.cdp("Input.insertText", text=json.dumps({"mcpServers": {"reports": {"url": url}}}))
            leg.click("Test connection")
            assert started.wait(10), "draft did not reach the endpoint"
            leg.click(selector="[data-slot=add-server-form] input")
            leg.cdp("Input.insertText", text="edited")
            assert not answered.is_set(), "probe finished before the edit"
            release.set()
            assert answered.wait(5)
            leg.hold(2)
            status = "[role=dialog] [role=status]"
            assert not leg.dom_text(status), "the old probe overwrote the edited draft"
            leg.record("stale_ignored", True)
            leg.click("Test connection")
            leg.wait_text("Needs authentication", 10)
            leg.record("retry", leg.dom_text(status))
            leg.shot("authentication")
        finally:
            release.set()
            http.shutdown()
            thread.join()
