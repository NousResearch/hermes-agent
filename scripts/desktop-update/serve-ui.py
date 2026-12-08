"""Loopback shim server for the desktop update hand-off.

GET routes: / serves ui.html, /progress serves the status file the
orchestrator script writes ({"status": "running"|"done"|"error", ...}), and
/updating.webm, /updating.mp4, /updating-poster.jpg serve an optional looping
clip from the plugin `updater-video` directory posix.sh found (argv[5]; see
find_update_video). Decoration only: no directory, or a file that fails the
checks, is a 404 and the page keeps today's card.
Exists because a file:// page cannot receive events from a detached
process. Prints the chosen ephemeral port on stdout, serves until killed.

`elapsed_seconds` is stamped per request, not read from the status file:
stages are minutes apart, so a value frozen at the last publish would sit
still through the longest waits -- exactly the stall the page exists to
disprove. Windows' in-process listener computes it the same way.
"""

import http.server
import json
import os
import socketserver
import stat
import sys
import threading
import time

html_path, status_path = sys.argv[1], sys.argv[2]
started_at = float(sys.argv[3]) if len(sys.argv) > 3 else time.time()
owner_pid = int(sys.argv[4]) if len(sys.argv) > 4 else 0
with open(html_path, "rb") as f:
    HTML = f.read()
MEDIA_DIR = os.path.realpath(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] else ""
MEDIA_MAX_BYTES = 4 * 1024 * 1024  # posix.sh's UPDATE_VIDEO_MAX_BYTES
MEDIA_CHUNK = 512 * 1024  # a range reply never outgrows the socket buffers
MEDIA = {
    "/updating.webm": ("loop.webm", "video/webm"),
    "/updating.mp4": ("loop.mp4", "video/mp4"),
    "/updating-poster.jpg": ("poster.jpg", "image/jpeg"),
}


def media_bytes(name):
    """The clip file's bytes, or None unless it is a regular, non-symlinked
    file of bounded size directly inside MEDIA_DIR (re-checked per request:
    the plugin can change between posix.sh's look and the browser's)."""
    if not MEDIA_DIR:
        return None
    path = os.path.join(MEDIA_DIR, name)
    try:
        st = os.lstat(path)
        if not stat.S_ISREG(st.st_mode) or not 0 < st.st_size <= MEDIA_MAX_BYTES:
            return None
        if os.path.dirname(os.path.realpath(path)) != MEDIA_DIR:
            return None
        with open(path, "rb") as f:
            return f.read(MEDIA_MAX_BYTES + 1)[:MEDIA_MAX_BYTES]
    except OSError:
        return None


def exit_with_owner():
    """Never outlive the hand-off: it ignores TERM/HUP, so a killed orchestrator
    used to leave this server running on the old venv's python forever."""
    while True:
        time.sleep(2)
        try:
            os.kill(owner_pid, 0)  # windows-footgun: ok — posix.sh-only helper (Windows has its own listener)
        except ProcessLookupError:
            os._exit(0)
        except OSError:
            pass


def byte_range(header, size):
    """(start, end) of a single `bytes=a-b` request, else None (serve it whole).

    Chromium asks for ranges so a looping <video> can seek back to 0; an
    open-ended one is answered in MEDIA_CHUNK pieces, which it simply follows
    up, so a browser that stops reading never leaves a write blocked.
    """
    unit, _, spec = (header or "").partition("=")
    first, _, last = spec.partition("-")
    if unit.strip() != "bytes" or "," in spec:
        return None
    try:
        if first == "":  # suffix: the last N bytes
            start, end = max(0, size - int(last)), size - 1
        else:
            start, end = int(first), min(int(last) if last else size - 1, size - 1)
    except ValueError:
        return None
    end = min(end, start + MEDIA_CHUNK - 1)
    return (start, end) if 0 <= start <= end else None


def progress_body():
    try:
        with open(status_path, "rb") as f:
            state = json.loads(f.read())
        if not isinstance(state, dict):
            raise ValueError(state)
    except Exception:
        state = {"status": "running", "message": ""}
    state["elapsed_seconds"] = max(0, int(time.time() - started_at))

    return json.dumps(state).encode("utf-8")


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if self.path.startswith("/progress"):
            body = progress_body()
            ctype = "application/json; charset=utf-8"
        elif self.path == "/":
            body, ctype = HTML, "text/html; charset=utf-8"
        elif self.path in MEDIA:
            name, ctype = MEDIA[self.path]
            body = media_bytes(name)
            if body is None:
                self.send_response(404)
                self.end_headers()
                return
        else:
            self.send_response(404)
            self.end_headers()
            return
        window = byte_range(self.headers.get("Range"), len(body)) if self.path in MEDIA else None
        if window:
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {window[0]}-{window[1]}/{len(body)}")
            body = body[window[0] : window[1] + 1]
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if self.path in MEDIA:
            self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "private, max-age=3600" if self.path in MEDIA else "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the browser cancels media reads it no longer needs


class Server(socketserver.ThreadingTCPServer):
    daemon_threads = True  # a stalled media read must not hold up /progress


with Server(("127.0.0.1", 0), Handler) as srv:
    if owner_pid > 0:
        threading.Thread(target=exit_with_owner, daemon=True).start()
    print(srv.server_address[1], flush=True)
    srv.serve_forever()
