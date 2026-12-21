"""Continuous window capture for a rig scenario, on its own CDP socket.

The scenario's steps keep the leg's socket busy, so a recorder sharing it would only grab a frame
between steps. A second connection to the same page target captures at wall-clock pace instead.
Frames land in ``<run>/shots/<leg>-<name>/<epoch>.jpg``; ``publish`` or ffmpeg turn them into a video.
"""

import base64
import json
import threading
import time

from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect


class Recorder:
    def __init__(self, leg, name: str = "video", fps: float = 6.0):
        host, port = leg._ws.remote_address[:2]
        self._ws = connect(f"ws://{host}:{port}{leg._ws.request.path}", max_size=128 * 1024 * 1024)
        self.dir = leg.out_dir / f"{leg.name}-{name}"
        self.dir.mkdir(exist_ok=True)
        self.frames = 0
        self._gap = 1.0 / fps
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        n = 0
        while not self._stop.is_set():
            started = time.time()
            n += 1
            try:
                self._ws.send(json.dumps({"id": n, "method": "Page.captureScreenshot",
                                          "params": {"format": "jpeg", "quality": 80}}))
                while True:
                    msg = json.loads(self._ws.recv(timeout=30))
                    if msg.get("id") == n:
                        break
            except (ConnectionClosed, OSError, TimeoutError):  # the page went away mid-capture: stop quietly
                return
            data = msg.get("result", {}).get("data")
            if data:
                (self.dir / f"{time.time():.3f}.jpg").write_bytes(base64.b64decode(data))
                self.frames += 1
            time.sleep(max(0.0, self._gap - (time.time() - started)))

    def stop(self) -> int:
        self._stop.set()
        self._thread.join(timeout=40)
        self._ws.close()
        return self.frames
