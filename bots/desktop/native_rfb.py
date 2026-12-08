"""Native Mac frames/input behind RFB; no OS input state survives a message or lease."""
from __future__ import annotations

import base64
import io
import logging
import time

from PIL import Image, ImageDraw, ImageOps

from bots.desktop import lease, native, native_hid, runtime
from bots.desktop.native_rfb_protocol import GEOMETRY
from hermes_cli import config as hermes_config
from tools.computer_use import cua_background

logger = logging.getLogger(__name__)

_MODIFIERS = {0xffe1: 'shift', 0xffe2: 'shift', 0xffe3: 'ctrl', 0xffe4: 'ctrl',
              0xffe7: 'cmd', 0xffe8: 'cmd', 0xffe9: 'alt', 0xffea: 'alt', 0xffeb: 'cmd', 0xffec: 'cmd', 0xff7e: 'alt', 0xfe03: 'alt'}
_KEYS = {0xff08: 'backspace', 0xff09: 'tab', 0xff0d: 'return', 0xff1b: 'escape',
         0xffff: 'delete', 0xff50: 'home', 0xff51: 'left', 0xff52: 'up', 0xff53: 'right',
         0xff54: 'down', 0xff55: 'pageup', 0xff56: 'pagedown', 0xff57: 'end', 0xff63: 'insert',
         **{0xffbe + n: f'f{n+1}' for n in range(12)}}


def real_pointer_enabled() -> bool:
    """bot_desktop.native_pointer: 'real' (default) drives the Mac's own pointer while a person holds
    control; 'events' keeps per-click synthetic delivery. computer_use.background_only forbids
    touching the physical desktop, so it disables the real pointer on every viewer path."""
    if cua_background.background_only():
        return False
    try:
        value = (hermes_config.load_config_readonly().get('bot_desktop') or {}).get('native_pointer', 'real')
    except (AttributeError, OSError):
        # A non-mapping bot_desktop section or an unreadable profile home keeps the documented default.
        value = 'real'
    return str(value).lower() != 'events'


def draw_pointer(canvas, cursor, viewport):
    """Composite the Mac's real pointer (normalised 0..1) into the frame; screenshots omit it."""
    if not cursor or viewport is None:
        return
    try:
        cx, cy = float(cursor['x']), float(cursor['y'])
    except (KeyError, TypeError, ValueError):
        return
    if not (0 <= cx <= 1 and 0 <= cy <= 1):
        return
    left, top, width, height = viewport
    x, y, s = left + cx * (width - 1), top + cy * (height - 1), max(1.0, width / 1100)
    arrow = [(0, 0), (0, 17), (4.5, 13), (8, 20), (10.5, 19), (7, 12), (12.5, 12)]
    ImageDraw.Draw(canvas).polygon([(x + px * s, y + py * s) for px, py in arrow], fill='black', outline='white', width=max(1, round(1.5 * s)))


class RfbDesktop:
    def __init__(self, viewer_id):
        self.viewer = native.NativeViewer(viewer_id)
        self.image = None
        self.viewport = None
        self.source_size = None
        self.visible_epoch = None
        self.input_epoch = None
        self.modifiers = set()
        self.mac_browser_keyboard = False
        self.pressed = None
        self.last_click = None
        self.last_activity = 0.0
        self.hid = None  # the Mac's own pointer while a person holds control (native_hid.Pointer)

    def close(self):
        self._release_hid()
        self.viewer.close()

    def _release_hid(self):
        if self.hid is not None:
            try:
                self.hid.reset()
            except Exception:
                # Teardown boundary (lease change, disconnect, close): releasing a held button is best
                # effort and must never stop the viewer from closing or resetting its input state.
                logger.warning('Native screen: could not release the Mac pointer', exc_info=True)
            self.hid = None

    def _lease(self):
        if not native.running() or not native.desktop_mode():
            raise ValueError('Native Mac desktop is no longer running')
        return lease.get()

    def _reset_input(self, epoch):
        self.input_epoch = epoch
        self.modifiers.clear()
        self.pressed = None
        self.last_click = None
        self._release_hid()

    def frame(self):
        if time.monotonic() - self.last_activity >= 60:
            runtime.touch_activity()
            self.last_activity = time.monotonic()
        held = self._lease()
        if held.epoch != self.input_epoch:
            self._reset_input(held.epoch)
        result = self.viewer.dispatch({'type': 'frame'})
        canvas = Image.new('RGB', GEOMETRY)
        self.visible_epoch = None
        if result['type'] != 'frame':
            self.image = None
            self.viewport = None
            ImageDraw.Draw(canvas).text((40, 40), 'Another viewer is in control', fill='white')
            return canvas, held.epoch
        size = (result['width'], result['height'])
        if result.get('data_url'):
            with Image.open(io.BytesIO(base64.b64decode(result['data_url'].split(',', 1)[1]))) as image:
                self.image = image.convert('RGB')
        if self.image is None or self.image.size != size:
            raise ValueError('Native frame unavailable')
        if self.source_size is not None and self.source_size != size:
            self._reset_input(held.epoch)
        self.source_size = size
        scaled = ImageOps.contain(self.image, GEOMETRY)
        x, y = (GEOMETRY[0] - scaled.width) // 2, (GEOMETRY[1] - scaled.height) // 2
        self.viewport = x, y, scaled.width, scaled.height
        canvas.paste(scaled, (x, y))
        draw_pointer(canvas, result.get('cursor'), self.viewport)
        current = lease.get()
        if current.epoch != result['epoch']:
            raise ValueError('Control changed during native capture')
        self.visible_epoch = current.epoch
        return canvas, current.epoch

    def may_publish(self, epoch):
        return self._lease().epoch == epoch

    def _allowed(self):
        held = self._lease()
        if held.epoch != self.input_epoch:
            self._reset_input(held.epoch)
        return held.holder == lease.HUMAN and held.viewer_id == self.viewer.viewer_id and held.epoch == self.visible_epoch

    def _dispatch(self, message):
        # RFB has no frame nonce: bind each input to the last published frame and current lease,
        # then let NativeViewer consume its nonce and recheck desktop geometry before OS delivery.
        if not self._allowed():
            return
        if not self.viewer.frame_id:
            raise ValueError('Refresh the screen before input')
        self.viewer.dispatch({**message, 'frame_id': self.viewer.frame_id})
        # dispatch captures a new nonce, but that image has not been sent to this RFB viewer.
        # Force a complete image on the next frame request rather than reusing an older bitmap.
        self.viewer._preview_digest = None

    def key(self, down, symbol):
        if not self._allowed():
            return
        if symbol in _MODIFIERS:
            if down:
                self.modifiers.add(symbol)
            else:
                self.modifiers.discard(symbol)
            return
        if not down:
            return
        mods = sorted({'cmd' if self.mac_browser_keyboard and key == 0xffe9 else _MODIFIERS[key]
                       for key in self.modifiers})
        key = _KEYS.get(symbol)
        codepoint = symbol & 0xffffff if symbol & 0xff000000 == 0x01000000 else symbol if symbol <= 255 else 0
        if key is None and (32 <= codepoint <= 126 or 160 <= codepoint <= 0x10ffff) and not 0xd800 <= codepoint <= 0xdfff:
            character = chr(codepoint)
            if not mods or set(mods) <= {'shift'}:
                self._dispatch({'type': 'text', 'text': character})
                return
            key = 'space' if character == ' ' else character.lower()
        if key is None:
            raise ValueError('Unsupported RFB key')
        self._dispatch({'type': 'key', 'key': '+'.join([*mods, key])})

    def _hid_pointer(self, mask, point):
        """Drive the Mac's real pointer: it follows the viewer's mouse and clicks/drags anywhere."""
        if self.hid is None:
            if not native_hid.available():
                if not getattr(self, '_hid_warned', False):
                    self._hid_warned = True
                    logger.warning(
                        'Native screen: macOS denied post-event access to this process; '
                        'falling back to per-click delivery (grant Accessibility to its launcher)')
                return False
            self.hid = native_hid.Pointer()
            logger.info('Native screen: driving the real Mac pointer for viewer input')
        at = native_hid.screen_point(point['x'], point['y'])
        wheels = {8: 'up', 16: 'down', 32: 'left', 64: 'right'}
        self.hid.update(mask & 7, at)
        for bit, direction in wheels.items():
            if mask & bit:
                native_hid.scroll(direction)
        if mask & 7 or any(mask & bit for bit in wheels):
            self.viewer._preview_digest = None  # show the result on the next frame
        return True

    def pointer(self, mask, x, y):
        if not self._allowed() or self.viewport is None:
            self.pressed = None
            self._release_hid()
            return
        left, top, width, height = self.viewport
        if not left <= x < left + width or not top <= y < top + height:
            self.pressed = None
            if self.hid is not None and self.hid.mask:
                self.hid.update(0, None)  # left the picture mid-press: release where the pointer is
            return
        point = {'x': (x-left) / max(1, width-1), 'y': (y-top) / max(1, height-1)}
        if real_pointer_enabled() and self._hid_pointer(mask, point):
            return
        wheels = {8: 'up', 16: 'down', 32: 'left', 64: 'right'}
        for bit, direction in wheels.items():
            if mask & bit:
                self._dispatch({'type': 'scroll', 'direction': direction, 'amount': 3, **point})
                return
        button = mask & 7
        if button:
            if button not in (1, 2, 4) or self.modifiers:
                raise ValueError('Modified or combined pointer buttons are unsupported')
            if self.pressed is None:
                self.pressed = (button, x, y)
            return
        pressed, self.pressed = self.pressed, None
        if pressed is None:
            return
        button, start_x, start_y = pressed
        if abs(x-start_x) > 5 or abs(y-start_y) > 5:
            raise ValueError('Desktop drag requires explicit app targeting')
        now = time.monotonic()
        double = bool(self.last_click and self.last_click[0] == button and
                      abs(self.last_click[1]-x) < 5 and abs(self.last_click[2]-y) < 5 and now-self.last_click[3] < .5)
        self.last_click = None if double else (button, x, y, now)
        self._dispatch({'type': 'click', 'button': {1:'left', 2:'middle', 4:'right'}[button], 'double': double, **point})

    def paste(self, data):
        if data:
            self._dispatch({'type': 'text', 'text': data.decode('latin-1')})
