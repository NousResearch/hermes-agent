"""Bounded RFB 3.x wire shapes and encoders (RFC 6143, Tight JPEG extension)."""
from __future__ import annotations

import io
import struct
import zlib
from dataclasses import dataclass

VERSION = b'RFB 003.008\n'
GEOMETRY = (1600, 900)
MAX_BUFFER = 1024 * 1024
MAX_CLIPBOARD = 16384


@dataclass(frozen=True)
class PixelFormat:
    bpp: int = 32
    depth: int = 24
    big: int = 0
    true: int = 1
    red: int = 255
    green: int = 255
    blue: int = 255
    rs: int = 16
    gs: int = 8
    bs: int = 0

    def wire(self):
        return struct.pack('>4B3H3B3x', self.bpp, self.depth, self.big, self.true,
                           self.red, self.green, self.blue, self.rs, self.gs, self.bs)

    @classmethod
    def parse(cls, data):
        value = cls(*struct.unpack('>4B3H3B3x', data))
        if value.bpp not in (8, 16, 32) or not 0 < value.depth <= value.bpp or value.big not in (0, 1) or value.true != 1:
            raise ValueError('RFB requires a true-colour 8/16/32-bit pixel format')
        mask = 0
        for maximum, shift in ((value.red, value.rs), (value.green, value.gs), (value.blue, value.bs)):
            if maximum <= 0 or maximum & (maximum + 1) or maximum.bit_length() + shift > value.bpp:
                raise ValueError('Invalid RFB colour range')
            bits = maximum << shift
            if mask & bits:
                raise ValueError('Overlapping RFB colour channels')
            mask |= bits
        return value

    def pixels(self, bitmap):
        if self.bpp == 32 and (self.red, self.green, self.blue, self.rs, self.gs, self.bs) == (255, 255, 255, 16, 8, 0):
            return bitmap.tobytes('raw', 'XRGB' if self.big else 'BGRX')
        size, order = self.bpp // 8, 'big' if self.big else 'little'
        return b''.join(((r * self.red // 255 << self.rs) | (g * self.green // 255 << self.gs) |
                         (b * self.blue // 255 << self.bs)).to_bytes(size, order)
                        for r, g, b in bitmap.getdata())


def server_init():
    name = b'Hermes - macOS main desktop'
    return struct.pack('>HH', *GEOMETRY) + PixelFormat().wire() + struct.pack('>I', len(name)) + name


def compact_length(length):
    if not 0 <= length < 4194304:
        raise ValueError('Tight image too large')
    data = bytearray([length & 127])
    if length > 127:
        data[0] |= 128
        data.append((length >> 7) & 127)
    if length > 16383:
        data[1] |= 128
        data.append(length >> 14)
    return bytes(data)


CURSOR_PSEUDO_ENCODING = -239
_CROSSHAIR_SIZE, _CROSSHAIR_HOT = 15, 7


def crosshair_cursor(pixel_format):
    """A small crosshair for the RFB Cursor pseudo-encoding (RFC 6143 7.8.1).

    noVNC hides the local pointer over the canvas until the server supplies a cursor; a native
    Mac frame never carries one, so without this the person taking over cannot see where they aim.
    Returns (pixels, bitmask) in the client's pixel format; the hotspot is the centre.
    """
    from PIL import Image, ImageDraw
    size, hot = _CROSSHAIR_SIZE, _CROSSHAIR_HOT
    image = Image.new('RGB', (size, size), 'black')
    mask = Image.new('1', (size, size), 0)
    paint, keep = ImageDraw.Draw(image), ImageDraw.Draw(mask)
    for width, colour in ((3, 'white'), (1, 'black')):
        paint.line((hot, 0, hot, size - 1), fill=colour, width=width)
        paint.line((0, hot, size - 1, hot), fill=colour, width=width)
    keep.line((hot, 0, hot, size - 1), fill=1, width=3)
    keep.line((0, hot, size - 1, hot), fill=1, width=3)
    row = (size + 7) // 8
    bits = bytearray(row * size)
    for y in range(size):
        for x in range(size):
            if mask.getpixel((x, y)):
                bits[y * row + x // 8] |= 0x80 >> (x % 8)
    return pixel_format.pixels(image), bytes(bits)


class Encoder:
    def __init__(self):
        self.format = PixelFormat()
        self.encodings = set()
        self.zlib = zlib.compressobj(level=3)
        self.cursor_sent = False

    def _cursor_rect(self):
        """One Cursor pseudo-rectangle, sent once per connection when the client supports it."""
        if self.cursor_sent or CURSOR_PSEUDO_ENCODING not in self.encodings:
            return b''
        self.cursor_sent = True
        pixels, bitmask = crosshair_cursor(self.format)
        size, hot = _CROSSHAIR_SIZE, _CROSSHAIR_HOT
        return struct.pack('>4Hi', hot, hot, size, size, CURSOR_PSEUDO_ENCODING) + pixels + bitmask

    def update(self, image, region):
        x, y, width, height = region
        width, height = min(width, image.width - x), min(height, image.height - y)
        if x >= image.width or y >= image.height or width <= 0 or height <= 0:
            return b'\x00\x00\x00\x00'
        bitmap = image.crop((x, y, x + width, y + height)).convert('RGB')
        if 7 in self.encodings and self.format.depth == 24 and (self.format.red, self.format.green, self.format.blue) == (255, 255, 255):
            buf = io.BytesIO()
            bitmap.save(buf, format='JPEG', quality=85)
            jpeg = buf.getvalue()
            encoding, payload = 7, b'\x90' + compact_length(len(jpeg)) + jpeg
        else:
            payload = self.format.pixels(bitmap)
            encoding = 0
            if 6 in self.encodings:
                compressed = self.zlib.compress(payload) + self.zlib.flush(zlib.Z_SYNC_FLUSH)
                encoding, payload = 6, struct.pack('>I', len(compressed)) + compressed
        cursor = self._cursor_rect()
        count = 2 if cursor else 1
        return b'\x00\x00' + struct.pack('>H', count) + cursor + struct.pack('>4Hi', x, y, width, height, encoding) + payload
