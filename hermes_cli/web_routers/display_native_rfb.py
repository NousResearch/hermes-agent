"""RFB compatibility on the existing authenticated display WebSocket; no VNC listener."""
from __future__ import annotations

import asyncio
import logging
import struct

from fastapi import WebSocketDisconnect

from bots.desktop.native_rfb_protocol import Encoder, MAX_BUFFER, MAX_CLIPBOARD, PixelFormat, VERSION, server_init


class RfbConnection:
    def __init__(self, ws, info):
        from bots.desktop.native_rfb import RfbDesktop
        self.ws, self.info = ws, info
        self.desktop = RfbDesktop(info['viewer_id'])
        # noVNC's Mac/iOS browser keyboard maps Command to Alt_L and Option to
        # Mode_switch/ISO_Level3_Shift. Native VNC clients keep ordinary keysyms.
        user_agent = ws.headers.get('user-agent', '')
        self.desktop.mac_browser_keyboard = 'Mozilla/' in user_agent and any(
            device in user_agent for device in ('Macintosh', 'iPhone', 'iPad'))
        self.encoder = Encoder()
        self.buffer = bytearray()
        self.clean_close = False
        self.last_update = 0.0
        self.phase = "version"
        self.frames_sent = 0
        self.last_message = None

    async def scoped(self, call, *args):
        from tui_gateway.server import _session_profile_runtime_scope  # ty: ignore[missing-module-member]  # rebound onto server.py globals
        def run():
            with _session_profile_runtime_scope({'profile_home': self.info['hermes_home']}):
                return call(*args)
        task = asyncio.create_task(asyncio.to_thread(run))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            # to_thread cannot be cancelled: finish it before closing its native backend.
            await task
            raise

    def authorized(self):
        from hermes_cli.web_routers.display import _signed_out
        if _signed_out(self.ws, self.info):
            raise WebSocketDisconnect(code=4401, reason='Signed out')

    async def read(self, length):
        self.authorized()
        while len(self.buffer) < length:
            event = await asyncio.wait_for(self.ws.receive(), timeout=60)
            if event['type'] == 'websocket.disconnect':
                self.clean_close = event.get('code') in (1000, 1001)
                raise WebSocketDisconnect(code=event.get('code', 1006))
            self.authorized()
            data = event.get('bytes')
            if data is None or len(self.buffer) + len(data) > MAX_BUFFER:
                raise ValueError('RFB requires bounded binary messages')
            self.buffer.extend(data)
        data = bytes(self.buffer[:length])
        del self.buffer[:length]
        return data

    async def send(self, data):
        self.authorized()
        # Match the Linux relay: RFB is a byte stream, not one WebSocket message per image.
        # Native URLSession clients may reject a multi-megabyte raw framebuffer message.
        for offset in range(0, len(data), 64 * 1024):
            self.authorized()
            await self.ws.send_bytes(data[offset:offset + 64 * 1024])

    async def handshake(self):
        await self.send(VERSION)
        version = await self.read(12)
        self.phase = 'security'
        if version not in (b'RFB 003.003\n', b'RFB 003.007\n', VERSION):
            raise ValueError('Unsupported RFB version')
        if version == b'RFB 003.003\n':
            await self.send(struct.pack('>I', 1))
        else:
            await self.send(b'\x01\x01')
            if await self.read(1) != b'\x01':
                raise ValueError('Unsupported RFB security selection')
            if version == VERSION:
                await self.send(b'\x00\x00\x00\x00')
        self.phase = 'client-init'
        await self.read(1)  # Always shared; ClientInit cannot evict other viewers.
        await self.send(server_init())
        self.phase = "messages"

    async def pixel_format(self):
        data = await self.read(19)
        self.encoder.format = PixelFormat.parse(data[3:])

    async def encodings(self):
        data = await self.read(3)
        count = int.from_bytes(data[1:], 'big')
        if count > 1024:
            raise ValueError('Too many RFB encodings')
        self.encoder.encodings = set(struct.unpack(f'>{count}i', await self.read(count * 4)))

    async def update(self):
        data = await self.read(9)
        region = struct.unpack('>4H', data[1:])
        loop = asyncio.get_running_loop()
        delay = max(0, self.last_update + .15 - loop.time())
        if delay:
            await asyncio.sleep(delay)
        image, epoch = await self.scoped(self.desktop.frame)
        payload = await self.scoped(self.encoder.update, image, region)
        if not await self.scoped(self.desktop.may_publish, epoch):
            payload = b'\x00\x00\x00\x00'
        await self.send(payload)
        self.last_update = loop.time()
        self.frames_sent += 1

    async def input(self, call, *args):
        try:
            await self.scoped(call, *args)
        except (ValueError, RuntimeError):
            # Standard RFB has no action-error message. Bell acknowledges refusal; never replay
            # an uncertain OS action or silently fall back to another app/input target.
            await self.send(b'\x02')

    async def key(self):
        data = await self.read(7)
        await self.input(self.desktop.key, bool(data[0]), int.from_bytes(data[3:], 'big'))

    async def pointer(self):
        data = await self.read(5)
        await self.input(self.desktop.pointer, data[0], *struct.unpack('>HH', data[1:]))

    async def clipboard(self):
        data = await self.read(7)
        length = int.from_bytes(data[3:], 'big', signed=True)
        if not 0 <= length <= MAX_CLIPBOARD:
            raise ValueError('Unsupported or oversized RFB clipboard')
        await self.input(self.desktop.paste, await self.read(length))

    async def run(self):
        await self.handshake()
        handlers = {0:self.pixel_format, 2:self.encodings, 3:self.update,
                    4:self.key, 5:self.pointer, 6:self.clipboard}
        while True:
            kind = (await self.read(1))[0]
            self.last_message = kind
            handler = handlers.get(kind)
            if handler is None:
                raise ValueError('Unsupported RFB message')
            await handler()

    async def watch_lease(self):
        from hermes_cli.web_routers.display import _should_evict
        held = {'ever': False}
        while True:
            self.authorized()
            current = await self.scoped(self.desktop._lease)
            if _should_evict(held, current, self.info['viewer_id']):
                raise WebSocketDisconnect(code=4000, reason='control-taken')
            await asyncio.sleep(.25)


async def bridge_native_rfb(ws, info):
    from bots.desktop import lease
    from hermes_cli.web_routers.display_native import claim_viewer, release_viewer
    # Each connection pins a Cua driver session: count it against the same per-profile budget.
    if not claim_viewer(info['hermes_home']):
        await ws.close(code=1013, reason='Too many screen viewers for this bot; close one and retry')
        return
    try:
        await _bridge_native_rfb(ws, info, lease)
    finally:
        release_viewer(info['hermes_home'])


async def _bridge_native_rfb(ws, info, lease):
    connection = RfbConnection(ws, info)
    tasks = [asyncio.create_task(connection.run()), asyncio.create_task(connection.watch_lease())]
    code, reason = 1000, ''
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    except WebSocketDisconnect as exc:
        if connection.frames_sent <= 1:
            logging.getLogger(__name__).warning(
                "Native RFB closed early: phase=%s message=%s code=%s encodings=%s frames=%s",
                connection.phase, connection.last_message, exc.code, sorted(connection.encoder.encodings), connection.frames_sent)
        code, reason = exc.code, exc.reason
    except (ValueError, TimeoutError) as exc:
        logging.getLogger(__name__).warning(
            'Native RFB rejected: phase=%s message=%s frames=%s cause=%s',
            connection.phase, connection.last_message, connection.frames_sent, str(exc) or type(exc).__name__)
        code, reason = 1003, 'Invalid or timed out RFB session'
    except Exception:
        logging.getLogger(__name__).exception('Native RFB session failed')
        code, reason = 1011, 'Native Mac screen unavailable'
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await connection.scoped(connection.desktop.close)
        if connection.clean_close and lease.viewer_may_send_input(info['viewer_id'], profile_key=info['hermes_home']):
            lease.release(info['viewer_id'], profile_key=info['hermes_home'])
        if not connection.clean_close and code != 1006:
            await ws.close(code=code, reason=reason)
