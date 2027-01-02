/**
 * #162565: a top-level <status> stanza must be acked exactly once, with Baileys' own ack shape.
 *
 * Runs the real Baileys socket against a local WebSocket server, feeds the stanza through the
 * socket's `CB:status` dispatch (the event Baileys emits for a decoded <status> node) and decodes
 * what the socket actually writes back on the wire.
 */

import { strict as assert } from 'node:assert';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { once } from 'node:events';
import { WebSocketServer } from 'ws';
import pino from 'pino';
import { makeWASocket, useMultiFileAuthState, decodeBinaryNode, NOISE_WA_HEADER } from '@whiskeysockets/baileys';

import { installStatusAck } from './status_ack.js';

const STATUS_NODE = {
  tag: 'status',
  attrs: { id: '3EB0STATUS1', from: '15550002222@s.whatsapp.net', type: 'media', t: '1764700000', participant: '15550002222@s.whatsapp.net' },
  content: [{ tag: 'enc', attrs: { v: '2', type: 'skmsg' }, content: Buffer.from([1, 2, 3]) }],
};

// Split the client's byte stream into frames (intro header, then 3-byte big-endian lengths) and keep the binary nodes.
function decodeFrames(bytes) {
  const nodes = [];
  let offset = NOISE_WA_HEADER.length;
  while (offset + 3 <= bytes.length) {
    const size = (bytes[offset] << 16) | (bytes[offset + 1] << 8) | bytes[offset + 2];
    const frame = bytes.subarray(offset + 3, offset + 3 + size);
    offset += 3 + size;
    nodes.push(decodeBinaryNode(frame).catch(() => null));
  }
  return Promise.all(nodes).then(list => list.filter(Boolean));
}

async function withSocket(fn) {
  const dir = mkdtempSync(path.join(tmpdir(), 'wa-status-ack-'));
  const server = new WebSocketServer({ host: '127.0.0.1', port: 0 });
  await once(server, 'listening');
  const received = [];
  server.on('connection', ws => ws.on('message', data => received.push(Buffer.from(data))));
  const { state } = await useMultiFileAuthState(dir);
  state.creds.me = { id: '15550001111:1@s.whatsapp.net', lid: '99990001111:1@lid' };
  const sock = makeWASocket({
    auth: state,
    logger: pino({ level: 'silent' }),
    version: [2, 3000, 1],
    connectTimeoutMs: 1000, // the local server never answers the noise handshake; let that wait end fast
    waWebSocketUrl: `ws://127.0.0.1:${server.address().port}`,
  });
  try {
    await once(sock.ws, 'open');
    await fn(sock, async () => decodeFrames(Buffer.concat(received)));
  } finally {
    sock.end(undefined);
    server.close();
    rmSync(dir, { recursive: true, force: true });
  }
}

const waitFor = async (predicate) => {
  for (let i = 0; i < 200 && !(await predicate()); i += 1) await new Promise(resolve => setImmediate(resolve));
};

// Installed twice (a reconnect reusing the socket, or a Baileys that already handles CB:status): one ack, Baileys' shape.
await withSocket(async (sock, wireNodes) => {
  installStatusAck(sock);
  installStatusAck(sock);
  sock.ws.emit('CB:status', STATUS_NODE);
  const acks = async () => (await wireNodes()).filter(node => node.tag === 'ack');
  await waitFor(async () => (await acks()).length > 0);
  const sent = await acks();
  assert.equal(sent.length, 1, 'exactly one ack per <status> stanza');
  assert.deepEqual(sent[0].attrs, {
    id: '3EB0STATUS1', to: '15550002222@s.whatsapp.net', class: 'status', type: 'media', participant: '15550002222@s.whatsapp.net',
  });
});

// A send that fails (socket gone) is logged, never an unhandled rejection that would kill the bridge.
await withSocket(async (sock) => {
  const logs = [];
  installStatusAck(sock, { log: line => logs.push(line) });
  await sock.ws.close();
  sock.ws.emit('CB:status', STATUS_NODE);
  await waitFor(() => logs.length > 0);
  assert.match(logs[0], /failed to ack <status> stanza 3EB0STATUS1/);
});
