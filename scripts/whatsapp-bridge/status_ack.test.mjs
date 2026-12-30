/**
 * #162565: a contact's Status post must be acked exactly once and go no further.
 *
 * While that ack is outstanding WhatsApp holds back the rest of the inbound queue. Baileys 7.2.0 and later also
 * decrypt the post and upsert it like a chat message, so bridge.js has to tell the socket to ignore it.
 * Runs bridge.js on the real Baileys socket against a local WebSocket server and decodes what goes on the wire.
 */

import { strict as assert } from 'node:assert';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { WebSocketServer } from 'ws';
import { decodeBinaryNode, NOISE_WA_HEADER } from '@whiskeysockets/baileys';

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

test('a Status post is acked once and never queued for the agent', async () => {
  const dir = mkdtempSync(path.join(tmpdir(), 'wa-status-ack-'));
  const bridge = new URL('./bridge.js', import.meta.url);
  const baileys = import.meta.resolve('@whiskeysockets/baileys');
  const server = new WebSocketServer({ host: '127.0.0.1', port: 0 });
  await once(server, 'listening');
  const received = [];
  server.on('connection', ws => ws.on('message', data => received.push(Buffer.from(data))));
  const freePort = createServer().listen(0, '127.0.0.1');
  await once(freePort, 'listening');
  const { port } = freePort.address();
  await new Promise(resolve => freePort.close(resolve));

  // Only the server address, the login and the two inbound stanzas are ours; every socket option is bridge.js's own.
  writeFileSync(path.join(dir, 'socket.mjs'), `
    import * as baileys from ${JSON.stringify(baileys)};
    export * from ${JSON.stringify(baileys)};
    const version = async () => ({ version: [2, 3000, 1] });
    export { version as fetchLatestBaileysVersion, version as fetchLatestWaWebVersion };
    const stanza = (tag, id, from, text) => ({ tag, attrs: { id, from, type: 'text', t: '1764700000', participant: '77770002222@lid' },
      content: [{ tag: 'plaintext', attrs: {}, content: baileys.proto.Message.encode({ conversation: text }).finish() }] });
    export function makeWASocket(options) {
      options.auth.creds.me = { id: '15550001111:1@s.whatsapp.net', lid: '99990001111:1@lid' };
      const sock = baileys.makeWASocket({ ...options, waWebSocketUrl: 'ws://127.0.0.1:${server.address().port}' });
      sock.ws.on('open', () => {
        sock.ev.flush(); // Baileys buffers events until the login this server never completes
        sock.ws.emit('CB:status', stanza('status', 'STATUS1', 'status@broadcast', 'my story'));
        sock.ws.emit('CB:message', stanza('message', 'GROUP1', '120363000000000000@g.us', 'hello'));
      });
      return sock;
    }
  `);
  writeFileSync(path.join(dir, 'loader.mjs'), `
    export async function resolve(specifier, context, next) {
      if (specifier === '@whiskeysockets/baileys' && context.parentURL === ${JSON.stringify(bridge.href)}) {
        return { url: ${JSON.stringify(pathToFileURL(path.join(dir, 'socket.mjs')).href)}, shortCircuit: true };
      }
      return next(specifier, context);
    }
  `);
  const child = spawn(process.execPath, ['--no-warnings', '--experimental-loader', pathToFileURL(path.join(dir, 'loader.mjs')).href,
    fileURLToPath(bridge), '--session', path.join(dir, 'session'), '--port', String(port), '--mode', 'bot'], {
    windowsHide: true,
    env: { PATH: process.env.PATH, SystemRoot: process.env.SystemRoot, TEMP: dir, TMP: dir, HERMES_HOME: dir,
      HERMES_WHATSAPP_BRIDGE_TOKEN: 'token', WHATSAPP_ALLOWED_USERS: '*', WHATSAPP_GROUP_POLICY: 'open' },
  });
  let output = '';
  child.stdout.setEncoding('utf8').on('data', chunk => { output += chunk; });
  child.stderr.setEncoding('utf8').on('data', chunk => { output += chunk; });
  try {
    // The group message is handled after the post, so once it is queued the post would be too.
    const queued = [];
    for (let attempt = 0; attempt < 100 && !queued.includes('hello'); attempt += 1) {
      await new Promise(resolve => setTimeout(resolve, 100));
      const poll = await fetch(`http://127.0.0.1:${port}/messages`, { headers: { authorization: 'Bearer token' } }).catch(() => null);
      if (poll) queued.push(...(await poll.json()).filter(event => event.messageId).map(event => event.body));
    }
    assert.deepEqual(queued, ['hello'], output);
    const acks = (await decodeFrames(Buffer.concat(received))).filter(node => node.tag === 'ack' && node.attrs.class === 'status');
    assert.deepEqual(acks.map(node => node.attrs), [
      { id: 'STATUS1', to: 'status@broadcast', class: 'status', type: 'text', participant: '77770002222@lid' },
    ]);
  } finally {
    const exited = once(child, 'exit');
    child.kill();
    await exited;
    server.close();
    rmSync(dir, { recursive: true, force: true });
  }
});
