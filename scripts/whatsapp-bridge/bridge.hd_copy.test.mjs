import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { pathToFileURL, fileURLToPath } from 'node:url';
import { test } from 'node:test';

// WhatsApp sends an HD photo twice: a normal copy, then the HD copy naming it as parent.
// Message ids are only unique within a chat, so the same id in another chat is another photo.
test('bridge.js delivers an HD photo once, and the HD copy when the normal copy failed', async () => {
  const dir = mkdtempSync(path.join(tmpdir(), 'hermes-hd-copy-'));
  const bridge = new URL('./bridge.js', import.meta.url);
  const baileys = JSON.stringify(import.meta.resolve('@whiskeysockets/baileys'));
  const stub = path.join(dir, 'socket.mjs');
  const loader = path.join(dir, 'loader.mjs');
  let child;
  try {
    // Baileys stubbed as in bridge.auth.test.mjs. Each normal copy is still downloading when its HD copy
    // arrives; the plain message at the end of the last batch marks the point where all were handled.
    writeFileSync(stub, `
      export * from ${baileys};
      import { initAuthCreds } from ${baileys};
      import { EventEmitter } from 'node:events';
      export async function useMultiFileAuthState() { return { state: { creds: initAuthCreds() }, saveCreds() {} }; }
      export async function fetchLatestBaileysVersion() { return { version: [2, 3000, 1] }; }
      export async function fetchLatestWaWebVersion() { return { version: [2, 3000, 1] }; }
      const settle = {};
      export function downloadMediaMessage(msg) {
        const { id } = msg.key;
        if (id.endsWith('-hd')) return Promise.resolve(Buffer.from('hd'));
        return new Promise((resolve, reject) => { settle[id] = { resolve, reject }; });
      }
      export function makeWASocket({ auth }) {
        const socket = { ev: new EventEmitter(), ws: new EventEmitter(), authState: auth, user: { id: '1:1@s.whatsapp.net' } };
        const upsert = (...messages) => socket.ev.emit('messages.upsert', { type: 'notify',
          messages: messages.map(([id, message, remoteJid = '2@lid']) => ({ key: { id, remoteJid, fromMe: false }, message })) });
        const photo = { imageMessage: { mimetype: 'image/jpeg' } };
        const hdCopy = (parent) => [parent + '-hd', { associatedChildMessage: { message: photo },
          messageContextInfo: { messageAssociation: { associationType: 10, parentMessageKey: { id: parent } } } }];
        setImmediate(() => {
          upsert(['ok', photo]);
          upsert(['broken', photo]);
          upsert(hdCopy('ok'), hdCopy('broken'), [...hdCopy('ok'), '3@lid'], ['last', { conversation: 'done' }]);
          setImmediate(() => { settle.ok.resolve(Buffer.from('sd')); settle.broken.reject(new Error('gone')); });
        });
        return socket;
      }
    `);
    writeFileSync(loader, `
      export async function resolve(specifier, context, next) {
        if (specifier === '@whiskeysockets/baileys' && context.parentURL === ${JSON.stringify(bridge.href)}) {
          return { url: ${JSON.stringify(pathToFileURL(stub).href)}, shortCircuit: true };
        }
        return next(specifier, context);
      }
    `);
    child = spawn(process.execPath, ['--no-warnings', '--experimental-loader', pathToFileURL(loader).href,
      fileURLToPath(bridge), '--session', path.join(dir, 'session'), '--port', '0', '--mode', 'bot'], {
      windowsHide: true,
      env: { PATH: process.env.PATH, SystemRoot: process.env.SystemRoot, TEMP: dir, TMP: dir, HOME: dir, HERMES_HOME: dir,
        HERMES_IMAGE_CACHE_DIR: dir, HERMES_WHATSAPP_BRIDGE_TOKEN: 't', WHATSAPP_ALLOWED_USERS: '*', WHATSAPP_DEBUG: '1',
        WHATSAPP_SEND_READ_RECEIPTS: 'false' },
    });
    // Debug lines report what was queued, in order, without polling the HTTP queue.
    let output = '';
    const lines = await new Promise((resolve, reject) => {
      const onData = chunk => {
        output += chunk;
        const events = output.split('\n').filter(line => line.startsWith('{') && line.endsWith('}')).map(line => JSON.parse(line));
        const done = events.filter(event => event.stage === 'queued' || event.stage === 'ignored');
        if (done.some(event => event.stage === 'queued' && event.mediaType === '')) resolve(done);
      };
      child.stdout.setEncoding('utf8').on('data', onData);
      child.stderr.setEncoding('utf8').on('data', chunk => { output += chunk; });
      child.once('exit', () => reject(new Error(output)));
      setTimeout(() => reject(new Error(output)), 30_000).unref();
    });
    assert.deepEqual(lines.map(event => event.reason || event.mediaType || 'text').sort(),
      ['hd_copy_of_delivered_media', 'image', 'image', 'image', 'image', 'text'], output);
  } finally {
    if (child && child.exitCode === null) {
      const exited = new Promise(resolve => child.once('exit', resolve));
      child.kill();
      await exited;
    }
    assert.equal(path.dirname(dir), tmpdir());
    rmSync(dir, { recursive: true, force: true });
  }
});
