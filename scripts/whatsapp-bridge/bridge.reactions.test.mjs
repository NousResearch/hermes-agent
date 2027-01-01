import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { pathToFileURL, fileURLToPath } from 'node:url';
import { test } from 'node:test';

const freePort = () => new Promise((resolve, reject) => {
  const server = createServer().once('error', reject).listen(0, '127.0.0.1', () => {
    const { port } = server.address();
    server.close(() => resolve(port));
  });
});

const CHAT = '2@s.whatsapp.net';

// Votes are accepted only for polls Hermes sent, which the bridge knows from a bounded list of sent ids.
test('bridge.js keeps its poll, and drops its reaction echoes, after hundreds of status reactions', async () => {
  const dir = mkdtempSync(path.join(tmpdir(), 'hermes-reactions-'));
  const bridge = new URL('./bridge.js', import.meta.url);
  const baileys = JSON.stringify(import.meta.resolve('@whiskeysockets/baileys'));
  const stub = path.join(dir, 'socket.mjs');
  const loader = path.join(dir, 'loader.mjs');
  let child;
  try {
    // Baileys stubbed as in bridge.auth.test.mjs. Each reaction comes back as a fromMe upsert, as WhatsApp
    // does on a linked device; sending the text "vote" makes a contact vote on the poll.
    writeFileSync(stub, `
      export * from ${baileys};
      import { initAuthCreds } from ${baileys};
      import { EventEmitter } from 'node:events';
      export async function useMultiFileAuthState() { return { state: { creds: initAuthCreds() }, saveCreds() {} }; }
      export async function fetchLatestBaileysVersion() { return { version: [2, 3000, 1] }; }
      export async function fetchLatestWaWebVersion() { return { version: [2, 3000, 1] }; }
      export function makeWASocket({ auth }) {
        const socket = {
          ev: new EventEmitter(), ws: new EventEmitter(), authState: auth, user: { id: '1:1@s.whatsapp.net' },
          async sendMessage(remoteJid, payload, options) {
            const key = { id: payload.poll ? 'POLL' : options?.messageId || 'TEXT', remoteJid, fromMe: true };
            if (payload.react) {
              socket.ev.emit('messages.upsert', { type: 'append', messages: [{ key, message: { reactionMessage: payload.react } }] });
            } else if (payload.text?.endsWith('vote')) {
              socket.ev.emit('messages.update', [{ key: { id: 'POLL', remoteJid },
                update: { pollUpdates: [{ vote: { selectedOptions: ['yes'] } }] } }]);
            }
            return { key };
          },
        };
        setImmediate(() => socket.ev.emit('connection.update', { connection: 'open' }));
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
    const port = await freePort();
    child = spawn(process.execPath, ['--no-warnings', '--experimental-loader', pathToFileURL(loader).href,
      fileURLToPath(bridge), '--session', path.join(dir, 'session'), '--port', String(port), '--mode', 'bot'], {
      windowsHide: true,
      env: { PATH: process.env.PATH, SystemRoot: process.env.SystemRoot, TEMP: dir, TMP: dir, HOME: dir, HERMES_HOME: dir,
        HERMES_WHATSAPP_BRIDGE_TOKEN: 't', WHATSAPP_ALLOWED_USERS: '*', WHATSAPP_FORWARD_OWNER_MESSAGES: 'true' },
    });
    let output = '';
    child.stdout.setEncoding('utf8').on('data', chunk => { output += chunk; });
    child.stderr.setEncoding('utf8').on('data', chunk => { output += chunk; });
    const request = async (route, body) => {
      const response = await fetch(`http://127.0.0.1:${port}${route}`, {
        method: body ? 'POST' : 'GET',
        headers: { authorization: 'Bearer t', 'content-type': 'application/json' },
        body: body && JSON.stringify(body),
      });
      assert.equal(response.status, 200, output);
      return response.json();
    };
    for (let attempt = 0; attempt < 100 && !output.includes('WhatsApp connected'); attempt++) {
      assert.equal(child.exitCode, null, output);
      await new Promise(resolve => setTimeout(resolve, 100));
    }

    await request('/send-poll', { chatId: CHAT, question: 'ok?', options: ['yes', 'no'] });
    for (let i = 0; i < 600; i += 1) {
      await request('/react', { chatId: CHAT, messageId: `M${i}`, emoji: i % 2 ? '✅' : '👀' });
    }
    await request('/send', { chatId: CHAT, message: 'vote' });

    const inbound = (await request('/messages')).filter(event => event.messageId);
    assert.deepEqual(inbound.map(event => [event.nativeType, event.body]), [['pollUpdateMessage', 'yes']], output);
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
