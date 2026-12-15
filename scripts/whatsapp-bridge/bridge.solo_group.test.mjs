import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { pathToFileURL, fileURLToPath } from 'node:url';
import { test } from 'node:test';

// Bridge-level regression for solo-group admission: the decisive cell is a
// non-owner message inside the allowlisted group. Downstream group
// authorization is chat-scoped, so that message must die in bridge.js
// itself (self_chat_mode_rejects_non_self), not merely in the pure
// classifier. Baileys is stubbed as in bridge.auth.test.mjs; the stub
// replays synthetic WAMessage envelopes through the real messages.upsert
// handler, and admission is observed on the real /messages queue.

const OWNER = '15551234567@s.whatsapp.net';
const OTHER = '447700900123@s.whatsapp.net';
const SOLO_GROUP = '120363001234567890@g.us';
const OTHER_GROUP = '120363009876543210@g.us';

const freePort = () => new Promise((resolve, reject) => {
  const server = createServer().once('error', reject).listen(0, '127.0.0.1', () => {
    const { port } = server.address();
    server.close(() => resolve(port));
  });
});

function envelope(id, remoteJid, fromMe, participant, body) {
  return {
    key: { id, remoteJid, fromMe, participant },
    message: { conversation: body },
    messageTimestamp: 1700000000,
    pushName: 'Synthetic',
  };
}

const MATRIX = [
  envelope('M1', SOLO_GROUP, true, OWNER, 'owner in listed group'),
  envelope('M2', SOLO_GROUP, false, OTHER, 'non-owner in listed group'),
  envelope('M3', OTHER_GROUP, true, OWNER, 'owner in unlisted group'),
  envelope('M4', OWNER, true, undefined, 'owner self-chat DM'),
  envelope('M5', OTHER, true, undefined, 'owner DM to another chat'),
];

async function runBridge({ env, messages, expectQueued = true, modeArg }) {
  const dir = mkdtempSync(path.join(tmpdir(), 'hermes-bridge-solo-'));
  const bridge = new URL('./bridge.js', import.meta.url);
  const baileys = import.meta.resolve('@whiskeysockets/baileys');
  const stub = path.join(dir, 'socket.mjs');
  const loader = path.join(dir, 'loader.mjs');
  const token = 'bridge-solo-test-token';
  let child;
  try {
    writeFileSync(stub, `
      export * from ${JSON.stringify(baileys)};
      import { initAuthCreds } from ${JSON.stringify(baileys)};
      import { EventEmitter } from 'node:events';
      export async function useMultiFileAuthState() {
        const creds = initAuthCreds();
        creds.me = { id: '15551234567:1@s.whatsapp.net' };
        return { state: { creds }, saveCreds() {} };
      }
      export async function fetchLatestBaileysVersion() { return { version: [2, 3000, 1] }; }
      export async function fetchLatestWaWebVersion() { return { version: [2, 3000, 1] }; }
      export function makeWASocket({ auth }) {
        const socket = {
          ev: new EventEmitter(), ws: new EventEmitter(), authState: auth,
          user: { id: '15551234567:1@s.whatsapp.net' },
          async sendMessage(jid) { return { key: { id: 'SENT-' + jid } }; },
          async sendPresenceUpdate() {},
          async readMessages() {},
          async groupMetadata() { return { subject: 'g', participants: [] }; },
        };
        setImmediate(() => {
          socket.ev.emit('connection.update', { connection: 'open' });
          setTimeout(() => socket.ev.emit('messages.upsert', {
            type: 'notify',
            messages: ${JSON.stringify(messages)},
          }), 50);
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
    const port = await freePort();
    child = spawn(process.execPath, ['--no-warnings', '--experimental-loader', pathToFileURL(loader).href,
      fileURLToPath(bridge), '--session', path.join(dir, 'session'), '--port', String(port),
      ...(modeArg ? ['--mode', modeArg] : [])], {
      windowsHide: true,
      env: {
        PATH: process.env.PATH, SystemRoot: process.env.SystemRoot, TEMP: dir, TMP: dir,
        HERMES_HOME: dir, HERMES_WHATSAPP_BRIDGE_TOKEN: token, WHATSAPP_DEBUG: 'true',
        ...env,
      },
    });
    let output = '';
    child.stdout.setEncoding('utf8').on('data', chunk => { output += chunk; });
    child.stderr.setEncoding('utf8').on('data', chunk => { output += chunk; });
    const headers = { authorization: `Bearer ${token}` };
    const queued = [];
    // Poll until the admitted message lands, then settle so any wrongly
    // admitted matrix cell has time to appear too.
    for (let attempt = 0; attempt < (expectQueued ? 100 : 20) && queued.length === 0; attempt++) {
      assert.equal(child.exitCode, null, output);
      const response = await fetch(`http://127.0.0.1:${port}/messages`, { headers }).catch(() => null);
      if (response?.ok) queued.push(...(await response.json()).filter(m => m.body));
      if (queued.length === 0) await new Promise(resolve => setTimeout(resolve, 100));
    }
    await new Promise(resolve => setTimeout(resolve, 500));
    const response = await fetch(`http://127.0.0.1:${port}/messages`, { headers });
    queued.push(...(await response.json()).filter(m => m.body));
    return { queued, output: () => output };
  } finally {
    if (child && child.exitCode === null) {
      const exited = new Promise(resolve => child.once('exit', resolve));
      child.kill();
      await exited;
    }
    assert.equal(path.dirname(dir), tmpdir());
    rmSync(dir, { recursive: true, force: true });
  }
}

test('solo group: only the owner in the listed group is admitted through bridge.js', async () => {
  const { queued, output } = await runBridge({
    // Uppercase/whitespace via --mode, as the adapter passes it raw:
    // normalization must select self-chat everywhere, not the
    // pre-existing hybrid that admitted non-owner group traffic.
    modeArg: ' Self-Chat ',
    env: {
      WHATSAPP_GROUP_POLICY: 'allowlist',
      WHATSAPP_GROUP_ALLOWED_USERS: SOLO_GROUP,
      // Also set on purpose: the solo-group startup line must print
      // alongside the allowed-users line, not instead of it.
      WHATSAPP_ALLOWED_USERS: '15551234567',
    },
    messages: MATRIX,
  });
  assert.deepEqual(queued.map(m => m.body), ['owner in listed group'], output());
  assert.match(output(), /self_chat_mode_rejects_non_self/);
  assert.match(output(), /solo_group_not_allowlisted/);
  assert.match(output(), /solo_group_dm/);
  assert.match(output(), /Allowed users:/);
  assert.match(output(), /Solo-group mode/);
});

test('solo group: empty group allowlist guidance prints even with allowed users set', async () => {
  const { queued, output } = await runBridge({
    env: {
      WHATSAPP_MODE: 'self-chat',
      WHATSAPP_GROUP_POLICY: 'allowlist',
      WHATSAPP_ALLOWED_USERS: '15551234567',
    },
    expectQueued: false,
    messages: [envelope('M1', SOLO_GROUP, true, OWNER, 'owner in unlisted group')],
  });
  assert.deepEqual(queued, [], output());
  assert.match(output(), /Allowed users:/);
  assert.match(output(), /Solo-group mode/);
  assert.match(output(), /No group allowlisted yet/);
});
