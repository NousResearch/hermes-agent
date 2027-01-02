import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { existsSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';

const GROUP = '120363001234567890@g.us';
const freePort = () => new Promise((resolve, reject) => {
  const server = createServer().once('error', reject).listen(0, '127.0.0.1', () => {
    const { port } = server.address();
    server.close(() => resolve(port));
  });
});

async function withBridge({ policy = 'allowlist', allowed = GROUP, enabled = 'true', mode = 'bot' }, check) {
  const dir = mkdtempSync(path.join(tmpdir(), 'hermes-group-echo-'));
  const bridge = new URL('./bridge.js', import.meta.url);
  const baileys = import.meta.resolve('@whiskeysockets/baileys');
  const stub = path.join(dir, 'socket.mjs');
  const loader = path.join(dir, 'loader.mjs');
  const token = 'group-echo-test-token';
  let child;
  let output = '';
  try {
    // The real bridge routes and inbound handlers run; only the network transport is replaced.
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
      const downloads = [];
      export async function downloadMediaMessage(msg) {
        downloads.push(msg.key.id);
        return Buffer.from('test image');
      }
      export function makeWASocket({ auth }) {
        const pending = new Map();
        let sequence = 0;
        const socket = {
          ev: new EventEmitter(), ws: new EventEmitter(), authState: auth,
          user: { id: '15551234567:1@s.whatsapp.net' },
          sendMessage(chatId, payload, options) {
            const key = { id: options.messageId || 'OUT-' + ++sequence, remoteJid: chatId, fromMe: true };
            const sent = { key, message: { conversation: payload.text } };
            return new Promise(resolve => {
              pending.set(key.id, () => resolve(sent));
              process.send({ event: 'send-started', id: key.id });
            });
          },
        };
        process.on('message', async command => {
          if (command.action === 'complete') {
            pending.get(command.id)();
            pending.delete(command.id);
            setImmediate(() => process.send({ event: 'completed', id: command.id }));
          } else if (command.action === 'inject') {
            const event = { type: 'notify', messages: [{
              key: { id: command.id, remoteJid: ${JSON.stringify(GROUP)},
                participant: command.fromMe === false ? '15550002222@s.whatsapp.net' : '15551234567@s.whatsapp.net',
                fromMe: command.fromMe ?? true },
              messageTimestamp: Math.floor(Date.now() / 1000),
              message: command.message || (command.image
                ? { imageMessage: { caption: '@hermes inspect', mimetype: 'image/jpeg' } }
                : { conversation: command.body }),
            }] };
            await Promise.all(socket.ev.listeners('messages.upsert').map(listener => listener(event)));
            process.send({ event: 'injected', id: command.id, downloads });
          }
        });
        setImmediate(() => {
          socket.ev.emit('connection.update', { connection: 'open' });
          process.send({ event: 'ready' });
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
      fileURLToPath(bridge), '--session', path.join(dir, 'session'), '--port', String(port), '--mode', mode], {
      windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe', 'ipc'],
      env: { PATH: process.env.PATH, SystemRoot: process.env.SystemRoot, HOME: dir, TEMP: dir, TMP: dir,
        HERMES_HOME: dir, HERMES_WHATSAPP_BRIDGE_TOKEN: token,
        HERMES_IMAGE_CACHE_DIR: path.join(dir, 'images'), HERMES_AUDIO_CACHE_DIR: path.join(dir, 'audio'),
        HERMES_DOCUMENT_CACHE_DIR: path.join(dir, 'documents'),
        WHATSAPP_PROCESS_FROM_ME_GROUPS: enabled, WHATSAPP_GROUP_POLICY: policy,
        WHATSAPP_GROUP_ALLOWED_USERS: allowed, WHATSAPP_DM_POLICY: 'disabled', WHATSAPP_SEND_TIMEOUT_MS: '50' },
    });
    child.stdout.setEncoding('utf8').on('data', chunk => { output += chunk; });
    child.stderr.setEncoding('utf8').on('data', chunk => { output += chunk; });
    const nextMessage = () => once(child, 'message', { signal: AbortSignal.timeout(10000) }).then(([message]) => message);
    assert.equal((await nextMessage()).event, 'ready', output);
    const request = (method, route, body) => fetch(`http://127.0.0.1:${port}${route}`, {
      method, headers: { authorization: ['Bearer', token].join(' '), 'content-type': 'application/json' },
      body: body ? JSON.stringify(body) : undefined,
    });
    const command = async payload => {
      const ack = nextMessage();
      child.send(payload);
      const response = await ack;
      assert.equal(response.id, payload.id, output);
      return response;
    };
    // Every poll also carries a session health report, even when the queue is empty.
    const poll = async () => {
      const response = await request('GET', '/messages');
      assert.equal(response.status, 200, output);
      return (await response.json()).filter(item => item.event !== 'session_health');
    };
    const images = path.join(dir, 'images');
    const cached = () => existsSync(images) ? readdirSync(images) : [];
    await check({ command, request, nextMessage, poll, cached, output });
  } finally {
    if (child && child.exitCode === null && child.signalCode === null) {
      const exited = once(child, 'exit');
      child.kill();
      await exited;
    }
    assert.equal(path.dirname(dir), tmpdir());
    rmSync(dir, { recursive: true, force: true });
  }
}

test('same-account groups reject outbound echoes even when sends time out or have not completed', { timeout: 15000 }, async () => {
  await withBridge({}, async ({ command, request, nextMessage, poll, cached, output }) => {
    // A same-account message not sent by Hermes still reaches intake without owner-DM handover.
    await command({ action: 'inject', id: 'OWNER-TYPED', body: '@hermes status' });
    const inbound = await poll();
    assert.equal(inbound.length, 1, output);
    assert.equal(inbound[0].body, '@hermes status');
    assert.equal(inbound[0].fromOwner, false);

    for (const phase of ['after-completion', 'before-completion']) {
      const started = nextMessage();
      const sending = request('POST', '/send', { chatId: GROUP, message: 'agent reply' });
      const { id, event } = await started;
      assert.equal(event, 'send-started', output);
      const response = await sending;
      assert.equal(response.status, 500);
      assert.match((await response.json()).error, /timed out/);
      if (phase === 'after-completion') await command({ action: 'complete', id });
      const { downloads } = await command({ action: 'inject', id, image: true });
      assert.deepEqual(downloads, [], 'an outbound echo triggered a download');
      assert.deepEqual(cached(), []);
      assert.deepEqual(await poll(), [], `${phase}: an outbound echo reached intake`);
      if (phase === 'before-completion') await command({ action: 'complete', id });
      const quote = async stanzaId => {
        const contextInfo = { stanzaId, participant: '15551234567@s.whatsapp.net' };
        await command({ action: 'inject', id: 'REPLY-' + stanzaId, fromMe: false,
          message: { extendedTextMessage: { text: 'thanks', contextInfo } } });
      };
      await quote('OWNER-TYPED');
      await quote(id);
      assert.deepEqual((await poll()).map(m => m.quotedFromAgent), [false, true]);
    }
  });
});

for (const [name, options, admitted] of [
  ['unlisted group', { allowed: '999999999999@g.us' }, false],
  ['empty allowlist', { allowed: '' }, false],
  ['disabled policy', { policy: 'disabled', allowed: '*' }, false],
  ['pairing policy', { policy: 'pairing', allowed: '*' }, false],
  ['listed group', {}, true],
  ['open policy', { policy: 'open', allowed: '' }, true],
  ['opt-in off', { enabled: 'false' }, false],
  ['self-chat', { mode: 'self-chat' }, false],
]) {
  test(`same-account group media admission: ${name}`, { timeout: 15000 }, async () => {
    await withBridge(options, async ({ command, poll, cached }) => {
      const { downloads } = await command({ action: 'inject', id: 'PHOTO', image: true });
      const messages = (await poll()).map(m => [m.messageId, m.fromOwner]);
      assert.deepEqual({ downloads, cached: cached().length, messages }, admitted
        ? { downloads: ['PHOTO'], cached: 1, messages: [['PHOTO', false]] }
        : { downloads: [], cached: 0, messages: [] });
    });
  });
}

test('other group participants still use group policy with the opt-in off and DMs disabled', async () => {
  await withBridge({ enabled: 'false' }, async ({ command, poll }) => {
    await command({ action: 'inject', id: 'OTHER', fromMe: false, body: '@hermes status' });
    assert.deepEqual((await poll()).map(m => [m.messageId, m.fromOwner]), [['OTHER', false]]);
  });
});
