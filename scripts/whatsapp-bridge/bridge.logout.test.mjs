import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { pathToFileURL, fileURLToPath } from 'node:url';
import { test } from 'node:test';

// 77 is LOGGED_OUT_EXIT in plugins/platforms/whatsapp/adapter.py, the status the gateway adapter parks as
// whatsapp_logged_out. 78 is the passkey exit, which names another remedy.
const ADAPTER_LOGGED_OUT_EXIT = 77;

test('a logged out session parks the gateway bridge and fails pairing with exit 1', () => {
  const dir = mkdtempSync(path.join(tmpdir(), 'hermes-logout-'));
  const bridge = new URL('./bridge.js', import.meta.url);
  const stub = path.join(dir, 'socket.mjs');
  const loader = path.join(dir, 'loader.mjs');
  const baileys = JSON.stringify(import.meta.resolve('@whiskeysockets/baileys'));
  try {
    // WhatsApp closes the socket with DisconnectReason.loggedOut once the device is removed from Linked Devices.
    writeFileSync(stub, `
      export * from ${baileys};
      import { initAuthCreds, DisconnectReason } from ${baileys};
      import { Boom } from ${JSON.stringify(import.meta.resolve('@hapi/boom'))};
      import { EventEmitter } from 'node:events';
      export async function useMultiFileAuthState() { return { state: { creds: initAuthCreds() }, saveCreds() {} }; }
      export async function fetchLatestBaileysVersion() { return { version: [2, 3000, 1] }; }
      export function makeWASocket({ auth }) {
        const socket = { ev: new EventEmitter(), ws: new EventEmitter(), authState: auth };
        const error = new Boom('Connection Failure', { statusCode: DisconnectReason.loggedOut });
        setImmediate(() => socket.ev.emit('connection.update', { connection: 'close', lastDisconnect: { error } }));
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
    const run = args => spawnSync(process.execPath, [
      '--no-warnings', '--experimental-loader', pathToFileURL(loader).href,
      fileURLToPath(bridge), '--session', path.join(dir, 'session'), '--port', '0', ...args,
    ], {
      encoding: 'utf8', timeout: 15000, windowsHide: true,
      env: { PATH: process.env.PATH, SystemRoot: process.env.SystemRoot, TEMP: dir, TMP: dir, HERMES_HOME: dir,
        HERMES_WHATSAPP_BRIDGE_TOKEN: 'logout-test-token' },
    });

    const gateway = run([]);
    assert.equal(gateway.error, undefined);
    assert.equal(gateway.status, ADAPTER_LOGGED_OUT_EXIT, gateway.stderr);
    assert.match(gateway.stdout, /Logged out/);
    // hermes whatsapp and the dashboard pair with --pair-only and report any non-zero status as a failure.
    assert.equal(run(['--pair-only']).status, 1);
    const pairJson = run(['--pair-only', '--pair-json']);
    assert.equal(pairJson.status, 1, pairJson.stderr);
    assert.match(pairJson.stdout, /"event":"error","error":"logged_out"/);
  } finally {
    assert.equal(path.dirname(dir), tmpdir());
    rmSync(dir, { recursive: true, force: true });
  }
});
