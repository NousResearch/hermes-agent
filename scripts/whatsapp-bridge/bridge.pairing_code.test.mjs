import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { pathToFileURL, fileURLToPath } from 'node:url';
import { after, test } from 'node:test';
import { BufferJSON, initAuthCreds } from '@whiskeysockets/baileys';

// bridge.js runs for real against a stub socket; the session directory uses Baileys' own
// useMultiFileAuthState, so what lands in creds.json is what a real run would save.
const dir = mkdtempSync(path.join(tmpdir(), 'hermes-pairing-code-'));
after(() => rmSync(dir, { recursive: true, force: true }));
const bridge = new URL('./bridge.js', import.meta.url);
const stub = path.join(dir, 'socket.mjs');
const loader = path.join(dir, 'loader.mjs');
const baileys = JSON.stringify(import.meta.resolve('@whiskeysockets/baileys'));
const boom = JSON.stringify(import.meta.resolve('@hapi/boom'));
// STUB_SCENARIO per socket, comma-separated: "enter" pairs once a code was requested and opens, "link"
// pairs and then asks for the usual 515 restart, "expire" ends the socket's QR refs with 408, "wait"
// does nothing. A socket that logs in with a paired account opens, or times out with 408 on "timeout".
// A socket that would log in with `me` but no account is refused with 401, as WhatsApp refuses a login
// for a device that never finished pairing.
writeFileSync(stub, `
  export * from ${baileys};
  import { Boom } from ${boom};
  import { EventEmitter } from 'node:events';
  let sockets = 0;
  export async function fetchLatestBaileysVersion() { return { version: [2, 3000, 1] }; }
  export function makeWASocket({ auth }) {
    const step = (process.env.STUB_SCENARIO || 'wait').split(',')[sockets++] || 'wait';
    const socket = { ev: new EventEmitter(), ws: new EventEmitter(), authState: auth, user: null };
    const close = statusCode => socket.ev.emit('connection.update', {
      connection: 'close', lastDisconnect: { error: new Boom('stub', { statusCode }) },
    });
    socket.requestPairingCode = async digits => {
      console.error('STUB code request ' + digits);
      auth.creds.me = { id: digits + '@s.whatsapp.net', name: '~' };
      socket.ev.emit('creds.update', auth.creds);
      setImmediate(() => {
        if (step === 'expire') return close(408);
        if (step !== 'enter' && step !== 'link') return;
        auth.creds.account = { details: 'stub' };
        auth.creds.me = { id: digits + ':7@s.whatsapp.net', name: 'Owner' };
        socket.ev.emit('creds.update', auth.creds);
        if (step === 'link') return close(515);
        socket.user = auth.creds.me;
        socket.ev.emit('connection.update', { connection: 'open' });
      });
      return 'abcdefgh';
    };
    setImmediate(() => {
      if (auth.creds.account) {
        if (step === 'timeout') return close(408);
        socket.user = auth.creds.me;
        return socket.ev.emit('connection.update', { connection: 'open' });
      }
      if (auth.creds.me) return close(401);
      // The server sends several QR refs per socket; only one code may be requested for them.
      socket.ev.emit('connection.update', { qr: 'ref-1' });
      socket.ev.emit('connection.update', { qr: 'ref-2' });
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

let runs = 0;
// Resolves when the bridge exits, or when `until` matches its output and the child is killed.
function runBridge(args, { scenario = 'wait', until, timeoutMs = 20000, session } = {}) {
  const sessionDir = session || path.join(dir, `session-${runs++}`);
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, ['--no-warnings', '--experimental-loader', pathToFileURL(loader).href,
      fileURLToPath(bridge), '--session', sessionDir, ...args], {
      windowsHide: true,
      env: { PATH: process.env.PATH, SystemRoot: process.env.SystemRoot, TEMP: dir, TMP: dir, HOME: dir,
        HERMES_HOME: dir, STUB_SCENARIO: scenario },
    });
    let stdout = '';
    let stderr = '';
    const guard = setTimeout(() => child.kill(), timeoutMs);
    const check = () => { if (until && until.test(stdout + stderr)) child.kill(); };
    child.stdout.setEncoding('utf8').on('data', chunk => { stdout += chunk; check(); });
    child.stderr.setEncoding('utf8').on('data', chunk => { stderr += chunk; check(); });
    child.on('error', error => { clearTimeout(guard); reject(error); });
    child.on('exit', status => { clearTimeout(guard); resolve({ status, stdout, stderr, sessionDir }); });
  });
}

const codeRequests = output => [...output.matchAll(/STUB code request (\d+)/g)].map(m => m[1]);
const savedCreds = sessionDir => {
  const file = path.join(sessionDir, 'creds.json');
  return existsSync(file) ? JSON.parse(readFileSync(file, 'utf8'), BufferJSON.reviver) : null;
};

test('--pair-with-number shows one code instead of a QR and exits once the phone pairs', async () => {
  const result = await runBridge(['--pair-with-number', '+1 (555) 123-4567'], { scenario: 'enter' });
  assert.equal(result.status, 0, result.stdout + result.stderr);
  assert.deepEqual(codeRequests(result.stderr), ['15551234567']);
  assert.match(result.stdout, /Pairing code: ABCD-EFGH/);
  assert.match(result.stdout, /Link with phone number instead/);
  assert.doesNotMatch(result.stdout, /Scan this QR code/);
  assert.match(result.stdout, /Pairing complete/);
  assert.ok(savedCreds(result.sessionDir)?.account, 'the completed pairing is saved');
});

test('--pair-json reports the code as a structured event, never as a QR', async () => {
  const result = await runBridge(['--pair-only', '--pair-json', '--pair-with-number', '+15551234567'], { scenario: 'enter' });
  assert.equal(result.status, 0, result.stdout + result.stderr);
  const events = result.stdout.trim().split('\n').map(line => JSON.parse(line));
  assert.deepEqual(events.filter(e => e.event === 'pairing_code').map(e => e.code), ['ABCD-EFGH']);
  assert.equal(events.some(e => e.event === 'qr'), false);
  assert.equal(events.at(-1).event, 'connected');
});

test('an expired code is replaced by a new one on the next socket', async () => {
  const result = await runBridge(['--pair-with-number', '+15551234567'], { scenario: 'expire,enter' });
  assert.equal(result.status, 0, result.stdout + result.stderr);
  assert.deepEqual(codeRequests(result.stderr), ['15551234567', '15551234567']);
  assert.match(result.stdout, /pairing code expired/);
});

test('an unfinished code attempt is not saved, and one left by an older run does not cause a 401', async () => {
  // Stopped at the second code, seconds after the first request's creds.update could have been written.
  const waiting = await runBridge(['--pair-with-number', '+15551234567'],
    { scenario: 'expire,wait', until: /Pairing code: [\s\S]*Pairing code: / });
  assert.equal(codeRequests(waiting.stderr).length, 2, waiting.stdout + waiting.stderr);
  assert.equal(savedCreds(waiting.sessionDir)?.me, undefined, 'the placeholder identity never reaches disk');

  const session = path.join(dir, 'stale-session');
  mkdirSync(session);
  const stale = { ...initAuthCreds(), me: { id: '15551234567@s.whatsapp.net', name: '~' } };
  writeFileSync(path.join(session, 'creds.json'), JSON.stringify(stale, BufferJSON.replacer));
  const result = await runBridge(['--pair-with-number', '+15551234567'], { scenario: 'enter', session });
  assert.equal(result.status, 0, result.stdout + result.stderr);
  assert.doesNotMatch(result.stdout, /Logged out/);
  assert.deepEqual(codeRequests(result.stderr), ['15551234567']);
});

test('after five unused codes the attempt ends with an error', async () => {
  const result = await runBridge(['--pair-with-number', '+15551234567'],
    { scenario: 'expire,expire,expire,expire,expire,expire', timeoutMs: 40000 });
  assert.equal(result.status, 1, result.stdout + result.stderr);
  assert.equal(codeRequests(result.stderr).length, 5);
  assert.match(result.stderr, /No pairing code was entered after 5 codes/);
  // Only the first four expiries promise a new code.
  assert.equal(result.stdout.match(/Requesting a new one/g)?.length, 4);
});

test('a login timeout after the fifth code was entered reconnects instead of ending the pairing', async () => {
  const result = await runBridge(['--pair-only', '--pair-json', '--pair-with-number', '+15551234567'],
    { scenario: 'expire,expire,expire,expire,link,timeout,open', timeoutMs: 40000 });
  assert.equal(result.status, 0, result.stdout + result.stderr);
  assert.equal(codeRequests(result.stderr).length, 5);
  const events = result.stdout.trim().split('\n').map(line => JSON.parse(line));
  assert.equal(events.some(e => e.event === 'error'), false, result.stdout);
  assert.deepEqual(events.filter(e => e.event === 'disconnected').map(e => e.reason), [408, 408, 408, 408, 515, 408]);
  assert.equal(events.at(-1).event, 'connected');
  assert.ok(savedCreds(result.sessionDir)?.account, 'the linked account is kept');
});

test('a login timeout after pairing does not claim that a code expired', async () => {
  const result = await runBridge(['--pair-with-number', '+15551234567'], { scenario: 'link,timeout,open' });
  assert.equal(result.status, 0, result.stdout + result.stderr);
  assert.equal(codeRequests(result.stderr).length, 1);
  assert.doesNotMatch(result.stdout, /pairing code expired/);
});

test('a missing or malformed number is refused before connecting', async () => {
  // A national number (leading 0) is the usual mistake.
  for (const args of [['--pair-with-number'], ['--pair-with-number', '020 7946 0958']]) {
    const result = await runBridge(args, { scenario: 'enter' });
    assert.equal(result.status, 1, args.join(' '));
    assert.match(result.stderr, /international format/);
    assert.deepEqual(codeRequests(result.stderr), []);
  }
});
