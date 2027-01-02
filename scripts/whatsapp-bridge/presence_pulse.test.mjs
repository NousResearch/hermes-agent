/**
 * #180865: the linked device shows itself online once a day, and never stays online.
 *
 * Runs the real bridge.js. Baileys' socket is a stub that records presence updates, and the stub also
 * owns the clock: timers of a second or more run in order of their due time without waiting, so days of
 * connection pass in moments and every record carries the simulated time.
 */
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HOUR = 3600;
const DAY = 24 * HOUR;
const bridge = new URL('./bridge.js', import.meta.url);
const baileys = import.meta.resolve('@whiskeysockets/baileys');

const STUB = `
  export * from ${JSON.stringify(baileys)};
  import { initAuthCreds } from ${JSON.stringify(baileys)};
  import { EventEmitter } from 'node:events';
  import { appendFileSync } from 'node:fs';
  const scenario = JSON.parse(process.env.SCENARIO);
  const realSetTimeout = globalThis.setTimeout;
  const realClearTimeout = globalThis.clearTimeout;
  const epoch = 1_800_000_000;
  let clock = scenario.from;
  const pending = new Set([{ at: scenario.until, run: () => process.exit(0) }]);
  Date.now = () => (epoch + clock) * 1000;
  globalThis.setTimeout = (fn, ms, ...args) => {
    if (!(ms >= 1000)) return realSetTimeout(fn, ms, ...args);
    const timer = { at: clock + ms / 1000, run: () => fn(...args) };
    pending.add(timer);
    return timer;
  };
  globalThis.clearTimeout = timer => { if (!pending.delete(timer)) realClearTimeout(timer); };
  const record = event => appendFileSync(process.env.RECORD, JSON.stringify([Math.round(clock), event]) + '\\n');
  let socket;
  for (const at of scenario.drops || []) {
    pending.add({ at, run: () => socket.end(new Error('dropped')) });
  }
  if (scenario.namedAt) {
    // The way Baileys stores a name that arrives later: a new creds.me, which sock.user does not follow.
    pending.add({ at: scenario.namedAt, run: () => { const { creds } = socket.authState; creds.me = { ...creds.me, name: 'Owner' }; } });
  }
  setInterval(() => {
    const next = [...pending].sort((a, b) => a.at - b.at)[0];
    if (!socket) return;
    pending.delete(next);
    clock = Math.max(clock, next.at);
    next.run();
  }, 15);
  export async function useMultiFileAuthState() {
    const creds = initAuthCreds();
    creds.me = { id: '15551234567:1@s.whatsapp.net', ...(scenario.namedAt ? {} : { name: 'Owner' }) };
    return { state: { creds }, saveCreds() {} };
  }
  export async function fetchLatestBaileysVersion() { return { version: [2, 3000, 1] }; }
  export async function fetchLatestWaWebVersion() { return { version: [2, 3000, 1] }; }
  export function makeWASocket({ auth }) {
    const ev = new EventEmitter();
    socket = {
      ev, ws: new EventEmitter(), authState: auth, user: auth.creds.me,
      async sendPresenceUpdate(type) {
        if (type === scenario.failing) throw new Error('send failed');
        record(type);
      },
      end(error) { record('closed'); ev.emit('connection.update', { connection: 'close', lastDisconnect: { error } }); },
    };
    setImmediate(() => { record('open'); ev.emit('connection.update', { connection: 'open' }); });
    return socket;
  }
`;

function withBridge(run) {
  const dir = mkdtempSync(path.join(tmpdir(), 'hermes-presence-'));
  try {
    const stub = path.join(dir, 'socket.mjs');
    const loader = path.join(dir, 'loader.mjs');
    writeFileSync(stub, STUB);
    writeFileSync(loader, `
      export async function resolve(specifier, context, next) {
        if (specifier === '@whiskeysockets/baileys' && context.parentURL === ${JSON.stringify(bridge.href)}) {
          return { url: ${JSON.stringify(pathToFileURL(stub).href)}, shortCircuit: true };
        }
        return next(specifier, context);
      }
    `);
    let runs = 0;
    run((scenario) => {
      const record = path.join(dir, `record-${runs += 1}.log`);
      const result = spawnSync(process.execPath, ['--no-warnings', '--experimental-loader', pathToFileURL(loader).href,
        fileURLToPath(bridge), '--session', path.join(dir, 'session'), '--port', '0'], {
        encoding: 'utf8', timeout: 60000, windowsHide: true,
        env: { PATH: process.env.PATH, SystemRoot: process.env.SystemRoot, TEMP: dir, TMP: dir, HERMES_HOME: dir,
          HERMES_WHATSAPP_BRIDGE_TOKEN: 'presence-test-token', SCENARIO: JSON.stringify(scenario), RECORD: record },
      });
      assert.equal(result.status, 0, result.stdout + result.stderr);
      return readFileSync(record, 'utf8').trim().split('\n').map(line => JSON.parse(line));
    });
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

test('the linked device goes online for seconds once a day, across reconnects and a restart', () => {
  withBridge((runBridge) => {
    const events = [
      ...runBridge({ from: 0, until: 30 * HOUR, drops: [30, 2 * HOUR, 3 * HOUR] }),
      ...runBridge({ from: 31 * HOUR, until: 3 * DAY }),
    ];
    const at = type => events.filter(([, event]) => event === type).map(([time]) => time);
    const online = at('available');
    assert.equal(online.length, 3, `days 0, 1 and 2: ${JSON.stringify(events)}`);
    online.slice(1).forEach((time, i) => {
      const gap = time - online[i];
      assert.ok(gap >= DAY && gap < DAY + HOUR, `online again after ${gap}s`);
    });
    assert.deepEqual(at('unavailable'), online.map(time => time + 5));
  });
});

test('a device that cannot go offline again reconnects instead of staying online', () => {
  withBridge((runBridge) => {
    const events = runBridge({ from: 0, until: 12 * HOUR, failing: 'unavailable' }).map(([, event]) => event);
    assert.deepEqual(events, ['open', 'available', 'closed', 'open']);
  });
});

test('a profile name that arrives while connected is noticed at the next hourly try', () => {
  withBridge((runBridge) => {
    const events = runBridge({ from: 0, until: 12 * HOUR, namedAt: 2.5 * HOUR });
    assert.deepEqual(events, [[0, 'open'], [60 + 3 * HOUR, 'available'], [65 + 3 * HOUR, 'unavailable']]);
  });
});
