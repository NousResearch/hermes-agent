/**
 * Once a day, show the linked device online for a few seconds (#180865).
 *
 * The bridge connects with `markOnlineOnConnect: false`, so Baileys only ever announces `unavailable`.
 * WhatsApp logs out linked devices it considers unused (about 30 days) and does not say what counts as
 * use; announcing `available` is what an opened WhatsApp Web tab does. It is never held longer than
 * that: while a linked device is `available`, WhatsApp holds back the phone's notifications.
 *
 * The time of the last one lives in the session directory, so a restart neither repeats it nor starts
 * the day over, and a new pairing starts fresh.
 */

import { Boom } from '@hapi/boom';
import { DisconnectReason } from '@whiskeysockets/baileys';
import { readFileSync, writeFileSync } from 'node:fs';

const DAY_MS = 24 * 60 * 60 * 1000;
const RETRY_MS = 60 * 60 * 1000;
const SETTLE_MS = 60 * 1000; // a connection that drops again within a minute is left alone
const ONLINE_MS = 5 * 1000;

export function createPresencePulse({ file, now = Date.now, setTimeoutFn = setTimeout, clearTimeoutFn = clearTimeout, log = console.warn }) {
  let lastAt = 0;
  try {
    lastAt = JSON.parse(readFileSync(file, 'utf8')).lastAvailableAt;
  } catch {} // none yet, or unreadable: due now
  let active = null;
  let timer = null;
  let namelessLogged = false;

  const arm = (ms, step) => { timer = setTimeoutFn(step, ms, active); };

  function untilDue() {
    const age = now() - lastAt;
    // A time in the future (the clock was set back since) counts as due, not as a longer wait.
    return age >= 0 && age < DAY_MS ? DAY_MS - age : 0;
  }

  async function goOnline(sock) {
    // Baileys drops available/unavailable without an error until it knows the account's profile name.
    // Read where Baileys reads it: `sock.user` is a copy from when the socket was made.
    if (!sock.authState.creds.me?.name) {
      if (!namelessLogged) log('[bridge] daily online signal waits: WhatsApp has not sent this account\'s profile name yet');
      namelessLogged = true;
      arm(RETRY_MS, goOnline);
      return;
    }
    try {
      await sock.sendPresenceUpdate('available');
      lastAt = now();
      writeFileSync(file, JSON.stringify({ lastAvailableAt: lastAt }), { mode: 0o600 });
    } catch (err) {
      log(`[bridge] daily online signal failed: ${err?.message || err}`);
    }
    // Also after a failure: the update may have gone out before the error.
    if (active === sock) arm(ONLINE_MS, goOffline);
  }

  async function goOffline(sock) {
    try {
      await sock.sendPresenceUpdate('unavailable');
      if (active === sock) arm(Math.max(RETRY_MS, untilDue()), goOnline);
    } catch (err) {
      if (active !== sock) return;
      // Never stay online: the reconnect announces `unavailable` again.
      log(`[bridge] could not go offline again (${err?.message || err}); reconnecting`);
      sock.end(new Boom('Could not send unavailable', { statusCode: DisconnectReason.connectionClosed }));
    }
  }

  /** Cancel the pending step: the socket closed. */
  function stop() {
    clearTimeoutFn(timer);
    active = null;
  }

  /** The socket opened; replaces whatever an earlier socket had pending. */
  function start(sock) {
    stop();
    active = sock;
    arm(Math.max(SETTLE_MS, untilDue()), goOnline);
  }

  return { start, stop };
}
