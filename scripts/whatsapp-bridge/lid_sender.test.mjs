import test from 'node:test';
import assert from 'node:assert/strict';
import os from 'node:os';
import path from 'node:path';
import { mkdtempSync, rmSync } from 'node:fs';

import { useMultiFileAuthState } from '@whiskeysockets/baileys';
import { LIDMappingStore } from '@whiskeysockets/baileys/lib/Signal/lid-mapping.js';

import { parseAllowedUsers } from './allowlist.js';
import { createLidSenderCheck } from './lid_sender.js';

const ALLOWED = '15551234567';
const quiet = { trace() {}, debug() {}, warn() {} };

/** The bridge's check on Baileys' own mapping store; `answer(pnJids)` stands in for WhatsApp's server. */
async function withCheck({ allowed = `+${ALLOWED}`, answer, ...options }, body) {
  const sessionDir = mkdtempSync(path.join(os.tmpdir(), 'hermes-wa-lid-'));
  try {
    const { state } = await useMultiFileAuthState(sessionDir);
    const asked = [];
    const logged = [];
    const keys = { ...state.keys, transaction: (work) => work() };
    const store = new LIDMappingStore(keys, quiet, async (pns) => { asked.push(pns); return answer(pns); });
    const checkSender = createLidSenderCheck({
      allowedUsers: parseAllowedUsers(allowed), sessionDir, getLidMapping: () => store, log: (line) => logged.push(line), ...options,
    });
    await body({ checkSender, asked, logged });
  } finally {
    rmSync(sessionDir, { recursive: true, force: true });
  }
}

const linked = (lid) => async () => [{ pn: `${ALLOWED}@s.whatsapp.net`, lid: `${lid}@lid` }];

test('a bare LID that WhatsApp links to an allowed number is admitted as that number', async () => {
  await withCheck({ answer: linked('999888777') }, async ({ checkSender, logged }) => {
    assert.deepEqual(await checkSender('999888777@lid', ''), { allowed: true, phoneJid: `${ALLOWED}@s.whatsapp.net` });
    assert.deepEqual(logged, []);
  });
});

test('strangers stay out, are logged once each, and share one question to WhatsApp', async () => {
  await withCheck({ answer: linked('999888777') }, async ({ checkSender, asked, logged }) => {
    // The second stranger's LID spells the allowed phone number.
    for (const lid of ['111222333', ALLOWED, ALLOWED, '111222333']) {
      assert.equal((await checkSender(`${lid}@lid`, '')).allowed, false);
    }
    assert.equal(asked.length, 1);
    assert.equal(logged.length, 2);
    assert.match(logged[0], /111222333@lid .*WHATSAPP_ALLOWED_USERS/);
  });
});

test('no answer from WhatsApp keeps the sender out, says why, and is asked again later', async () => {
  let clock = 0;
  let answer = () => new Promise(() => {});
  await withCheck({ answer: (pns) => answer(pns), now: () => clock, timeoutMs: 20 }, async ({ checkSender, logged }) => {
    assert.equal((await checkSender('999888777@lid', '')).allowed, false);
    assert.match(logged[0], /no answer in time/);
  });
  answer = async () => { throw new Error('Connection Closed'); };
  await withCheck({ answer: (pns) => answer(pns), now: () => clock }, async ({ checkSender, logged }) => {
    assert.equal((await checkSender('999888777@lid', '')).allowed, false);
    assert.match(logged[0], /Connection Closed/);
    answer = linked('999888777');
    clock += 60_000;
    assert.equal((await checkSender('999888777@lid', '')).allowed, true);
  });
});

test('nothing is asked for phone senders, supplied phone ids or an allow-all list, and a listed LID keeps matching', async () => {
  const answer = async () => { throw new Error('must not ask'); };
  await withCheck({ answer }, async ({ checkSender }) => {
    assert.equal((await checkSender(`${ALLOWED}@s.whatsapp.net`, '')).allowed, true);
    assert.equal((await checkSender('18880001111@s.whatsapp.net', '')).allowed, false);
    assert.equal((await checkSender('999888777@lid', `${ALLOWED}@s.whatsapp.net`)).allowed, true);
  });
  await withCheck({ answer, allowed: '*' }, async ({ checkSender }) => {
    assert.equal((await checkSender('999888777@lid', '')).allowed, true);
  });
  await withCheck({ answer: async () => [], allowed: '999888777' }, async ({ checkSender }) => {
    assert.equal((await checkSender('999888777@lid', '')).allowed, true);
  });
});
