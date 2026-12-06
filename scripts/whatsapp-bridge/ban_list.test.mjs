/**
 * Unit tests for ban_list.js — no Baileys, no network.
 * Run: node ban_list.test.mjs
 */
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

import { createBanList, matchesBanId, normalizeBanId } from './ban_list.js';

const tmp = mkdtempSync(path.join(tmpdir(), 'banlist-'));

// -- id normalisation ------------------------------------------------------
{
  assert.equal(normalizeBanId('6287780424298@s.whatsapp.net'), '6287780424298');
  assert.equal(normalizeBanId('6287780424298:12@s.whatsapp.net'), '6287780424298');
  assert.equal(normalizeBanId('148816992940272@lid'), '148816992940272');
  assert.equal(normalizeBanId('6287780424298'), '6287780424298');
  assert.equal(normalizeBanId(''), '');
  console.log('  ✓ id normalisation collapses phone, device-suffixed and LID forms');
}

// -- matching --------------------------------------------------------------
{
  const ids = ['6287780424298', '148816992940272'];
  assert.equal(matchesBanId('6287780424298@s.whatsapp.net', ids), true);
  assert.equal(matchesBanId('148816992940272@lid', ids), true);
  assert.equal(matchesBanId('6287780424298:5@s.whatsapp.net', ids), true);
  assert.equal(matchesBanId('6289999999999@s.whatsapp.net', ids), false);
  assert.equal(matchesBanId('', ids), false);
  console.log('  ✓ matching hits every known id form and misses strangers');
}

// -- add / find / persist / reload ----------------------------------------
{
  const file = path.join(tmp, 'banned.json');
  const ban = createBanList({ file, noticeCooldownMs: 1000 });

  assert.equal(ban.isBanned('6287780424298'), false);

  const added = ban.add({ name: 'khansus morning star', ids: ['6287780424298', '148816992940272'], note: 'test' });
  assert.equal(added.name, 'khansus morning star');
  assert.equal(ban.isBanned('6287780424298@s.whatsapp.net'), true);
  assert.equal(ban.isBanned('148816992940272@lid'), true);
  assert.equal(ban.find('6287780424298').name, 'khansus morning star');

  // Re-adding merges instead of duplicating.
  ban.add({ ids: ['6287780424298'] });
  assert.equal(ban.list().length, 1, 're-adding the same id must not duplicate');

  // A second person is a separate entry.
  ban.add({ name: 'khansus Morningstar', ids: ['6282316349202', '148369745920243'] });
  assert.equal(ban.list().length, 2);

  // Persisted + reloaded from disk.
  const reloaded = createBanList({ file });
  assert.equal(reloaded.list().length, 2);
  assert.equal(reloaded.isBanned('6282316349202'), true);
  console.log('  ✓ add/find/persist/reload, merge on duplicate, two entries');
}

// -- notice cooldown -------------------------------------------------------
{
  const file = path.join(tmp, 'cooldown.json');
  const ban = createBanList({ file, noticeCooldownMs: 1000 });
  ban.add({ name: 'x', ids: ['628111'] });

  const t0 = 1_000_000;
  assert.equal(ban.shouldNotify('chatA', t0), true, 'first notice fires');
  assert.equal(ban.shouldNotify('chatA', t0 + 500), false, 'within cooldown is suppressed');
  assert.equal(ban.shouldNotify('chatA', t0 + 1500), true, 'after cooldown fires again');
  assert.equal(ban.shouldNotify('chatB', t0 + 600), true, 'a different chat has its own timer');
  console.log('  ✓ notice fires once per cooldown per chat, independent across chats');
}

// -- remove ----------------------------------------------------------------
{
  const file = path.join(tmp, 'remove.json');
  const ban = createBanList({ file });
  ban.add({ name: 'a', ids: ['628111'] });
  ban.add({ name: 'b', ids: ['628222'] });
  assert.equal(ban.remove('628111'), 1);
  assert.equal(ban.isBanned('628111'), false);
  assert.equal(ban.list().length, 1);
  assert.equal(ban.remove('628999'), 0, 'removing a non-banned id is a no-op');
  console.log('  ✓ remove drops the entry and leaves the rest');
}

// -- tolerant load (corrupt / alternate shape) -----------------------------
{
  const file = path.join(tmp, 'corrupt.json');
  writeFileSync(file, '{not json');
  const ban = createBanList({ file });
  assert.equal(ban.list().length, 0, 'corrupt file loads as empty, never throws');
  assert.equal(ban.isBanned('628111'), false);
  console.log('  ✓ corrupt file degrades to an empty list');
}

rmSync(tmp, { recursive: true, force: true });
console.log('\n✅ All ban_list tests passed.');
