/**
 * Unit tests for owner_commands.js — pure parsing, no I/O.
 * Run: node owner_commands.test.mjs
 */
import assert from 'node:assert/strict';

import {
  parseOwnerBanCommand,
  extractNumberTargets,
  extractReason,
  buildOwnerCommandReply,
  buildBanListReply,
} from './owner_commands.js';

// -- parse: verbs & prefixes ----------------------------------------------
{
  assert.deepEqual(parseOwnerBanCommand('!ban @6287780424298'), { action: 'ban', rest: '@6287780424298' });
  assert.deepEqual(parseOwnerBanCommand('!unban @6287780424298'), { action: 'unban', rest: '@6287780424298' });
  assert.deepEqual(parseOwnerBanCommand('!bans'), { action: 'bans', rest: '' });
  assert.deepEqual(parseOwnerBanCommand('#ban 6287780424298 spam'), { action: 'ban', rest: '6287780424298 spam' });
  console.log('  ✓ parses !ban / !unban / !bans and # prefix');
}

// -- parse: `!unban` must not be read as `!ban` ----------------------------
{
  const r = parseOwnerBanCommand('!unban @6287780424298');
  assert.equal(r.action, 'unban', 'unban must win over ban');
  console.log('  ✓ longest verb wins (unban ≠ ban)');
}

// -- parse: case, spacing, separators --------------------------------------
{
  assert.equal(parseOwnerBanCommand('  !BAN   @6287 ').action, 'ban');
  assert.equal(parseOwnerBanCommand('!ban: @6287').action, 'ban');
  assert.equal(parseOwnerBanCommand('!ban,@6287').action, 'ban');
  assert.equal(parseOwnerBanCommand('!ban - @6287').rest, '@6287');
  console.log('  ✓ case-insensitive, tolerant of spacing and separators');
}

// -- parse: non-commands return null ---------------------------------------
{
  assert.equal(parseOwnerBanCommand('halo'), null);
  assert.equal(parseOwnerBanCommand('/ban @6287'), null, '/ is NOT an owner prefix (media commands use it)');
  assert.equal(parseOwnerBanCommand('.ban @6287'), null);
  assert.equal(parseOwnerBanCommand('!banned'), null, '!banned is not !ban');
  assert.equal(parseOwnerBanCommand(''), null);
  assert.equal(parseOwnerBanCommand(null), null);
  console.log('  ✓ rejects non-commands, / and . prefixes, and near-miss words');
}

// -- number extraction -----------------------------------------------------
{
  assert.deepEqual(extractNumberTargets('6287780424298'), ['6287780424298']);
  assert.deepEqual(extractNumberTargets('@6287780424298 spam banget'), ['6287780424298']);
  assert.deepEqual(extractNumberTargets('6287780424298 dan 6282316349202'), ['6287780424298', '6282316349202']);
  assert.deepEqual(extractNumberTargets('6287780424298 6287780424298'), ['6287780424298'], 'dedupes');
  assert.deepEqual(extractNumberTargets('nggak ada nomor'), []);
  assert.deepEqual(extractNumberTargets('1234'), [], 'short digit runs are not phone numbers');
  console.log('  ✓ extracts and dedupes phone-like digit runs, ignores short ones');
}

// -- reason extraction -----------------------------------------------------
{
  assert.equal(extractReason('@6287780424298 spam terus'), 'spam terus');
  assert.equal(extractReason('6287780424298 ngeyel'), 'ngeyel');
  assert.equal(extractReason('@6287780424298'), '');
  assert.equal(extractReason(''), '');
  console.log('  ✓ strips tags/numbers to leave a clean reason');
}

// -- reply builders --------------------------------------------------------
{
  const ok = buildOwnerCommandReply('ban', [{ name: 'khansus', ids: ['6287780424298'] }], 2);
  assert.match(ok, /khansus/);
  assert.match(ok, /di-ban/);
  assert.match(ok, /Total yang lagi di-ban: 2/);

  const un = buildOwnerCommandReply('unban', [{ name: 'khansus', ids: ['6287780424298'] }], 1);
  assert.match(un, /di-unban/);

  const empty = buildOwnerCommandReply('ban', [], 0);
  assert.match(empty, /Nggak ada target/);

  assert.match(buildBanListReply([]), /Nggak ada yang lagi di-ban/);
  const list = buildBanListReply([{ name: 'a', ids: ['6281'] }, { name: 'b', ids: ['6282'] }]);
  assert.match(list, /Yang lagi di-ban \(2\)/);
  assert.match(list, /6281/);
  console.log('  ✓ confirmation and listing wording');
}

console.log('\n✅ All owner_commands tests passed.');
