/**
 * Unit tests for saved-contact detection AND name->number resolution.
 * Run: node saved_contacts.test.mjs
 */

import assert from 'assert';
import { mkdtempSync, rmSync, writeFileSync } from 'fs';
import { tmpdir } from 'os';
import path from 'path';

import {
  createContactBook,
  contactIdentifiers,
  contactSendJid,
  isSavedContact,
  matchContacts,
  normalizeContactId,
  toJid,
} from './saved_contacts.js';

let passed = 0;
function test(name, fn) {
  try {
    fn();
    console.log(`  ✓ ${name}`);
    passed++;
  } catch (err) {
    console.error(`  ✗ ${name}\n    ${err.message}`);
    process.exitCode = 1;
  }
}

console.log('saved_contacts.js');

// ---- normalizeContactId -----------------------------------------------------

test('strips device suffix and jid/lid tail', () => {
  assert.strictEqual(normalizeContactId('628111:12@s.whatsapp.net'), '628111');
  assert.strictEqual(normalizeContactId('999@lid'), '999');
  assert.strictEqual(normalizeContactId('628111'), '628111');
});

test('empty-ish input normalises to empty string', () => {
  for (const bad of [undefined, null, '', '  ']) {
    assert.strictEqual(normalizeContactId(bad), '');
  }
});

// ---- toJid / contactSendJid -------------------------------------------------

test('toJid turns a bare number into a phone JID', () => {
  assert.strictEqual(toJid('628111'), '628111@s.whatsapp.net');
  assert.strictEqual(toJid('+62 811-1'), '628111@s.whatsapp.net');
});

test('toJid keeps an explicit server and strips a device suffix', () => {
  assert.strictEqual(toJid('999@lid'), '999@lid');
  assert.strictEqual(toJid('628111:5@s.whatsapp.net'), '628111@s.whatsapp.net');
});

test('toJid maps junk to empty string', () => {
  for (const bad of ['', '   ', 'abc', null, undefined]) {
    assert.strictEqual(toJid(bad), '');
  }
});

test('contactSendJid prefers the real phone JID over the LID', () => {
  assert.strictEqual(
    contactSendJid({ id: '999@lid', lid: '999@lid', phoneNumber: '628111' }),
    '628111@s.whatsapp.net',
  );
  assert.strictEqual(contactSendJid({ id: '999@lid' }), '999@lid');
  assert.strictEqual(contactSendJid({}), '');
});

// ---- isSavedContact ---------------------------------------------------------

test('a contact with an address-book name counts as saved', () => {
  assert.strictEqual(isSavedContact({ id: '628111@lid', name: 'Azwir' }), true);
});

test('a contact with a blank name is NOT saved', () => {
  assert.strictEqual(isSavedContact({ id: '628111@lid', name: '' }), false);
  assert.strictEqual(isSavedContact({ id: '628111@lid', name: '   ' }), false);
});

test('notify (self-chosen name) does NOT mean saved', () => {
  assert.strictEqual(isSavedContact({ id: '628111@lid', notify: 'Someone' }), false);
});

test('junk input is not saved', () => {
  for (const bad of [null, undefined, 'x', 42]) {
    assert.strictEqual(isSavedContact(bad), false);
  }
});

// ---- contactIdentifiers -----------------------------------------------------

test('collects id, lid and phoneNumber, deduplicated', () => {
  const ids = contactIdentifiers({ id: '628111@s.whatsapp.net', lid: '999@lid', phoneNumber: '628111' });
  assert.deepStrictEqual(ids.sort(), ['628111', '999'].sort());
});

test('missing identifiers are skipped', () => {
  assert.deepStrictEqual(contactIdentifiers({ id: '628111@lid' }), ['628111']);
  assert.deepStrictEqual(contactIdentifiers({}), []);
});

// ---- matchContacts (the "don't send to the wrong person" rule) --------------

const BOOK = [
  { name: 'a rakha feb', jid: '628111@s.whatsapp.net' },
  { name: 'Rakha Hidayat', jid: '628222@s.whatsapp.net' },
  { name: 'Azwir', jid: '628333@s.whatsapp.net' },
  { name: 'a', jid: '628444@s.whatsapp.net' },
];

test('exact name match wins outright', () => {
  const m = matchContacts(BOOK, 'a rakha feb');
  assert.strictEqual(m.length, 1);
  assert.strictEqual(m[0].jid, '628111@s.whatsapp.net');
});

test('an exact hit is never outvoted by fuzzier partial hits', () => {
  const m = matchContacts(BOOK, 'Azwir');
  assert.strictEqual(m.length, 1);
  assert.strictEqual(m[0].name, 'Azwir');
});

test('a prefix match beats a mid-string match', () => {
  const m = matchContacts(BOOK, 'rakha');
  // Both "a rakha feb" (contains) and "Rakha Hidayat" (starts-with) match;
  // starts-with is the better tier, so only that one survives.
  assert.deepStrictEqual(m.map((c) => c.name), ['Rakha Hidayat']);
});

test('genuinely ambiguous ties are returned together, never silently picked', () => {
  const book = [
    { name: 'Budi Santoso', jid: '1@s.whatsapp.net' },
    { name: 'Budi Hartono', jid: '2@s.whatsapp.net' },
  ];
  const m = matchContacts(book, 'budi');
  assert.strictEqual(m.length, 2, 'both must surface so the caller can ask');
});

test('a 1-char contact name cannot swallow every query', () => {
  // "a" must not match "a rakha feb" via query-contains-name.
  const m = matchContacts(BOOK, 'a rakha feb');
  assert.deepStrictEqual(m.map((c) => c.name), ['a rakha feb']);
});

test('no match returns an empty list, not everything', () => {
  assert.deepStrictEqual(matchContacts(BOOK, 'zzzz'), []);
  assert.deepStrictEqual(matchContacts(BOOK, ''), []);
  assert.deepStrictEqual(matchContacts(BOOK, '   '), []);
});

test('matching is case- and whitespace-insensitive', () => {
  assert.strictEqual(matchContacts(BOOK, '  AZWIR  ').length, 1);
});

// ---- contactBook ------------------------------------------------------------

test('a saved contact is found under both its lid and its number', () => {
  const cb = createContactBook({});
  cb.ingest([{ id: '628111@s.whatsapp.net', lid: '999@lid', name: 'Azwir' }]);
  assert.strictEqual(cb.isSaved('999'), true, 'lid lookup');
  assert.strictEqual(cb.isSaved('628111'), true, 'number lookup');
  assert.strictEqual(cb.isSaved('628111@s.whatsapp.net'), true, 'jid lookup');
});

test('an unknown number is not saved', () => {
  const cb = createContactBook({});
  cb.ingest([{ id: '628111@lid', name: 'Azwir' }]);
  assert.strictEqual(cb.isSaved('628999'), false);
  assert.strictEqual(cb.isSaved(''), false);
  assert.strictEqual(cb.isSaved(undefined), false);
});

test('nameless contacts never enter the book', () => {
  const cb = createContactBook({});
  cb.ingest([{ id: '628111@lid', name: '' }, { id: '628222@lid' }]);
  assert.strictEqual(cb.size(), 0);
  assert.deepStrictEqual(cb.list(), []);
});

test('ingest accepts a single contact object, not just an array', () => {
  const cb = createContactBook({});
  cb.ingest({ id: '628111@lid', name: 'Azwir' });
  assert.strictEqual(cb.isSaved('628111'), true);
});

test('THE FIX: a name resolves to a sendable JID', () => {
  const cb = createContactBook({});
  cb.ingest([{ id: '628111@s.whatsapp.net', lid: '999@lid', name: 'a rakha feb' }]);
  const m = cb.resolve('a rakha feb');
  assert.strictEqual(m.length, 1);
  assert.strictEqual(m[0].name, 'a rakha feb');
  assert.strictEqual(m[0].jid, '628111@s.whatsapp.net', 'phone JID, not the LID');
});

test('an LID-only contact still resolves to a sendable JID', () => {
  const cb = createContactBook({});
  cb.ingest([{ id: '999@lid', name: 'Iqbal' }]);
  const m = cb.resolve('iqbal');
  assert.strictEqual(m.length, 1);
  assert.strictEqual(m[0].jid, '999@lid');
});

test('a renamed contact updates instead of duplicating', () => {
  const cb = createContactBook({});
  cb.ingest([{ id: '628111@s.whatsapp.net', name: 'Rakha' }]);
  cb.ingest([{ id: '628111@s.whatsapp.net', name: 'a rakha feb' }]);
  assert.strictEqual(cb.list().length, 1);
  assert.strictEqual(cb.resolve('a rakha feb').length, 1);
});

test('the book survives a restart via the state file', () => {
  const dir = mkdtempSync(path.join(tmpdir(), 'contacts-'));
  try {
    const statePath = path.join(dir, 'c.json');
    createContactBook({ statePath }).ingest([{ id: '628111@lid', name: 'Azwir' }]);
    const reopened = createContactBook({ statePath });
    assert.strictEqual(reopened.isSaved('628111'), true);
    assert.strictEqual(reopened.resolve('azwir').length, 1, 'names survive too');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('a legacy state file with only numbers still loads (no crash)', () => {
  const dir = mkdtempSync(path.join(tmpdir(), 'contacts-'));
  try {
    const statePath = path.join(dir, 'c.json');
    writeFileSync(statePath, JSON.stringify({ saved: ['628111'] }), 'utf8');
    const cb = createContactBook({ statePath });
    assert.strictEqual(cb.isSaved('628111'), true);
    assert.deepStrictEqual(cb.list(), [], 'no names to offer yet');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('a corrupt state file degrades to empty, not a crash', () => {
  const dir = mkdtempSync(path.join(tmpdir(), 'contacts-'));
  try {
    const statePath = path.join(dir, 'c.json');
    writeFileSync(statePath, '{not json', 'utf8');
    const cb = createContactBook({ statePath });
    assert.strictEqual(cb.size(), 0);
    assert.strictEqual(cb.isSaved('628111'), false);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});


// ---- nameFor (who am I talking to?) ----------------------------------------

test('nameFor finds the saved name from the phone number', () => {
  const cb = createContactBook({});
  cb.ingest([{ id: '6285161485608@s.whatsapp.net', lid: '260966575034541@lid', name: 'Ajib IF 24' }]);
  assert.strictEqual(cb.nameFor('6285161485608@s.whatsapp.net'), 'Ajib IF 24');
  assert.strictEqual(cb.nameFor('6285161485608'), 'Ajib IF 24');
});

test('nameFor finds the same contact via its LID', () => {
  const cb = createContactBook({});
  cb.ingest([{ id: '6285161485608@s.whatsapp.net', lid: '260966575034541@lid', name: 'Ajib IF 24' }]);
  assert.strictEqual(cb.nameFor('260966575034541@lid'), 'Ajib IF 24');
  assert.strictEqual(cb.nameFor('260966575034541'), 'Ajib IF 24');
});

test('nameFor never invents a name for an unknown number', () => {
  const cb = createContactBook({});
  cb.ingest([{ id: '6285161485608@s.whatsapp.net', name: 'Ajib IF 24' }]);
  assert.strictEqual(cb.nameFor('6289999999999'), '');
  assert.strictEqual(cb.nameFor(''), '');
  assert.strictEqual(cb.nameFor(undefined), '');
});

console.log(`\n✅ saved_contacts: ${passed} assertions passed.`);
