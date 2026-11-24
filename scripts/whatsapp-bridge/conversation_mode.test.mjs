/**
 * Tests for conversation_mode.js — the EXPLICITLY-activated fast-reply window.
 * Run: node conversation_mode.test.mjs
 */

import assert from 'node:assert/strict';
import { isActivation, createConversationMode, normalizeChatKey } from './conversation_mode.js';

let pass = 0;
let fail = 0;
function t(name, fn) {
  try {
    fn();
    pass += 1;
    console.log(`  ✓ ${name}`);
  } catch (err) {
    fail += 1;
    console.log(`  ✗ ${name} — ${err.message}`);
  }
}

let clock = 1_000_000;
const now = () => clock;

// ── normalizeChatKey ─────────────────────────────────────────────────────────
t('normalizeChatKey strips the device suffix', () => {
  assert.equal(normalizeChatKey('209572929269985:21@lid'), '209572929269985@lid');
  assert.equal(normalizeChatKey('209572929269985@lid'), '209572929269985@lid');
  assert.equal(normalizeChatKey('62811:5@s.whatsapp.net'), '62811@s.whatsapp.net');
  assert.equal(normalizeChatKey(''), '');
  assert.equal(normalizeChatKey(undefined), '');
});

// ── isActivation ─────────────────────────────────────────────────────────────
t('a leading ! activates', () => {
  assert.equal(isActivation('! halo', '!'), true);
  assert.equal(isActivation('!halo', '!'), true);
  assert.equal(isActivation('!', '!'), true);
});

t('a ! elsewhere in the text does NOT activate', () => {
  assert.equal(isActivation('halo!', '!'), false);
  assert.equal(isActivation('wah keren!', '!'), false);
});

t('a plain message does not activate', () => {
  assert.equal(isActivation('halo', '!'), false);
  assert.equal(isActivation('', '!'), false);
  assert.equal(isActivation(undefined, '!'), false);
});

t('the trigger is configurable', () => {
  assert.equal(isActivation('# halo', '#'), true);
  assert.equal(isActivation('# halo', '!'), false);
});

// ── createConversationMode ───────────────────────────────────────────────────
t('a plain message does NOT open the window', () => {
  clock = 1_000_000;
  const cm = createConversationMode({ now, windowMs: 120_000 });
  assert.equal(cm.observe('a@s.whatsapp.net', { body: 'halo' }, 15_000), null);
  assert.equal(cm.isOpen('a@s.whatsapp.net'), false);
});

t('an implicit quote of our own reply does NOT open the window (explicit only)', () => {
  clock = 1_000_000;
  const cm = createConversationMode({ now, windowMs: 120_000 });
  assert.equal(cm.observe('a@s.whatsapp.net', { body: 'oh oke', quotedMessageId: 'bot-1' }, 15_000), null);
  assert.equal(cm.isOpen('a@s.whatsapp.net'), false);
});

t('! opens the window and returns the short delay', () => {
  clock = 1_000_000;
  const cm = createConversationMode({ now, windowMs: 120_000 });
  assert.equal(cm.observe('a@s.whatsapp.net', { body: '! halo' }, 15_000), 15_000);
  assert.equal(cm.isOpen('a@s.whatsapp.net'), true);
});

t('while open, follow-ups get the short delay without needing ! again', () => {
  clock = 1_000_000;
  const cm = createConversationMode({ now, windowMs: 120_000 });
  cm.observe('a@s.whatsapp.net', { body: '! halo' }, 15_000);
  clock += 30_000;
  assert.equal(cm.observe('a@s.whatsapp.net', { body: 'oh oke' }, 15_000), 15_000);
});

t('the window SLIDES: an ongoing exchange keeps it open', () => {
  clock = 1_000_000;
  const cm = createConversationMode({ now, windowMs: 120_000 });
  cm.observe('a@s.whatsapp.net', { body: '! halo' }, 15_000);
  clock += 100_000;
  cm.observe('a@s.whatsapp.net', { body: 'oi' }, 15_000);
  clock += 100_000; // 200s after activation, but only 100s after the last message
  assert.equal(cm.isOpen('a@s.whatsapp.net'), true);
});

t('after the window expires a plain message falls back to the long debounce', () => {
  clock = 1_000_000;
  const cm = createConversationMode({ now, windowMs: 120_000 });
  cm.observe('a@s.whatsapp.net', { body: '! halo' }, 15_000);
  clock += 120_001;
  assert.equal(cm.observe('a@s.whatsapp.net', { body: 'masih di sana?' }, 15_000), null);
  assert.equal(cm.isOpen('a@s.whatsapp.net'), false);
});

t('windows are per chat', () => {
  clock = 1_000_000;
  const cm = createConversationMode({ now, windowMs: 120_000 });
  cm.observe('a@s.whatsapp.net', { body: '! halo' }, 15_000);
  assert.equal(cm.isOpen('b@s.whatsapp.net'), false);
  assert.equal(cm.observe('b@s.whatsapp.net', { body: 'hai' }, 15_000), null);
});

t('close() ends the window immediately', () => {
  clock = 1_000_000;
  const cm = createConversationMode({ now, windowMs: 120_000 });
  cm.observe('a@s.whatsapp.net', { body: '! halo' }, 15_000);
  cm.close('a@s.whatsapp.net');
  assert.equal(cm.isOpen('a@s.whatsapp.net'), false);
  assert.equal(cm.observe('a@s.whatsapp.net', { body: 'halo lagi' }, 15_000), null);
});

t('close() with no argument clears every chat', () => {
  clock = 1_000_000;
  const cm = createConversationMode({ now, windowMs: 120_000 });
  cm.observe('a@s.whatsapp.net', { body: '! satu' }, 15_000);
  cm.observe('b@s.whatsapp.net', { body: '! dua' }, 15_000);
  cm.close();
  assert.equal(cm.isOpen('a@s.whatsapp.net'), false);
  assert.equal(cm.isOpen('b@s.whatsapp.net'), false);
});

t('windowMs 0 disables the feature entirely', () => {
  clock = 1_000_000;
  const cm = createConversationMode({ now, windowMs: 0 });
  assert.equal(cm.observe('a@s.whatsapp.net', { body: '! halo' }, 15_000), null);
  assert.equal(cm.isOpen('a@s.whatsapp.net'), false);
});

t('remainingMs reports the time left, then 0', () => {
  clock = 1_000_000;
  const cm = createConversationMode({ now, windowMs: 120_000 });
  cm.observe('a@s.whatsapp.net', { body: '! halo' }, 15_000);
  assert.equal(cm.remainingMs('a@s.whatsapp.net'), 120_000);
  clock += 60_000;
  assert.equal(cm.remainingMs('a@s.whatsapp.net'), 60_000);
  clock += 60_001;
  assert.equal(cm.remainingMs('a@s.whatsapp.net'), 0);
});

t('a device-qualified JID maps to the same chat', () => {
  clock = 1_000_000;
  const cm = createConversationMode({ now, windowMs: 120_000 });
  cm.observe('209572929269985:21@lid', { body: '! halo' }, 15_000);
  assert.equal(cm.isOpen('209572929269985@lid'), true);
});

t('an empty chat id never opens a window', () => {
  clock = 1_000_000;
  const cm = createConversationMode({ now, windowMs: 120_000 });
  assert.equal(cm.observe('', { body: '! halo' }, 15_000), null);
  assert.equal(cm.openChats(), 0);
});

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail === 0 ? 0 : 1);
