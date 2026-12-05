/**
 * Unit tests for mention gating — pure, no I/O.
 * Run: node mention_gate.test.mjs
 *
 * WHY THIS EXISTS
 * ---------------
 * Two real regressions, in order:
 *
 * 1. A group member tagged two OTHER PEOPLE ("@Deniar @Fachri ready teu
 *    akustikan ayn?") and the assistant answered with a full reply as if it had
 *    been summoned.
 *
 * 2. Worse: because the bot runs as a LINKED DEVICE of the owner's own account,
 *    the owner's LID (99179921686567) IS the bot's LID. So the fix in (1) —
 *    "match the bot's own JID/LID" — still fired whenever anyone tagged PAHRI
 *    ("@99179921686567 cuy"), and the assistant answered again.
 *
 * The rule that holds in companion-device mode: in a GROUP, the only mention
 * that wakes the assistant is the literal "@jarvis" DISPLAY HANDLE. The owner's
 * number/LID are PEOPLE being tagged, not the bot. These tests lock that in.
 */
import assert from 'node:assert/strict';

import { isDirectBotCommand, isBotHandleMentioned } from './bridge_helpers.js';

let passed = 0;
function ok(cond, label) {
  assert.ok(cond, label);
  passed += 1;
}

// ------------------------------------------------- "@jarvis" or "jarvis" handle
ok(isBotHandleMentioned('@jarvis tolong') === true, 'literal @jarvis wakes the bot');
ok(isBotHandleMentioned('@jarvis') === true, 'a bare @jarvis wakes the bot');
ok(isBotHandleMentioned('jarvis') === true, 'bare jarvis without @ wakes the bot');
ok(isBotHandleMentioned('Jarvis') === true, 'bare Jarvis case-insensitive without @ wakes the bot');
ok(isBotHandleMentioned('kamu bisa liat pp grup ini ga? @jarvis') === true, 'a trailing @jarvis wakes the bot');
ok(isBotHandleMentioned('kamu bisa liat pp grup ini ga? jarvis') === true, 'a trailing jarvis wakes the bot');
ok(isBotHandleMentioned('@JARVIS halo') === true, 'the handle is case-insensitive');
ok(isBotHandleMentioned('@jarvisfoo') === false, 'a longer word is not the handle');
ok(isBotHandleMentioned('jarvisfoo') === false, 'a longer word without @ is not the handle');
ok(isBotHandleMentioned('email jarvis@example.com') === false, 'an email address is not the handle');
ok(isBotHandleMentioned('eh jarvis bantuin') === true, 'name without @ wakes the bot');

// ------------------------------------------- tagging the OWNER is NOT the bot
// The owner's LID renders as a raw number tag in the message text. This is the
// exact regression: it must NOT wake the assistant.
ok(
  isBotHandleMentioned('@99179921686567 cuy') === false,
  'tagging the owner LID does not wake the bot',
);
ok(
  isBotHandleMentioned('@99179921686567 kirim mass') === false,
  'tagging the owner LID with a request does not wake the bot',
);
ok(
  isBotHandleMentioned('@99179921686567 info beb') === false,
  'tagging the owner LID (info) does not wake the bot',
);
ok(
  isBotHandleMentioned('berarti @99179921686567 minta tolong buatin deskripsi') === false,
  'an owner tag inside a longer sentence does not wake the bot',
);

// ----------------------------------------------------- tagging OTHER members
ok(
  isBotHandleMentioned('@12919379099705 @99179921686567 ready teu akustikan ayn?') === false,
  'tagging two human members does not wake the bot',
);
ok(isBotHandleMentioned('@Deniar ready?') === false, 'tagging a named human does not wake the bot');
ok(isBotHandleMentioned('ready teu akustikan ayn?') === false, 'plain chat does not wake the bot');
ok(isBotHandleMentioned('') === false, 'empty text does not wake the bot');
ok(isBotHandleMentioned(null) === false, 'null text does not wake the bot');
ok(isBotHandleMentioned(undefined) === false, 'undefined text does not wake the bot');

// ---------------------------------------------------------------- commands
ok(isDirectBotCommand('!play lagu') === true, '! prefix is a direct command');
ok(isDirectBotCommand('.help') === true, '. prefix is a direct command');
ok(isDirectBotCommand('/start') === true, '/ prefix is a direct command');
ok(isDirectBotCommand('@jarvis tolong') === true, '@jarvis handle is a direct command');
ok(isDirectBotCommand('ready teu akustikan ayn?') === false, 'plain chat is not a command');
ok(isDirectBotCommand('@Deniar ready?') === false, 'tagging a human is not a command');
ok(isDirectBotCommand('!') === false, 'a bare prefix with no command is not a command');

console.log(`mention_gate.test.mjs — ${passed} assertions passed ✓`);
