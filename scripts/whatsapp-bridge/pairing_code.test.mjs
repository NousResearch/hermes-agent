import test from 'node:test';
import assert from 'node:assert/strict';

import { formatPairingCode, normalizePairingPhone } from './pairing_code.js';

test('a pasted international number becomes the digits Baileys expects', () => {
  for (const raw of ['+15551234567', '15551234567', ' +1 (555) 123-4567 ', '+1.555.123.4567']) {
    assert.deepEqual(normalizePairingPhone(raw), { digits: '15551234567' }, raw);
  }
  // E.164 allows short national numbers, e.g. Niue (+683) with four digits.
  assert.deepEqual(normalizePairingPhone('+6834001'), { digits: '6834001' });
});

test('a number without a usable country code is refused', () => {
  for (const raw of ['', undefined, '+015551234567', '0015551234567', '555123', '+1555123456789012', '+1555abc4567']) {
    assert.match(normalizePairingPhone(raw).error || '', /international format/, String(raw));
  }
});

test('a pairing code shows as two groups of four', () => {
  assert.equal(formatPairingCode('abcdefgh'), 'ABCD-EFGH');
  assert.equal(formatPairingCode('ABCD-EFGH'), 'ABCD-EFGH');
  assert.equal(formatPairingCode('abc'), 'ABC');
});
