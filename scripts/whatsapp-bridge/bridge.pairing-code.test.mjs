/**
 * Tests for the 8-digit pairing-code local patch:
 *  1. formatPairingCode normalization (XXXX-XXXX)
 *  2. createPairingCodeRequester guards (disabled / paired / bad phone /
 *     attempt cap / in-flight dedupe) and the success path
 *
 * Run: node --test bridge.pairing-code.test.mjs
 */

import { strict as assert } from 'node:assert';

import { formatPairingCode, createPairingCodeRequester } from './bridge_helpers.js';

// -- formatPairingCode --------------------------------------------------------

assert.equal(formatPairingCode('ABCD1234'), 'ABCD-1234');
assert.equal(formatPairingCode('abcd-1234'), 'ABCD-1234', 'lowercase + dash normalized');
assert.equal(formatPairingCode(' ab cd 12 34 '), 'ABCD-1234', 'whitespace stripped');
assert.equal(formatPairingCode('ABC123'), null, 'short codes rejected');
assert.equal(formatPairingCode('ABCD12345'), null, 'long codes rejected');
assert.equal(formatPairingCode(''), null);
assert.equal(formatPairingCode(null), null);
assert.equal(formatPairingCode(undefined), null);
assert.equal(formatPairingCode(12345678), '1234-5678', 'numeric input stringified');

// -- guards: never requests -----------------------------------------------------

{
  let calls = 0;
  const req = createPairingCodeRequester({
    enabled: false,
    phone: '6281234567890',
    requestCode: async () => { calls += 1; return 'ABCD1234'; },
  });
  assert.equal(await req.maybeRequest(null), null, 'disabled requester stays silent');
  assert.equal(calls, 0);
  assert.equal(req.attempts(), 0);
}

{
  let calls = 0;
  const req = createPairingCodeRequester({
    enabled: true,
    phone: '6281234567890',
    requestCode: async () => { calls += 1; return 'ABCD1234'; },
  });
  assert.equal(await req.maybeRequest({ id: '6281234567890@s.whatsapp.net' }), null, 'paired session never requests');
  assert.equal(calls, 0);
  assert.equal(req.attempts(), 0);
}

for (const badPhone of ['', '123', 'abc', null, undefined, '1234567890123456']) {
  let calls = 0;
  const req = createPairingCodeRequester({
    enabled: true,
    phone: badPhone,
    requestCode: async () => { calls += 1; return 'ABCD1234'; },
  });
  assert.equal(await req.maybeRequest(null), null, `implausible phone ${String(badPhone)} never requests`);
  assert.equal(calls, 0);
  assert.equal(req.exhausted(), true, 'implausible phone is exhausted so QR fallback can print');
}

{
  const req = createPairingCodeRequester({ enabled: true, phone: '6281234567890' });
  assert.equal(await req.maybeRequest(null), null, 'missing requestCode is a no-op, not a crash');
  assert.equal(req.exhausted(), true);
}

// -- success path -----------------------------------------------------------------

{
  const seen = [];
  const codes = [];
  const req = createPairingCodeRequester({
    enabled: true,
    phone: '+62 812-3456-7890',
    requestCode: async (phone) => { seen.push(phone); return 'wxyz9876'; },
    onCode: (code) => codes.push(code),
  });
  assert.equal(await req.maybeRequest(null), 'WXYZ-9876');
  assert.deepEqual(seen, ['6281234567890'], 'phone passed digits-only');
  assert.deepEqual(codes, ['WXYZ-9876'], 'onCode fires once with the formatted code');
  assert.equal(req.code(), 'WXYZ-9876');
  assert.equal(req.attempts(), 1);
  assert.equal(req.exhausted(), false);
  // QR events keep arriving after the code is minted; the live code must
  // not be voided by a second request.
  assert.equal(await req.maybeRequest(null), 'WXYZ-9876', 'second call returns the live code');
  assert.equal(seen.length, 1, 'no second request after success');
  assert.equal(codes.length, 1);
}

// -- failure, retry, exhaustion -----------------------------------------------------

{
  let calls = 0;
  const errors = [];
  const req = createPairingCodeRequester({
    enabled: true,
    phone: '6281234567890',
    requestCode: async () => { calls += 1; throw new Error('boom'); },
    onError: (err, attempt) => errors.push([err.message, attempt]),
  });
  assert.equal(await req.maybeRequest(null), null);
  assert.equal(await req.maybeRequest(null), null);
  assert.equal(req.exhausted(), false, 'two failures do not exhaust a 3-attempt budget');
  assert.equal(await req.maybeRequest(null), null);
  assert.equal(req.exhausted(), true, 'third failure exhausts the budget');
  assert.equal(await req.maybeRequest(null), null, 'exhausted requester stays silent');
  assert.equal(calls, 3, 'attempts capped at maxAttempts');
  assert.deepEqual(errors, [['boom', 1], ['boom', 2], ['boom', 3]]);
  assert.equal(req.code(), null);
}

{
  let calls = 0;
  const req = createPairingCodeRequester({
    enabled: true,
    phone: '6281234567890',
    maxAttempts: 3,
    requestCode: async () => { calls += 1; if (calls === 1) throw new Error('flaky'); return 'ABCD1234'; },
  });
  assert.equal(await req.maybeRequest(null), null, 'first attempt fails');
  assert.equal(await req.maybeRequest(null), 'ABCD-1234', 'retry on a later QR event succeeds');
  assert.equal(req.attempts(), 2);
}

{
  const errors = [];
  const req = createPairingCodeRequester({
    enabled: true,
    phone: '6281234567890',
    requestCode: async () => 'XYZ',
    onError: (err) => errors.push(err.message),
  });
  assert.equal(await req.maybeRequest(null), null, 'malformed code counts as a failed attempt');
  assert.equal(errors.length, 1);
  assert.equal(req.code(), null);
}

// -- in-flight dedupe -----------------------------------------------------------------

{
  let calls = 0;
  let release;
  const gate = new Promise((resolve) => { release = resolve; });
  const req = createPairingCodeRequester({
    enabled: true,
    phone: '6281234567890',
    requestCode: async () => { calls += 1; await gate; return 'ABCD1234'; },
  });
  const first = req.maybeRequest(null);
  const second = req.maybeRequest(null);
  release();
  assert.equal(await first, 'ABCD-1234');
  assert.equal(await second, 'ABCD-1234', 'concurrent call observes the same live code');
  assert.equal(calls, 1, 'concurrent QR events mint one code, not two');
}

console.log('bridge.pairing-code.test.mjs: all assertions passed');
