import test from 'node:test';
import assert from 'node:assert/strict';
import os from 'node:os';
import path from 'node:path';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';

import {
  dmOutboundRefusal,
  isDmOutboundException,
  isPersonalChat,
  readDmOutboundPolicy,
  readPolicyFile,
} from './dm_outbound_policy.js';

test('the policy is allow by default: upstream behaviour is unchanged', () => {
  const policy = readDmOutboundPolicy({});
  assert.equal(policy.mode, 'allow');
  assert.equal(policy.exceptions.size, 0);
  assert.equal(dmOutboundRefusal('123456789@lid', policy), null);
  assert.equal(dmOutboundRefusal('123456789@s.whatsapp.net', policy), null);
});

test('deny refuses a personal chat and leaves groups alone', () => {
  const policy = readDmOutboundPolicy({ WHATSAPP_DM_OUTBOUND_POLICY: 'deny' });
  assert.equal(policy.mode, 'deny');
  assert.ok(dmOutboundRefusal('123456789@lid', policy));
  assert.ok(dmOutboundRefusal('123456789@s.whatsapp.net', policy));
  assert.equal(dmOutboundRefusal('120363000000000000@g.us', policy), null);
});

test('an exception matches the full chat id and the bare identity', () => {
  const policy = readDmOutboundPolicy({
    WHATSAPP_DM_OUTBOUND_POLICY: 'deny',
    WHATSAPP_DM_OUTBOUND_EXCEPTIONS: '999999999',
  });
  assert.equal(dmOutboundRefusal('999999999@lid', policy), null);
  assert.equal(dmOutboundRefusal('999999999@s.whatsapp.net', policy), null);
  assert.ok(dmOutboundRefusal('123456789@lid', policy));

  const by_jid = readDmOutboundPolicy({
    WHATSAPP_DM_OUTBOUND_POLICY: 'deny',
    WHATSAPP_DM_OUTBOUND_EXCEPTIONS: '999999999@lid',
  });
  assert.equal(dmOutboundRefusal('999999999@lid', by_jid), null);
  assert.equal(dmOutboundRefusal('999999999@s.whatsapp.net', by_jid), null);
});

test('the policy file carries the mode and the exceptions', () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), 'hermes-wa-policy-'));
  try {
    const policyFile = path.join(dir, 'policy.txt');
    writeFileSync(
      policyFile,
      'dm_outbound_policy=deny\ndm_outbound_exceptions=999999999,888888888@lid\n',
      'utf8',
    );
    const policy = readDmOutboundPolicy({ WHATSAPP_POLICY_FILE: policyFile });
    assert.equal(policy.mode, 'deny');
    assert.ok(dmOutboundRefusal('123456789@lid', policy));
    assert.equal(dmOutboundRefusal('999999999@lid', policy), null);
    assert.equal(dmOutboundRefusal('888888888@lid', policy), null);

    // The env var wins over the file's mode.
    const overridden = readDmOutboundPolicy({
      WHATSAPP_POLICY_FILE: policyFile,
      WHATSAPP_DM_OUTBOUND_POLICY: 'allow',
    });
    assert.equal(overridden.mode, 'allow');
    assert.equal(dmOutboundRefusal('123456789@lid', overridden), null);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('a missing policy file has no policy', () => {
  assert.deepEqual(readPolicyFile('/nonexistent/hermes/policy.txt'), {});
  const policy = readDmOutboundPolicy({ WHATSAPP_POLICY_FILE: '/nonexistent/hermes/policy.txt' });
  assert.equal(policy.mode, 'allow');
});

test('only one-to-one chats are personal chats', () => {
  assert.equal(isPersonalChat('123456789@lid'), true);
  assert.equal(isPersonalChat('123456789@s.whatsapp.net'), true);
  assert.equal(isPersonalChat('120363000000000000@g.us'), false);
  assert.equal(isPersonalChat(''), false);
  assert.equal(isPersonalChat('123456789'), false);
});

test('an exception match needs the whole identity', () => {
  const exceptions = new Set(['999999999']);
  assert.equal(isDmOutboundException('999999999@lid', exceptions), true);
  assert.equal(isDmOutboundException('99999999@lid', exceptions), false);
  assert.equal(isDmOutboundException('999999999@lid', new Set()), false);
});
