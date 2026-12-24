import test from 'node:test';
import assert from 'node:assert/strict';

import {
  parseNewsletterLookup,
  summarizeNewsletterMetadata,
  withViewerRole,
} from './newsletter_metadata.js';

const CODE = '0029VaAbCdEfGhIjKlMnOp1Q';

test('invite code is accepted as-is', () => {
  assert.deepEqual(parseNewsletterLookup({ invite: CODE }), { type: 'invite', key: CODE });
});

test('channel invite URL is reduced to its code', () => {
  for (const url of [
    `https://whatsapp.com/channel/${CODE}`,
    `https://www.whatsapp.com/channel/${CODE}/`,
    `https://whatsapp.com/channel/${CODE}?utm_source=x`,
  ]) {
    assert.deepEqual(parseNewsletterLookup({ invite: url }), { type: 'invite', key: CODE });
  }
});

test('newsletter JID is accepted', () => {
  assert.deepEqual(
    parseNewsletterLookup({ jid: '120363123456789012@newsletter' }),
    { type: 'jid', key: '120363123456789012@newsletter' },
  );
});

test('invalid or ambiguous lookups are rejected', () => {
  for (const query of [
    {},
    { invite: '' },
    { invite: 'short' },
    { invite: 'https://evil.example/channel/' + CODE },
    { invite: CODE + '/../x' },
    { jid: '120363123456789012@g.us' },
    { jid: '15550001111@s.whatsapp.net' },
    { invite: CODE, jid: '120363123456789012@newsletter' },
    { invite: ['a', 'b'] },
  ]) {
    assert.ok(parseNewsletterLookup(query).error, JSON.stringify(query));
  }
});

test('raw WMex metadata is summarized with the viewer role', () => {
  const summary = summarizeNewsletterMetadata({
    id: '120363123456789012@newsletter',
    state: { type: 'ACTIVE' },
    thread_metadata: {
      name: { text: 'Example Channel' },
      invite: CODE,
      verification: 'UNVERIFIED',
      subscribers_count: '42',
    },
    viewer_metadata: { mute: 'OFF', role: 'admin' },
  });
  assert.deepEqual(summary, {
    id: '120363123456789012@newsletter',
    name: 'Example Channel',
    invite: CODE,
    verification: 'UNVERIFIED',
    subscribers: 42,
    state: 'ACTIVE',
    role: 'ADMIN',
    canPublish: true,
  });
});

test('only OWNER and ADMIN can publish', () => {
  const base = { id: '120363123456789012@newsletter' };
  assert.equal(summarizeNewsletterMetadata({ ...base, viewer_metadata: { role: 'OWNER' } }).canPublish, true);
  assert.equal(summarizeNewsletterMetadata({ ...base, viewer_metadata: { role: 'SUBSCRIBER' } }).canPublish, false);
  assert.equal(summarizeNewsletterMetadata({ ...base, viewer_metadata: { role: 'GUEST' } }).canPublish, false);
  const unknown = summarizeNewsletterMetadata(base);
  assert.equal(unknown.role, null);
  assert.equal(unknown.canPublish, false);
});

test('flat (typed) metadata shape is summarized too', () => {
  const summary = summarizeNewsletterMetadata({
    id: '120363123456789012@newsletter',
    name: 'Flat',
    invite: CODE,
    subscribers: 7,
  });
  assert.equal(summary.name, 'Flat');
  assert.equal(summary.subscribers, 7);
  assert.equal(summary.role, null);
});

test('missing or malformed metadata yields null', () => {
  assert.equal(summarizeNewsletterMetadata(null), null);
  assert.equal(summarizeNewsletterMetadata({}), null);
  assert.equal(summarizeNewsletterMetadata({ id: 5 }), null);
});

test('viewer role from a JID lookup is merged into an invite lookup', () => {
  const invite = summarizeNewsletterMetadata({ id: '120363123456789012@newsletter', thread_metadata: { invite: CODE } });
  const byJid = summarizeNewsletterMetadata({ id: '120363123456789012@newsletter', viewer_metadata: { role: 'ADMIN' } });
  const merged = withViewerRole(invite, byJid);
  assert.equal(merged.role, 'ADMIN');
  assert.equal(merged.canPublish, true);
  assert.equal(merged.invite, CODE);
});

test('a JID lookup for another channel or a known role is ignored', () => {
  const invite = summarizeNewsletterMetadata({ id: '120363123456789012@newsletter' });
  const other = summarizeNewsletterMetadata({ id: '999990000011111@newsletter', viewer_metadata: { role: 'ADMIN' } });
  assert.equal(withViewerRole(invite, other).role, null);
  assert.equal(withViewerRole(invite, null).canPublish, false);
  const known = summarizeNewsletterMetadata({ id: '120363123456789012@newsletter', viewer_metadata: { role: 'SUBSCRIBER' } });
  assert.equal(withViewerRole(known, other).role, 'SUBSCRIBER');
});
