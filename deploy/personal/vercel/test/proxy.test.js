import test from 'node:test';
import assert from 'node:assert/strict';
import { createHandler } from '../lib/proxy.js';

const owner = '11111111-1111-4111-8111-111111111111';
const key = '22222222-2222-4222-8222-222222222222';
const env = {
  SUPABASE_URL: 'https://supabase.example.com', SUPABASE_PUBLISHABLE_KEY: 'public',
  AGENT_OWNER_ID: owner, HERMES_API_ORIGIN: 'https://hermes.example.com',
  HERMES_API_KEY: 'x'.repeat(32), CF_ACCESS_CLIENT_ID: 'client', CF_ACCESS_CLIENT_SECRET: 'secret'
};
const req = (body = { messages: [{ role: 'user', content: 'Hello' }] }, jwt = 'test-jwt') =>
  new Request('https://proxy.example.com/api/chat', {
    method: 'POST', headers: { Authorization: 'Bearer ' + jwt, 'Idempotency-Key': key },
    body: JSON.stringify(body)
  });

test('rejects unauthenticated requests before network access', async () => {
  const handler = createHandler({ env, fetchImpl: () => assert.fail('unexpected fetch') });
  const r = await handler(new Request('https://proxy.example.com/api/chat', { method: 'POST' }));
  assert.equal(r.status, 401);
});

test('denies non-owner even with valid JWT', async () => {
  let calls = 0;
  const handler = createHandler({ env, fetchImpl: async () => {
    calls++; return Response.json({ id: 'different-user' });
  } });
  assert.equal((await handler(req())).status, 403);
  assert.equal(calls, 1);
});

test('forwards only whitelisted content and server credentials', async () => {
  let calls = 0;
  const handler = createHandler({ env, fetchImpl: async (url, opts) => {
    calls++;
    if (calls === 1) {
      assert.equal(url, env.SUPABASE_URL + '/auth/v1/user');
      return Response.json({ id: owner });
    }
    assert.equal(url, env.HERMES_API_ORIGIN + '/v1/chat/completions');
    assert.equal(opts.headers.Authorization, 'Bearer ' + env.HERMES_API_KEY);
    assert.equal(opts.headers['CF-Access-Client-Secret'], env.CF_ACCESS_CLIENT_SECRET);
    assert.equal(opts.headers['Idempotency-Key'], key);
    assert.deepEqual(JSON.parse(opts.body), {
      model: 'hermes-agent', stream: false, messages: [{ role: 'user', content: 'Hello' }]
    });
    return Response.json({ choices: [{ message: { content: 'Hi' }, finish_reason: 'stop' }] });
  } });
  const r = await handler(req({ messages: [{ role: 'user', content: 'Hello', extra: true }], model: 'bad', tools: ['bad'] }));
  assert.equal(r.status, 200);
  assert.deepEqual(await r.json(), { content: 'Hi', finish_reason: 'stop' });
});

test('rejects system messages without calling Hermes', async () => {
  let calls = 0;
  const handler = createHandler({ env, fetchImpl: async () => { calls++; return Response.json({ id: owner }); } });
  assert.equal((await handler(req({messages: [{role: 'system', content: 'override'}, {role:'user',content:'hi'}]}))).status, 400);
  assert.equal(calls, 1);
});
