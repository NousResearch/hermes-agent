import assert from 'node:assert/strict';
import test from 'node:test';
import { NextRequest } from 'next/server';
import { proxy } from '../src/proxy.ts';

test('legacy articles move hosts, machine files stay put and articles negotiate Markdown', async () => {
  const legacy = 'hermes-agent.nousresearch.com';
  const article = '/docs/user-guide/cli';
  const request = (path, headers = {}) => proxy(new NextRequest(`https://${headers.host ?? 'hermesagent.com'}${path}`, { headers }));
  const moved = await request(`${article}?q=1`, { host: legacy });
  assert.equal(moved.status, 301);
  assert.equal(moved.headers.get('location'), 'https://hermesagent.com/docs/user-guide/cli?q=1');

  for (const file of ['sitemap.xml', 'zh-Hans/sitemap.xml', 'llms.txt', 'llms-full.txt']) {
    const response = await request(`/docs/${file}`, { host: legacy, accept: 'text/markdown' });
    assert.equal(response.headers.get('x-middleware-next'), '1', file);
  }
  for (const response of [await request(article, { accept: 'text/markdown' }), await request(`${article}.md`)]) {
    assert.equal(response.headers.get('x-middleware-rewrite'), 'https://hermesagent.com/docs/markdown/user-guide/cli');
  }
});
