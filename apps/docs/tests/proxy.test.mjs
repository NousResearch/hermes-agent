import assert from 'node:assert/strict';
import test from 'node:test';
import 'next/dist/server/node-environment-baseline.js';
import { unstable_getResponseFromNextConfig } from 'next/experimental/testing/server';
import { NextRequest } from 'next/server';
import { redirects } from '../redirects.mjs';
import { proxy } from '../src/proxy.ts';

async function assertRedirect(from, to) {
  const origin = 'https://hermesagent.com';
  const response = await unstable_getResponseFromNextConfig({ url: `${origin}${from}?q=1`, nextConfig: { redirects } });
  assert.equal(response.status, 301, from);
  assert.equal(response.headers.get('location'), `${origin}${to}?q=1`, from);
}

test('static export bookmarks redirect to the page without index.html', async () => {
  await assertRedirect('/docs/index.html', '/docs');
  await assertRedirect('/docs/zh-Hans/getting-started/installation/index.html', '/docs/zh-Hans/getting-started/installation');
  await assertRedirect('/docs/tr/getting-started/first-week/index.html', '/docs/tr/getting-started/first-week');
});

test('retired bundled skills redirect to their replacements in every locale', async () => {
  for (const docs of ['/docs', '/docs/zh-Hans', '/docs/tr']) {
    const skills = `${docs}/user-guide/skills`;
    const bundled = `${skills}/bundled`;
    for (const id of [
      'autonomous-ai-agents/autonomous-ai-agents-dynamic-workflow', 'creative/creative-ascii-art',
      'research/research-rss-feeds', 'social-media/social-media-reddit-reading',
    ]) {
      await assertRedirect(`${bundled}/${id}`, `${skills}/optional/${id}`);
    }
    for (const id of ['powerpoint', 'docx', 'xlsx']) {
      await assertRedirect(`${bundled}/productivity/productivity-${id}`, `${bundled}/productivity/productivity-microsoft-office`);
    }
    for (const id of ['auth', 'issues', 'repo-management', 'pr-workflow', 'issue-to-pr', 'code-review']) {
      await assertRedirect(`${bundled}/github/github-github-${id}`, `${bundled}/software-development/software-development-github`);
    }
  }
});

test('legacy articles move hosts, machine files stay put and articles negotiate Markdown', async () => {
  const legacy = 'hermes-agent.nousresearch.com';
  const article = '/docs/user-guide/cli';
  const request = (path, headers = {}) => proxy(new NextRequest(`https://${headers.host ?? 'hermesagent.com'}${path}`, { headers }));
  const moved = await request(`${article}?q=1`, { host: legacy });
  assert.equal(moved.status, 301);
  assert.equal(moved.headers.get('location'), 'https://hermesagent.com/docs/user-guide/cli?q=1');

  for (const file of ['sitemap.xml', 'zh-Hans/sitemap.xml', 'tr/sitemap.xml', 'llms.txt', 'llms-full.txt']) {
    const response = await request(`/docs/${file}`, { host: legacy, accept: 'text/markdown' });
    assert.equal(response.headers.get('x-middleware-next'), '1', file);
  }
  for (const response of [await request(article, { accept: 'text/markdown' }), await request(`${article}.md`)]) {
    assert.equal(response.headers.get('x-middleware-rewrite'), 'https://hermesagent.com/docs/markdown/user-guide/cli');
  }
});
