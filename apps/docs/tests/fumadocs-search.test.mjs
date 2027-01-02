import assert from 'node:assert/strict';
import test from 'node:test';
import { liteClient } from 'algoliasearch/lite';
import { algoliaClient } from 'fumadocs-core/search/client/algolia';
import { createDocsSearch } from '../src/lib/fumadocs-search.ts';
import { searchIndex } from '../scripts/sync-search.mjs';

test('Fumadocs indexes page links and localized sections without losing oversized text', async () => {
  const paragraph = '安装 Hermes Agent。'.repeat(1000);
  const pages = ['en', 'zh-Hans', 'ja'].map((locale) => ({
    locale,
    path: `${locale}/install.md`,
    url: locale === 'en' ? '/install' : `/${locale}/install`,
    data: {
      title: locale === 'en' ? 'Install' : '安装',
      description: 'Hermes Agent',
      structuredData: {
        headings: [{ id: '快速开始', content: '开始' }],
        contents: [{ heading: '快速开始', content: paragraph }],
      },
    },
  }));
  const { objects, indexName } = await searchIndex({ getPages: () => pages });
  assert.equal(indexName, 'hermes-docs-fumadocs-v1');
  assert.ok(objects.every((o) => Buffer.byteLength(JSON.stringify(o)) < 10_000));
  assert.equal(objects.find((o) => o.tag === 'en').url, '/docs/install');
  const zh = objects.filter((o) => o.tag === 'zh-Hans');
  assert.equal(zh.find((o) => !o.section_id).url, '/docs/zh-Hans/install');
  assert.equal(zh.filter((o) => o.section_id === '快速开始' && o.content !== '开始')
    .map((o) => o.content).join(''), paragraph);
  assert.equal(objects.find((o) => o.tag === 'ja' && !o.section_id).url, '/docs/ja/install');

  const fallbacks = ['zh-Hans', 'ja'].map((locale) => ({
    ...pages[0], locale, path: 'en/only.md', url: `/${locale}/only`,
  }));
  const index = await searchIndex({ getPages: () => [...pages, ...fallbacks] });
  const title = (url) => index.objects.find((o) => o.url === url).title;
  assert.equal(title('/docs/zh-Hans/only'), 'Install（英文）');
  assert.equal(title('/docs/ja/only'), 'Install（英語）');
});

test('modal and paged search filter by locale and open the same document and section', async () => {
  const hit = { objectID: '1', title: '安装', url: '/docs/zh-Hans/install', section_id: '开始', content: '安装步骤' };
  const client = liteClient('TESTAPP', 'fixture', { requester: {
    async send({ data }) {
      const [request] = JSON.parse(data).requests;
      assert.equal(request.indexName, 'hermes-docs-fumadocs-v1');
      assert.equal(request.filters, 'tag:zh-Hans');
      const hits = request.page === 1 ? [{ ...hit, url: '/docs/install' }, hit] : [hit];
      const result = { hits, page: request.page, nbPages: 3, nbHits: 50 };
      return { status: 200, content: JSON.stringify({ results: [result] }) };
    },
  } });
  const search = createDocsSearch(client);
  const items = await algoliaClient({ ...search.options, tag: 'zh-Hans' }).search('安装');
  assert.deepEqual(items.map((item) => item.url), ['/docs/zh-Hans/install', '/docs/zh-Hans/install#开始']);
  const result = await search.page('安装', 'zh-Hans', 1);
  assert.equal(result.page, 1);
  assert.deepEqual(result.hits.map((item) => item.href), ['/docs/zh-Hans/install#开始']);
});
