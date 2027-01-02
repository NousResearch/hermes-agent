import assert from 'node:assert/strict';
import test from 'node:test';
import { flattenTree } from 'fumadocs-core/page-tree';
import { loader } from 'fumadocs-core/source';
import { i18n } from '../src/lib/i18n.ts';
import { navigation } from '../src/lib/navigation.ts';
import { navigationLabel } from '../src/lib/navigation-data.ts';

function tree(pages) {
  return loader({ baseUrl: '/', i18n, pageTree: navigation, source: { files: [
    { type: 'meta', path: 'en/meta.json', data: { pages } },
    { type: 'meta', path: 'en/(group)/meta.json', data: { title: 'Features', pages: ['../catalog'] } },
    { type: 'page', path: 'en/catalog.md', data: { title: 'Catalog', sidebar_label: 'Skills' } },
    { type: 'page', path: 'zh-Hans/catalog.md', data: { title: '目录', sidebar_label: '技能' } },
  ] } }).getPageTree('zh-Hans');
}

test('both placements use the localized sidebar label and URL, even in a virtual folder', () => {
  const { children } = tree(['(group)', '[Catalog](/catalog)', 'external:[Browse the Marketplace](https://hermesagent.com/marketplace)']);
  assert.equal(children[0].name, '功能');
  assert.deepEqual(flattenTree(children).map(({ name, url }) => [name, url]), [
    ['技能', '/zh-Hans/catalog'], ['技能', '/zh-Hans/catalog'], ['浏览应用市场', 'https://hermesagent.com/marketplace'],
  ]);
  assert.equal(children[2].external, true);
});

test('Turkish sidebar labels and URLs localize the fallback tree', () => {
  const { children } = loader({ baseUrl: '/', i18n, pageTree: navigation, source: { files: [
    { type: 'meta', path: 'en/meta.json', data: { pages: ['catalog'] } },
    { type: 'page', path: 'en/catalog.md', data: { title: 'Catalog' } },
  ] } }).getPageTree('tr');
  assert.deepEqual(flattenTree(children).map(({ name, url }) => [name, url]), [['Catalog', '/tr/catalog']]);
  assert.equal(navigationLabel('Docs', 'tr'), 'Belgeler');
  assert.equal(navigationLabel('Getting Started', 'tr'), 'Başlangıç');
});

test('a missing curated reference fails rather than silently disappearing', () => {
  assert.throws(() => tree(['missing-page']), /missing-page/);
});
