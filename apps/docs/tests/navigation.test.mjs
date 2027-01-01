import assert from 'node:assert/strict';
import test from 'node:test';
import { flattenTree } from 'fumadocs-core/page-tree';
import { loader } from 'fumadocs-core/source';
import { i18n } from '../src/lib/i18n.ts';
import { navigation } from '../src/lib/navigation.ts';

function tree(pages, locale = 'zh-Hans') {
  return loader({ baseUrl: '/', i18n, pageTree: navigation, source: { files: [
    { type: 'meta', path: 'en/meta.json', data: { pages } },
    { type: 'meta', path: 'en/(group)/meta.json', data: { title: 'Features', pages: ['../catalog'] } },
    { type: 'page', path: 'en/catalog.md', data: { title: 'Catalog', sidebar_label: 'Skills' } },
    { type: 'page', path: 'zh-Hans/catalog.md', data: { title: '目录', sidebar_label: '技能' } },
    { type: 'page', path: 'ja/catalog.md', data: { title: 'カタログ', sidebar_label: 'スキル' } },
  ] } }).getPageTree(locale);
}

test('both placements use the localized sidebar label and URL, even in a virtual folder', () => {
  const { children } = tree(['(group)', '[Catalog](/catalog)', 'external:[Browse the Marketplace](https://hermesagent.com/marketplace)']);
  assert.equal(children[0].name, '功能');
  assert.deepEqual(flattenTree(children).map(({ name, url }) => [name, url]), [
    ['技能', '/zh-Hans/catalog'], ['技能', '/zh-Hans/catalog'], ['浏览应用市场', 'https://hermesagent.com/marketplace'],
  ]);
  assert.equal(children[2].external, true);
});

test('a missing curated reference fails rather than silently disappearing', () => {
  assert.throws(() => tree(['missing-page']), /missing-page/);
});

test('the Japanese sidebar translates folders and links to Japanese pages', () => {
  const { children } = tree(['(group)'], 'ja');
  assert.equal(children[0].name, '機能');
  assert.deepEqual(flattenTree(children).map(({ name, url }) => [name, url]), [['スキル', '/ja/catalog']]);
});
