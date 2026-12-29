import assert from 'node:assert/strict';
import test from 'node:test';
import { catalogAlternates } from '../src/lib/catalog-routes.ts';

test('catalog pages (search) carry slashless canonical and hreflang URLs for all locales', () => {
  const zh = catalogAlternates('/search', 'zh-Hans');
  assert.equal(zh.canonical, 'https://hermesagent.com/docs/zh-Hans/search');
  assert.equal(zh.languages.en, 'https://hermesagent.com/docs/search');
  assert.equal(zh.languages['zh-Hans'], zh.canonical);
  assert.equal(zh.languages.tr, 'https://hermesagent.com/docs/tr/search');
  assert.equal(zh.languages['x-default'], zh.languages.en);
  assert.equal(catalogAlternates('/search', 'en').canonical, zh.languages.en);
  const tr = catalogAlternates('/search', 'tr');
  assert.equal(tr.canonical, 'https://hermesagent.com/docs/tr/search');
  assert.equal(tr.languages.tr, tr.canonical);
  assert.equal(tr.languages['x-default'], tr.languages.en);
});
