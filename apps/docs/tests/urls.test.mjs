import assert from 'node:assert/strict';
import test from 'node:test';
import { localizedHref, publicHref, canonicalUrl, splitLocalePath, toLocale } from '../src/lib/urls.ts';

test('framework links include the docs mount and one locale', () => {
  assert.equal(localizedHref('/getting-started/quickstart', 'en'), '/docs/getting-started/quickstart');
  assert.equal(localizedHref('/getting-started/quickstart', 'zh-Hans'), '/docs/zh-Hans/getting-started/quickstart');
  assert.equal(localizedHref('/docs/zh-Hans/getting-started/quickstart', 'en'), '/docs/getting-started/quickstart');
  assert.equal(localizedHref('/docs/skills?source=bundled#install', 'zh-Hans'), '/docs/zh-Hans/skills?source=bundled#install');
});

test('public files and canonical URLs carry exactly one docs mount', () => {
  assert.equal(publicHref('/api/model-catalog.json'), '/docs/api/model-catalog.json');
  assert.equal(publicHref('/docs/api/model-catalog.json'), '/docs/api/model-catalog.json');
  assert.equal(publicHref('/'), '/docs/');
  assert.equal(canonicalUrl('/zh-Hans/user-guide/cli'), 'https://hermesagent.com/docs/zh-Hans/user-guide/cli');
  assert.equal(canonicalUrl('/docs/zh-Hans/user-guide/cli/'), 'https://hermesagent.com/docs/zh-Hans/user-guide/cli');
  // Production serves the slashless form; /x/ answers 308 -> /x at the edge.
  assert.equal(canonicalUrl('/'), 'https://hermesagent.com/docs');
  assert.equal(canonicalUrl('/zh-Hans'), 'https://hermesagent.com/docs/zh-Hans');
  assert.equal(canonicalUrl('/plugins?view=all#install'), 'https://hermesagent.com/docs/plugins?view=all#install');
});

test('outside URLs and document-local fragments are not localized', () => {
  for (const href of ['https://example.com/path', 'mailto:hello@example.com', 'hermes://plugin/install?name=sample', '#setup']) {
    assert.equal(localizedHref(href, 'zh-Hans'), href);
    assert.equal(publicHref(href), href);
  }
});

test('locale parsing respects path segments, queries and the base path', () => {
  assert.deepEqual(splitLocalePath('/docs/zh-Hans/user-guide/cli?x=1#setup'), { locale: 'zh-Hans', path: '/user-guide/cli?x=1#setup' });
  assert.deepEqual(splitLocalePath('/docs/zh-Hans-extra'), { locale: 'en', path: '/zh-Hans-extra' });
  assert.deepEqual(splitLocalePath('/docs'), { locale: 'en', path: '/' });
});

test('Japanese is a registered locale and switches cleanly with the others', () => {
  assert.deepEqual(splitLocalePath('/docs/ja/user-guide/cli#setup'), { locale: 'ja', path: '/user-guide/cli#setup' });
  assert.deepEqual(splitLocalePath('/docs/ja'), { locale: 'ja', path: '/' });
  assert.deepEqual(splitLocalePath('/docs/java'), { locale: 'en', path: '/java' });
  assert.equal(localizedHref('/docs/zh-Hans/user-guide/cli', 'ja'), '/docs/ja/user-guide/cli');
  assert.equal(localizedHref('/docs/ja', 'en'), '/docs');
  assert.equal(toLocale('ja'), 'ja');
  assert.equal(toLocale('ko'), 'en');
});
