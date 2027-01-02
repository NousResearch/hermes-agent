import assert from 'node:assert/strict';
import test from 'node:test';
import { localizedHref, publicHref, canonicalUrl, splitLocalePath } from '../src/lib/urls.ts';

test('framework links include the docs mount and one locale', () => {
  assert.equal(localizedHref('/getting-started/quickstart', 'en'), '/docs/getting-started/quickstart');
  assert.equal(localizedHref('/getting-started/quickstart', 'zh-Hans'), '/docs/zh-Hans/getting-started/quickstart');
  assert.equal(localizedHref('/getting-started/first-week', 'tr'), '/docs/tr/getting-started/first-week');
  assert.equal(localizedHref('/docs/zh-Hans/getting-started/quickstart', 'en'), '/docs/getting-started/quickstart');
  assert.equal(localizedHref('/docs/tr/getting-started/first-week', 'zh-Hans'), '/docs/zh-Hans/getting-started/first-week');
  assert.equal(localizedHref('/docs/skills?source=bundled#install', 'tr'), '/docs/tr/skills?source=bundled#install');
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
  assert.deepEqual(splitLocalePath('/docs/tr/getting-started/first-week?x=1#setup'), { locale: 'tr', path: '/getting-started/first-week?x=1#setup' });
  assert.deepEqual(splitLocalePath('/docs/tr'), { locale: 'tr', path: '/' });
  assert.deepEqual(splitLocalePath('/docs/zh-Hans-extra'), { locale: 'en', path: '/zh-Hans-extra' });
  assert.deepEqual(splitLocalePath('/docs/trying'), { locale: 'en', path: '/trying' });
  assert.deepEqual(splitLocalePath('/docs'), { locale: 'en', path: '/' });
});
