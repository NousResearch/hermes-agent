import assert from 'node:assert/strict';
import test from 'node:test';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parse } from 'yaml';
import { docs } from '../source.config.ts';
import { documentPageMetadata } from '../src/lib/document-metadata.ts';
import { siteMetadata } from '../src/lib/metadata-defaults.ts';
import { publicHref } from '../src/lib/urls.ts';

function pageMetadata(page) {
  return documentPageMetadata(page, { en: page, 'zh-Hans': page });
}

test('the official home-page SEO title survives the content schema and overrides the site template', () => {
  const home = new URL('../content/en/index.mdx', import.meta.url);
  const frontmatter = parse(readFileSync(home, 'utf8').match(/^---\n([\s\S]*?)\n---/)[1]);
  const data = docs.docs.schema({ path: fileURLToPath(home) }).parse(frontmatter);
  const metadata = pageMetadata({ url: '/', data });
  const officialTitle = 'Hermes Agent Docs (Official) | Nous Research';
  assert.deepEqual(metadata.title, { absolute: officialTitle });
  assert.equal(metadata.openGraph.title, officialTitle);
  assert.equal(data.title, 'Hermes Agent Documentation', 'SEO must not change the visible/sidebar title');
  assert.equal(metadata.alternates.canonical, 'https://hermesagent.com/docs');
  assert.equal(metadata.alternates.languages['x-default'], 'https://hermesagent.com/docs');
});

test('description fallback reaches the actual content schema and page metadata', (t) => {
  const directory = mkdtempSync(join(tmpdir(), 'docs-description-schema-'));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const file = join(directory, 'guide.md');
  writeFileSync(file, '# Guide\n\nFirst **useful** paragraph.\n\nSecond paragraph.\n');
  const schema = docs.docs.schema({ path: file });
  const inferred = schema.parse({});
  assert.equal(inferred.description, 'First useful paragraph.');
  assert.equal(pageMetadata({ url: '/guide', data: inferred }).description, 'First useful paragraph.');
  assert.equal(schema.parse({ description: 'Authored summary.' }).description, 'Authored summary.');
  assert.equal(schema.parse({ description: '' }).description, 'First useful paragraph.');
  assert.equal(schema.parse({ description: '   ' }).description, 'First useful paragraph.');
  writeFileSync(file, '# Guide\n\n```js\nconst onlyCode = true;\n```\n');
  assert.equal(docs.docs.schema({ path: file }).parse({}).description, undefined);
});

test('ordinary documents retain their templated title and locale URL', () => {
  const english = { url: '/user-guide/cli', data: { title: 'CLI', description: 'CLI reference' } };
  const chinese = { url: '/zh-Hans/user-guide/cli', data: { title: 'CLI', description: 'CLI reference' } };
  const turkish = { url: '/tr/user-guide/cli', data: { title: 'CLI', description: 'CLI reference' } };
  const metadata = documentPageMetadata(chinese, { en: english, 'zh-Hans': chinese, tr: turkish });
  assert.equal(metadata.title, 'CLI');
  assert.equal(metadata.openGraph.title, 'CLI');
  assert.equal(metadata.description, 'CLI reference');
  assert.equal(metadata.alternates.canonical, 'https://hermesagent.com/docs/zh-Hans/user-guide/cli');
  assert.equal(metadata.alternates.languages.tr, 'https://hermesagent.com/docs/tr/user-guide/cli');
  assert.equal(metadata.alternates.languages['x-default'], metadata.alternates.languages.en);
});

test('the default-language alternate follows the English page without inventing a missing translation', () => {
  const english = { url: '/guide', data: { title: 'Guide' } };
  const chinese = { url: '/zh-Hans/guide', data: { title: '指南' } };
  for (const page of [english, chinese]) {
    const metadata = documentPageMetadata(page, { en: english, 'zh-Hans': chinese });
    assert.equal(metadata.alternates.languages['x-default'], 'https://hermesagent.com/docs/guide');
    assert.equal(metadata.alternates.languages['zh-Hans'], 'https://hermesagent.com/docs/zh-Hans/guide');
  }
  const localeOnly = documentPageMetadata(chinese, { 'zh-Hans': chinese });
  assert.equal(localeOnly.alternates.languages['x-default'], localeOnly.alternates.canonical);
});

test('page-level OpenGraph keeps the site card and name the root layout set', () => {
  // Next merges metadata shallowly per segment (mergeMetadata in
  // metadata-resolution-primitives.js), so this page-level object fully
  // replaces the root's openGraph instead of extending it: it must carry the
  // site identity itself or the page loses og:image and og:site_name.
  const root = siteMetadata('en');
  const metadata = pageMetadata({ url: '/zh-Hans/guide', data: { title: '指南' } });
  assert.equal(metadata.openGraph.siteName, root.openGraph.siteName);
  assert.deepEqual(metadata.openGraph.images, root.openGraph.images);
  assert.deepEqual(metadata.openGraph.images, [{ url: publicHref('/img/og/docs.png'), width: 1200, height: 630 }]);
  assert.deepEqual(metadata.openGraph.videos, root.openGraph.videos);
  assert.equal(metadata.openGraph.title, '指南');
  assert.equal(metadata.openGraph.url, 'https://hermesagent.com/docs/zh-Hans/guide');
});

test('an English page points og:image at its own card; the docs home keeps the site card', () => {
  const guide = pageMetadata({ url: '/user-guide/desktop', data: { title: 'Hermes Desktop' } });
  assert.deepEqual(guide.openGraph.images, [{ url: '/docs/og/user-guide/desktop/image.png', width: 1200, height: 630 }]);
  assert.equal(guide.openGraph.siteName, 'Hermes Agent');
  const home = pageMetadata({ url: '/', data: { title: 'Hermes Agent Documentation' } });
  assert.deepEqual(home.openGraph.images, siteMetadata('en').openGraph.images);
});

test('the site share video has an absolute URL', () => {
  const root = siteMetadata('en');
  // Next prints og:video as given (no metadataBase), and crawlers need an absolute URL.
  assert.equal(root.openGraph.videos[0].url, 'https://hermesagent.com/docs/img/og/docs.mp4?v=2');
});
