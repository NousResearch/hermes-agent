import assert from 'node:assert/strict';
import test from 'node:test';
import { globSync, readFileSync } from 'node:fs';
import { loader } from 'fumadocs-core/source';
import { navigation } from '../src/lib/navigation.ts';
import { indexCardSections, pageCardHref, pageCardSlug } from '../src/lib/og-card.ts';

test('English pages get a card under /docs/og; Chinese pages and the docs home do not', () => {
  assert.equal(pageCardHref('/user-guide/desktop', 'Hermes Desktop'), '/docs/og/user-guide/desktop/image.png');
  assert.deepEqual(pageCardSlug('/integrations/', 'Integrations'), ['integrations', 'image.png']);
  assert.equal(pageCardHref('/zh-Hans/user-guide/desktop', 'Hermes Desktop'), undefined);
  assert.equal(pageCardHref('/', 'Hermes Agent Documentation'), undefined);
});

test('a title the card fonts cannot draw keeps the site-wide card', () => {
  assert.equal(pageCardHref('/developer-guide/relay', 'Relay ↔ Connector Contract'), undefined);
  assert.equal(pageCardHref('/skills/comic', 'Baoyu Comic — 知识漫画'), undefined);
  assert.ok(pageCardHref('/guides/tips', 'Tips — “quick” wins…'));
});

test("a page's section is its top-level sidebar category, including for a category's index page", () => {
  const cwd = new URL('../content/en/', import.meta.url);
  const files = globSync('**/{*.md,*.mdx,meta.json}', { cwd }).map((path) => path.endsWith('.json')
    ? { type: 'meta', path, data: JSON.parse(readFileSync(new URL(path, cwd), 'utf8')) }
    : { type: 'page', path, data: { title: path } });
  const source = loader({ baseUrl: '/docs', source: { files }, pageTree: navigation });
  const topSection = indexCardSections(source.getPageTree());
  assert.equal(topSection('reference/skills-catalog'), 'Features');
  assert.equal(topSection('developer-guide/plugins'), 'Developer Guide');
  assert.equal(topSection('user-guide/desktop'), 'Using Hermes');
  assert.equal(topSection('getting-started/quickstart'), 'Getting Started');
  assert.equal(topSection('integrations'), 'Integrations');
  assert.equal(topSection('user-guide/features/mcp'), 'Integrations');
  assert.equal(topSection('user-stories'), undefined);
});
