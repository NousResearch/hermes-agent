import assert from 'node:assert/strict';
import test from 'node:test';
import { pageCardHref, pageCardSlug, topSection } from '../src/lib/og-card.ts';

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
  assert.equal(topSection('user-guide/desktop'), 'Using Hermes');
  assert.equal(topSection('getting-started/quickstart'), 'Getting Started');
  assert.equal(topSection('integrations'), topSection('integrations/nous-portal'));
  assert.ok(topSection('integrations'));
  assert.equal(topSection('user-stories'), undefined);
});
