import assert from 'node:assert/strict';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { resolveDocumentLink } from '../src/lib/content.mjs';
import { documentHref } from '../src/lib/document-href.ts';
import { fragmentTranslations as tables } from '../src/lib/fragment-translations.ts';

const fragmentTranslations = tables['zh-Hans'];

const translations = {
  '/guide': { install: '安装', advanced: null },
  '/other': { configure: '配置' },
};

test('Chinese fragment links use verified section mappings and preserve query strings', () => {
  assert.equal(documentHref('/guide?mode=1#install', 'zh-Hans', '/docs/start/', translations), '/docs/zh-Hans/guide?mode=1#%E5%AE%89%E8%A3%85');
  assert.equal(documentHref('#install', 'zh-Hans', '/docs/zh-Hans/guide/', translations), '#%E5%AE%89%E8%A3%85');
  assert.equal(documentHref('/guide#install', 'en', '/docs/start/', translations), '/docs/guide#install');
  assert.equal(documentHref('/guide#%E5%AE%89%E8%A3%85', 'zh-Hans', '/docs/start/', translations), '/docs/zh-Hans/guide#%E5%AE%89%E8%A3%85');
});

test('a missing translated section uses the exact English destination within the current host', () => {
  assert.equal(documentHref('/guide?mode=1#advanced', 'zh-Hans', '/docs/start/', translations), '/docs/guide?mode=1#advanced');
  assert.equal(documentHref('#advanced', 'zh-Hans', '/docs/zh-Hans/guide/', translations), '/docs/guide#advanced');
  // English source shown at a zh-Hans fallback URL follows the same rule.
  assert.equal(documentHref('/guide#advanced', 'zh-Hans', '/docs/zh-Hans/en-only/', translations), '/docs/guide#advanced');
  assert.equal(documentHref('/docs/guide/#advanced', 'zh-Hans', '/docs/zh-Hans/start/', translations), '/docs/guide#advanced');
});

test('extensionless configuration links reach the translated prompt-cache section', () => {
  const contentDir = fileURLToPath(new URL('../content/', import.meta.url));
  const source = fileURLToPath(new URL('../content/zh-Hans/user-guide/features/overview.md', import.meta.url));
  const resolved = resolveDocumentLink(source, '../configuration#prompt-caching', contentDir);
  assert.equal(documentHref(resolved, 'zh-Hans', '/docs/zh-Hans/user-guide/features/overview/', fragmentTranslations),
    '/docs/zh-Hans/user-guide/configuration#prompt-%E7%BC%93%E5%AD%98');
});

test('English fallback content retains a connector section omitted from Chinese', () => {
  const contentDir = fileURLToPath(new URL('../content/', import.meta.url));
  const source = fileURLToPath(new URL('../content/en/user-guide/features/tool-search.md', import.meta.url));
  const resolved = resolveDocumentLink(source, './tool-gateway.mdx#multiple-connector-accounts', contentDir);
  assert.equal(documentHref(resolved, 'zh-Hans', '/docs/zh-Hans/user-guide/features/tool-search/', fragmentTranslations),
    '/docs/user-guide/features/tool-gateway#multiple-connector-accounts');
});

test('ordinary pages, unknown fragments, explicit IDs and external links keep their handling', () => {
  assert.equal(documentHref('/guide', 'zh-Hans', '/docs/start/', translations), '/docs/zh-Hans/guide');
  assert.equal(documentHref('#authored-id', 'zh-Hans', '/docs/zh-Hans/guide/', translations), '#authored-id');
  assert.equal(documentHref('/guide#unknown', 'zh-Hans', '/docs/start/', translations), '/docs/zh-Hans/guide#unknown');
  assert.equal(documentHref('https://elsewhere.test/guide#install', 'zh-Hans', '/docs/start/', translations), 'https://elsewhere.test/guide#install');
  assert.equal(documentHref('mailto:docs@example.com', 'zh-Hans', '/docs/start/', translations), 'mailto:docs@example.com');
  assert.equal(documentHref('/guide#%zz', 'zh-Hans', '/docs/start/', translations), '/docs/zh-Hans/guide#%zz');
});

test('Japanese fragment links keep the shared English ID and send missing sections to English', () => {
  const japanese = { '/guide': { advanced: null } };
  assert.equal(documentHref('/guide?mode=1#install', 'ja', '/docs/start/', japanese), '/docs/ja/guide?mode=1#install');
  assert.equal(documentHref('#install', 'ja', '/docs/ja/guide/', japanese), '#install');
  assert.equal(documentHref('/guide?mode=1#advanced', 'ja', '/docs/start/', japanese), '/docs/guide?mode=1#advanced');
  assert.equal(documentHref('#advanced', 'ja', '/docs/ja/guide/', japanese), '/docs/guide#advanced');
  // English source shown at a ja fallback URL follows the same rule.
  assert.equal(documentHref('/guide#advanced', 'ja', '/docs/ja/en-only/', japanese), '/docs/guide#advanced');
});

test('an English fallback page links to the Japanese table, not the Chinese one', () => {
  const contentDir = fileURLToPath(new URL('../content/', import.meta.url));
  const source = fileURLToPath(new URL('../content/en/user-guide/desktop.md', import.meta.url));
  const resolved = resolveDocumentLink(source, '../getting-started/updating.md#canary-nightly-builds', contentDir);
  assert.equal(documentHref(resolved, 'ja', '/docs/ja/user-guide/desktop/', tables.ja),
    '/docs/ja/getting-started/updating#canary-nightly-builds');
  assert.equal(documentHref('/getting-started/learning-path#by-use-case', 'ja', '/docs/ja/', tables.ja),
    '/docs/ja/getting-started/learning-path#by-use-case');
});
