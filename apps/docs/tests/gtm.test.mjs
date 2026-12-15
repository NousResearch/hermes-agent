import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import { DEFAULT_GOOGLE_TAG_MANAGER_ID, resolveGoogleTagManagerId } from '../src/lib/gtm.ts';

test('resolveGoogleTagManagerId uses valid override and defaults in production', () => {
  assert.equal(resolveGoogleTagManagerId('GTM-CUSTOM1', 'preview'), 'GTM-CUSTOM1');
  assert.equal(resolveGoogleTagManagerId(undefined, 'production'), DEFAULT_GOOGLE_TAG_MANAGER_ID);
  assert.equal(resolveGoogleTagManagerId('[SENSITIVE]', 'production'), DEFAULT_GOOGLE_TAG_MANAGER_ID);
  assert.equal(resolveGoogleTagManagerId(undefined, 'preview'), undefined);
});

test('docs CSP allows Google Tag Manager and GA4 endpoints', () => {
  const src = fs.readFileSync(new URL('../next.config.mjs', import.meta.url), 'utf8');
  for (const host of [
    'https://*.googletagmanager.com',
    'https://*.google-analytics.com',
    'https://*.analytics.google.com',
    'https://www.googletagmanager.com',
  ]) {
    assert.ok(src.includes(host), `next.config.mjs CSP should include ${host}`);
  }
});
