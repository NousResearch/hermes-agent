#!/usr/bin/env node
// Use --no-browser for the API checks alone. PLAYWRIGHT_DIR locates Chromium for the UI checks.
import { appendFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';

import { FUMADOCS_INDEX } from '../src/lib/search.ts';
import { splitLocalePath } from '../src/lib/urls.ts';
import { UA, checkAlgolia, checkHitPagesOpen, readDeployedConfig } from './live-search-probe.mjs';

const DOCS_URL = (process.env.DOCS_URL || 'https://hermesagent.com/docs').replace(/\/$/, '');
// The whole probe gets one deadline, so a slow-drip server fails the check
// with time left to retry and alert instead of running into the job's timeout.
const PROBE_DEADLINE_MS = 240_000;

const failures = [];
const fail = (msg) => {
  failures.push(msg);
  console.error(`FAIL ${msg}`);
  if (process.env.GITHUB_ACTIONS) console.log(`::error title=Docs search::${msg.replace(/%/g, '%25').replace(/\r/g, '%0D').replace(/\n/g, '%0A')}`);
};
const ok = (msg) => console.log(`ok   ${msg}`);

async function checkFumadocs(page) {
  for (const [locale, prefix, query] of [['en', '', 'install'], ['zh-Hans', '/zh-Hans', '安装'], ['ja', '/ja', 'インストール']]) {
    const searches = [];
    const observe = (response) => {
      if (!response.ok() || response.request().method() !== 'POST'
        || !new URL(response.url()).pathname.endsWith('/indexes/*/queries')) return;
      searches.push(...response.request().postDataJSON().requests);
    };
    const verifySearch = (surface) => {
      if (!searches.some((r) => r.indexName === FUMADOCS_INDEX && r.query === query && r.filters === `tag:${locale}`)) {
        throw new Error(`${locale} ${surface} did not query the localized Fumadocs index`);
      }
      searches.length = 0;
    };
    page.on('response', observe);
    const response = await page.goto(`${DOCS_URL}${prefix}/search?q=${encodeURIComponent(query)}`);
    if (!response?.ok()) throw new Error(`${locale} search returned HTTP ${response?.status()}`);
    const form = page.locator('form[data-search-provider="fumadocs"]');
    if (await form.getByRole('searchbox').inputValue() !== query) throw new Error(`Missing ${locale} query`);
    const link = form.locator('..').locator('ul > li > a[href*="#"]').first();
    const target = new URL(await link.getAttribute('href'), DOCS_URL);
    verifySearch('page');
    if (target.origin !== new URL(DOCS_URL).origin || splitLocalePath(target.pathname).locale !== locale) {
      throw new Error(`Invalid ${locale} result link`);
    }
    await page.locator('[data-search-full]:visible, [data-search]:visible').first().click();
    await page.getByRole('dialog').getByRole('combobox').fill(query);
    await page.getByRole('dialog').getByRole('option').first().waitFor();
    verifySearch('modal');
    page.off('response', observe);
    await page.keyboard.press('Escape');
    await link.click();
    await page.waitForURL(target.href);
    await page.waitForFunction((id) => document.getElementById(id), decodeURIComponent(target.hash.slice(1)));
    ok(`browser: ${locale} Fumadocs page, section target and modal for "${query}"`);
  }
}

// The public URL can still serve the pinned Pages build during cutover or rollback.
async function checkPages(page) {
  for (const [prefix, query] of [['', 'install'], ['/zh-Hans', '安装']]) {
    await page.goto(`${DOCS_URL}${prefix}/search/?q=${encodeURIComponent(query)}`);
    await page.locator('form[role="search"]').locator('..').locator('ul > li > a').first().waitFor();
    await page.locator('[data-search-full]:visible, [data-search]:visible').first().click();
    await page.locator('.DocSearch-Input').fill(query);
    await page.locator('.DocSearch-Hit').first().waitFor();
    ok(`browser: Pages search page and dialog for "${query}"`);
  }
}

async function checkBrowser(check) {
  const require = createRequire(path.join(process.env.PLAYWRIGHT_DIR || process.cwd(), 'noop.js'));
  const { chromium } = require('playwright');
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ userAgent: UA });
    await check(page);
  } finally {
    await browser.close();
  }
}

async function probe() {
  const found = await readDeployedConfig(DOCS_URL);
  if (found.error) return fail(found.error);
  const pages = found.config.indexName === 'hermes docs';
  if (!pages && found.config.indexName !== FUMADOCS_INDEX) return fail('Unexpected deployed docs search index');
  ok(found.note);
  const { failures: algoliaFailures, notes, hitUrls } = await checkAlgolia(found.config, { docsUrl: DOCS_URL });
  for (const note of notes) ok(note);
  for (const failure of algoliaFailures) fail(failure);
  const opened = await checkHitPagesOpen(hitUrls);
  for (const note of opened.notes) ok(note);
  for (const failure of opened.failures) fail(failure);
  if (!process.argv.includes('--no-browser')) {
    await checkBrowser(pages ? checkPages : checkFumadocs).catch((e) => fail(`browser check failed: ${e.message.split('\n')[0]}`));
  }
}

// One exit path for clean failures, thrown errors and the deadline, so the
// alert always carries the real reason.
function finish() {
  if (process.env.GITHUB_STEP_SUMMARY) {
    const lines = failures.length ? failures.map((f) => `- ${f}`) : ['- all checks passed'];
    appendFileSync(process.env.GITHUB_STEP_SUMMARY, `### Docs search (${DOCS_URL})\n${lines.join('\n')}\n`);
  }
  process.exit(failures.length ? 1 : 0);
}

setTimeout(() => {
  fail(`probe did not finish within ${PROBE_DEADLINE_MS / 1000}s`);
  finish();
}, PROBE_DEADLINE_MS).unref();
probe()
  .catch((e) => fail(`probe crashed: ${e.cause?.message || e.message}`))
  .finally(finish);
