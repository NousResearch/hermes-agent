#!/usr/bin/env node
import { fragmentTranslations } from '../src/lib/fragment-translations.ts';

const tables = Object.entries(fragmentTranslations).flatMap(([locale, table]) =>
  Object.entries(table).map(([route, pairs]) => ({ locale, route, pairs })));

async function anchors(source, route, locale) {
  const page = source.getPage(route.split('/').filter(Boolean), locale);
  if (!page) return new Set();
  const [{ toc }, raw] = await Promise.all([page.data.load(), page.data.getText('raw')]);
  const explicit = [...raw.matchAll(/\bid=["']([^"']+)["']/g)].map((match) => match[1]);
  return new Set([...toc.map((item) => item.url.slice(1)), ...explicit]);
}

/** Every mapped fragment must name a heading or explicit anchor on its page, in each language it maps. */
async function missingFragments(source) {
  const targets = tables.flatMap(({ locale, route, pairs }) => Object.entries(pairs).flatMap(([english, translated]) => [
    { route, locale: 'en', fragment: english },
    ...(translated === null ? [] : [{ route, locale, fragment: translated }]),
  ]));
  const found = await Promise.all(targets.map(async (t) => (await anchors(source, t.route, t.locale)).has(t.fragment)));
  return targets.filter((_, i) => !found[i]).map((t) => `${t.locale} ${t.route}#${t.fragment}`);
}

if (import.meta.main) {
  const { source } = await import('../src/lib/source.ts');
  const missing = await missingFragments(source);
  if (missing.length) {
    console.error(`Fragment translations name missing headings:\n${missing.join('\n')}`);
    process.exitCode = 1;
  }
  console.log(`Checked ${tables.flatMap(({ pairs }) => Object.keys(pairs)).length} fragment translations, ${missing.length} missing`);
}
