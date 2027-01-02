import { sync, toDocuments } from 'fumadocs-core/search/algolia';
import { FUMADOCS_INDEX } from '../src/lib/search.ts';
import { DOCS_BASE_PATH, LOCALES, publicHref, splitLocalePath } from '../src/lib/urls.ts';

/** Marks an English document listed in a translated index. */
const FALLBACK_SUFFIX = { 'zh-Hans': '（英文）', ja: '（英語）' };

const bytes = (record) => Buffer.byteLength(JSON.stringify(record));

// Split on code points so long translated paragraphs fit Algolia's 10 KB limit.
function splitRecord(record) {
  if (bytes(record) < 10_000) return [record];
  const chars = [...record.content];
  if (chars.length < 2) throw new Error(`Oversized metadata: ${record.url}`);
  const middle = Math.floor(chars.length / 2);
  return [chars.slice(0, middle), chars.slice(middle)].flatMap((part, i) => splitRecord({
    ...record, objectID: `${record.objectID}.${i}`, content: part.join(''),
  }));
}

export async function searchIndex(source) {
  const pages = source.getPages();
  for (const locale of LOCALES) {
    if (!pages.some((page) => page.locale === locale && page.path.startsWith(`${locale}/`))) {
      throw new Error(`No source documents for ${locale}`);
    }
  }
  const documents = await toDocuments(source, { tag: (page) => page.locale });
  const fallbacks = new Set(pages.filter((page) => page.locale !== 'en' && page.path.startsWith('en/'))
    .map((page) => page.url));
  const localized = documents.map((doc) => {
    const url = publicHref(doc.url).replace(/\/+$/, '');
    if ((url !== DOCS_BASE_PATH && !url.startsWith(`${DOCS_BASE_PATH}/`))
      || url.includes('//') || splitLocalePath(url).locale !== doc.tag) {
      throw new Error(`Invalid search path for ${doc.tag}: ${url}`);
    }
    const fallback = fallbacks.has(doc.url);
    return { ...doc, url, _id: url, title: fallback ? `${doc.title}${FALLBACK_SUFFIX[doc.tag]}` : doc.title };
  });

  // Capture both operations before allowing the first write, even on a publish run.
  const index = { indexName: FUMADOCS_INDEX };
  await sync({
    setSettings: ({ indexSettings }) => { index.indexSettings = indexSettings; },
    replaceAllObjects: ({ objects }) => { index.objects = objects.flatMap(splitRecord); },
  }, { indexName: index.indexName, documents: localized });
  const ids = new Set(index.objects.map((o) => o.objectID));
  const indexed = new Set(index.objects.map((o) => o.page_id));
  if (ids.size !== index.objects.length || indexed.size !== pages.length) {
    throw new Error('Missing or duplicate search records');
  }
  return index;
}

function publisher() {
  const { GITHUB_EVENT_NAME, GITHUB_REF, GITHUB_REPOSITORY } = process.env;
  if (GITHUB_EVENT_NAME !== 'push' || GITHUB_REF !== 'refs/heads/main'
    || GITHUB_REPOSITORY !== 'NousResearch/hermes-agent') {
    throw new Error('Search publishing requires a push to main in NousResearch/hermes-agent');
  }
  const appId = process.env.NEXT_PUBLIC_ALGOLIA_APP_ID?.trim();
  const key = process.env.ALGOLIA_WRITE_KEY?.trim();
  if (!appId || !key || key === process.env.NEXT_PUBLIC_ALGOLIA_SEARCH_KEY?.trim()) {
    throw new Error('Search publishing requires NEXT_PUBLIC_ALGOLIA_APP_ID and a separate ALGOLIA_WRITE_KEY secret');
  }
  return async ({ indexName, indexSettings, objects }) => {
    const { algoliasearch } = await import('algoliasearch');
    const client = algoliasearch(appId, key);
    const { taskID } = await client.setSettings({ indexName, indexSettings });
    await client.waitForTask({ indexName, taskID });
    await client.replaceAllObjects({ indexName, objects });
  };
}

if (import.meta.main) {
  const args = process.argv.slice(2);
  if (args.length > 1 || (args.length && !['--dry-run', '--publish'].includes(args[0]))) {
    throw new Error('Usage: node --import tsx scripts/sync-search.mjs [--dry-run | --publish]');
  }
  const publish = args[0] === '--publish' ? publisher() : null;
  const { source } = await import('../src/lib/source.ts');
  const index = await searchIndex(source);
  console.log(`${index.indexName}: ${index.objects.length} records, ${index.objects.reduce((max, o) => Math.max(max, bytes(o)), 0)} bytes max`);
  for (const locale of LOCALES) {
    const rows = index.objects.filter((row) => row.tag === locale);
    console.log(`${locale}: ${new Set(rows.map((o) => o.page_id)).size} pages, ${rows.length} records, ${rows.filter((o) => o.section_id).length} anchored`);
  }
  if (publish) {
    await publish(index).catch((cause) => {
      throw new Error(`Algolia failed to publish ${index.indexName}: ${cause.message}`, { cause });
    });
    console.log('Search published');
  } else {
    console.log('Dry run: no Algolia requests');
  }
}
