import { DOCS_BASE_PATH, LEGACY_SITE_URL, SITE_URL } from './urls.ts';

export const FUMADOCS_INDEX = 'hermes-docs-fumadocs-v1';

export function publicSearchConfig() {
  const appId = process.env.NEXT_PUBLIC_ALGOLIA_APP_ID?.trim();
  const apiKey = process.env.NEXT_PUBLIC_ALGOLIA_SEARCH_KEY?.trim();
  if (!appId || !apiKey) throw new Error('Fumadocs search requires a public app ID and search-only key');
  return { appId, apiKey, indexName: FUMADOCS_INDEX };
}

/** Keep trusted docs hits on the preview origin; reject unrelated destinations. */
export function transformResultUrl(url: string): string | null {
  try {
    const parsed = new URL(url, SITE_URL);
    if (parsed.pathname.includes('//')) return null;
    if ((parsed.origin !== SITE_URL && parsed.origin !== LEGACY_SITE_URL)
      || (parsed.pathname !== DOCS_BASE_PATH && !parsed.pathname.startsWith(`${DOCS_BASE_PATH}/`))) return null;
    return parsed.pathname + parsed.search + parsed.hash;
  } catch {
    return null;
  }
}
