import { liteClient, type LiteClient } from 'algoliasearch/lite';
import type { BaseIndex } from 'fumadocs-core/search/algolia';
import type { AlgoliaOptions } from 'fumadocs-core/search/client';
import { z } from 'zod';
import { FUMADOCS_INDEX, SEARCH_HITS_PER_PAGE, transformResultUrl } from './search.ts';
import { localizedHref, SITE_URL, splitLocalePath, type Locale } from './urls.ts';

const pagination = z.object({ page: z.int().nonnegative(), nbPages: z.int().nonnegative(), nbHits: z.int().nonnegative() });
const hitSchema = z.object({
  objectID: z.string(), title: z.string(), content: z.string(), url: z.string(),
  section: z.string().optional(), section_id: z.string().optional(),
});

export function createDocsSearch(client: LiteClient) {
  const indexName = FUMADOCS_INDEX;
  async function request(query: string, locale: Locale, page: number, distinct: number) {
    const { results: [result] } = await client.searchForHits<BaseIndex>({
      requests: [{
        indexName, query, page, distinct, hitsPerPage: SEARCH_HITS_PER_PAGE,
        facetFilters: [`tag:${locale}`], attributesToHighlight: [],
      }],
    });
    const hits = result.hits.map((raw) => {
      const hit = hitSchema.parse(raw);
      const url = new URL(hit.url, SITE_URL);
      const href = transformResultUrl(url.href);
      if (!href || url.pathname.includes('//') || splitLocalePath(href).locale !== locale) {
        throw new Error('Invalid docs search destination');
      }
      return { ...raw, url: href };
    });
    return { ...result, hits };
  }

  return {
    dialog(locale: Locale): AlgoliaOptions {
      return {
        client, indexName, locale,
        async onSearch(query) {
          const result = await request(query, locale, 0, 2);
          const hits = result.hits.map((hit) => ({ ...hit, url: localizedHref(hit.url, locale) }));
          return { results: [{ ...result, hits }] };
        },
      };
    },
    async page(query: string, locale: Locale, page: number) {
      const result = await request(query, locale, page, 1);
      const hits = result.hits.map((hit) => ({
        id: hit.objectID,
        href: hit.section_id ? `${hit.url}#${hit.section_id}` : hit.url,
        title: [{ text: hit.section || hit.title, marked: false }],
        breadcrumb: hit.section && hit.section !== hit.title ? [hit.title] : [],
      }));
      return { ...pagination.parse(result), hits };
    },
  };
}

function configuredSearch() {
  if (process.env.NEXT_PUBLIC_DOCS_SEARCH !== 'fumadocs') return null;
  const appId = process.env.NEXT_PUBLIC_ALGOLIA_APP_ID?.trim();
  const key = process.env.NEXT_PUBLIC_ALGOLIA_SEARCH_KEY?.trim();
  if (!appId || !key) throw new Error('Fumadocs search requires a public app ID and search-only key');
  return createDocsSearch(liteClient(appId, key));
}

export const fumadocsSearch = configuredSearch();
