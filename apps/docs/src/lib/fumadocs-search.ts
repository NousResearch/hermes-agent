import type { LiteClient } from 'algoliasearch/lite';
import type { BaseIndex } from 'fumadocs-core/search/algolia';
import { z } from 'zod';
import { FUMADOCS_INDEX, transformResultUrl } from './search.ts';
import { splitLocalePath, type Locale } from './urls.ts';

const pagination = z.object({ page: z.int().nonnegative(), nbPages: z.int().nonnegative(), nbHits: z.int().nonnegative() });
const hitSchema = z.object({
  objectID: z.string(), title: z.string(), content: z.string(), url: z.string(),
  section: z.string().optional(), section_id: z.string().optional(),
});

export function createDocsSearch(client: LiteClient) {
  const indexName = FUMADOCS_INDEX;
  return {
    options: { client, indexName },
    async page(query: string, locale: Locale, page: number) {
      const { results: [result] } = await client.searchForHits<BaseIndex>({
        requests: [{
          indexName, query, page, distinct: 1, hitsPerPage: 20,
          filters: `tag:${locale}`, attributesToHighlight: [],
        }],
      });
      const hits = result.hits.flatMap((raw) => {
        const hit = hitSchema.safeParse(raw).data;
        if (!hit) return [];
        const url = transformResultUrl(hit.url);
        if (!url || splitLocalePath(url).locale !== locale) return [];
        return [{
          id: hit.objectID,
          content: hit.content,
          href: hit.section_id ? `${url}#${hit.section_id}` : url,
          title: hit.section || hit.title,
          breadcrumb: hit.section && hit.section !== hit.title ? hit.title : null,
        }];
      });
      return { ...pagination.parse(result), hits };
    },
  };
}
