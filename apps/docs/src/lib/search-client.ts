import { liteClient } from 'algoliasearch/lite';
import { createDocsSearch } from './fumadocs-search';
import { publicSearchConfig } from './search';

const { appId, apiKey } = publicSearchConfig();
export const fumadocsSearch = createDocsSearch(liteClient(appId, apiKey));
