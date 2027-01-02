import { docs } from '../../.source/dynamic';
import { loader } from 'fumadocs-core/source';
import { documentSlugs } from './content.mjs';
import { i18n } from './i18n';
import { navigation } from './navigation';
import { DOCS_BASE_PATH, localizedHref } from './urls';

export const source = loader({
  baseUrl: DOCS_BASE_PATH,
  url: (slugs, locale) => localizedHref(slugs.join('/'), locale === 'zh-Hans' || locale === 'tr' ? locale : 'en'),
  source: docs.toFumadocsSource(),
  i18n,
  pageTree: navigation,
  slugs: (file, next) => typeof file.data.slug === 'string'
    ? documentSlugs(file.path, file.data.slug)
    : next(),
});

export type DocPage = ReturnType<typeof source.getPages>[number];
