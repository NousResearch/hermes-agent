import type { MetadataRoute } from 'next';
import { source } from '@/lib/source';
import { canonicalUrl, LOCALES } from '@/lib/urls';

export default function sitemap(): MetadataRoute.Sitemap {
  return LOCALES.flatMap((locale) => source.getPages(locale).map((page) => {
    const url = canonicalUrl(page.url);
    const en = canonicalUrl(source.getPage(page.slugs, 'en')?.url ?? page.url);
    const zh = canonicalUrl(source.getPage(page.slugs, 'zh-Hans')?.url ?? page.url);
    return { url, alternates: { languages: { en, 'zh-Hans': zh, 'x-default': en } } };
  }));
}
