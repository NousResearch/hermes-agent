import type { MetadataRoute } from 'next';
import { source } from '@/lib/source';
import { canonicalUrl, LOCALES } from '@/lib/urls';

export default function sitemap(): MetadataRoute.Sitemap {
  return LOCALES.flatMap((locale) => source.getPages(locale).map((page) => {
    const url = canonicalUrl(page.url);
    const en = canonicalUrl(source.getPage(page.slugs, 'en')?.url ?? page.url);
    const languages = Object.fromEntries(LOCALES.map((language) => [
      language, canonicalUrl(source.getPage(page.slugs, language)?.url ?? page.url),
    ]));
    return { url, alternates: { languages: { ...languages, 'x-default': en } } };
  }));
}
