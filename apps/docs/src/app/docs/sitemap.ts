import type { MetadataRoute } from 'next';
import { source } from '@/lib/source';
import { canonicalUrl, LOCALES } from '@/lib/urls';

export default function sitemap(): MetadataRoute.Sitemap {
  return LOCALES.flatMap((locale) => source.getPages(locale).map((page) => {
    const url = canonicalUrl(page.url);
    const languages = Object.fromEntries(LOCALES.map((alternate) => [
      alternate, canonicalUrl(source.getPage(page.slugs, alternate)?.url ?? page.url),
    ]));
    return {
      url,
      alternates: { languages: { ...languages, 'x-default': canonicalUrl(source.getPage(page.slugs, 'en')?.url ?? page.url) } },
    };
  }));
}
