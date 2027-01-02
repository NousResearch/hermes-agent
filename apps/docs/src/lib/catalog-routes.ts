import type { Metadata } from 'next';
import { canonicalUrl, LOCALES, localizedHref, type Locale } from './urls.ts';

export function catalogAlternates(path: string, locale: Locale): Metadata['alternates'] {
  return {
    canonical: canonicalUrl(localizedHref(path, locale)),
    languages: {
      ...Object.fromEntries(LOCALES.map((language) => [language, canonicalUrl(localizedHref(path, language))])),
      'x-default': canonicalUrl(localizedHref(path, 'en')),
    },
  };
}
