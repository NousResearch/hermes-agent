import { defineI18n } from 'fumadocs-core/i18n';
import { notFound } from 'next/navigation';
import { LOCALES } from './urls.ts';

export const i18n = defineI18n({
  defaultLanguage: 'en',
  languages: [...LOCALES],
  parser: 'dir',
  hideLocale: 'default-locale',
  fallbackLanguage: 'en',
});

export function routeLocale(lang: string) {
  return i18n.languages.find((locale) => locale === lang) ?? notFound();
}
