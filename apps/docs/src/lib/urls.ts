export const SITE_URL = 'https://hermesagent.com';
export const LEGACY_SITE_URL = 'https://hermes-agent.nousresearch.com';
export const DOCS_BASE_PATH = '/docs';
export const LOCALES = ['en', 'zh-Hans', 'ja'] as const;

/** The skills and plugins catalogs moved off /docs; the edge 308s the old hubs here. */
export const MARKETPLACE_URL = {
  skills: `${SITE_URL}/marketplace?kind=skills`,
  plugins: `${SITE_URL}/marketplace?kind=plugins`,
} as const;
export type Locale = (typeof LOCALES)[number];

/** Narrow a framework-supplied locale; anything unregistered reads as English. */
export function toLocale(value?: string): Locale {
  return LOCALES.find((locale) => locale === value) ?? 'en';
}

function isOutsidePath(href: string): boolean {
  return /^(?:[a-z][a-z\d+.-]*:|\/\/|#)/i.test(href);
}

function hasPrefix(path: string, prefix: string): boolean {
  return path === prefix || path.startsWith(`${prefix}/`);
}

/** Return the logical page path, independent of its deployment and language. */
export function splitLocalePath(href: string): { locale: Locale; path: string } {
  const suffixIndex = href.search(/[?#]/);
  const suffix = suffixIndex < 0 ? '' : href.slice(suffixIndex);
  let path = suffixIndex < 0 ? href : href.slice(0, suffixIndex);
  if (hasPrefix(path, DOCS_BASE_PATH)) path = path.slice(DOCS_BASE_PATH.length);
  const locale = LOCALES.find((candidate) => candidate !== 'en' && hasPrefix(path, `/${candidate}`)) ?? 'en';
  if (locale !== 'en') path = path.slice(`/${locale}`.length);
  return { locale, path: (path || '/') + suffix };
}

function localePath(href: string, locale: Locale): string {
  const { path } = splitLocalePath(href.startsWith('/') ? href : `/${href}`);
  return locale === 'en' ? path : `/${locale}${path === '/' ? '' : path}`;
}

export function localizedHref(href: string, locale: Locale = 'en'): string {
  if (isOutsidePath(href)) return href;
  return DOCS_BASE_PATH + localePath(href, locale).replace(/^([^?#]*?)\/+(?=[?#]|$)/, '$1');
}

export function publicHref(href: string): string {
  if (isOutsidePath(href)) return href;
  const path = href.startsWith('/') ? href : `/${href}`;
  return hasPrefix(path.split(/[?#]/, 1)[0], DOCS_BASE_PATH) ? path : `${DOCS_BASE_PATH}${path}`;
}

export function canonicalUrl(href: string): string {
  const url = new URL(publicHref(href), SITE_URL);
  url.pathname = url.pathname.replace(/\/+$/, '');
  return url.href;
}
