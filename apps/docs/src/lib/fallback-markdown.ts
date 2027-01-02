import type { Locale } from './urls.ts';

/** Compiled exports holding an English page's Markdown with its links in each fallback locale. */
export const FALLBACK_EXPORTS = {
  'zh-Hans': '_markdownZh',
  ja: '_markdownJa',
} as const satisfies Record<Exclude<Locale, 'en'>, string>;
