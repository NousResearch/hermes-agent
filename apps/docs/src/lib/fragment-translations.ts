import type { FragmentTranslations } from './document-href.ts';
import ja from './fragment-translations.ja.json' with { type: 'json' };
import zhHans from './fragment-translations.json' with { type: 'json' };
import type { Locale } from './urls.ts';

/** English section IDs that differ, or are missing, in each translation. Japanese headings keep
 * the English ID, so its table mostly records sections that exist only in English. */
export const fragmentTranslations: Record<Locale, FragmentTranslations> = { en: {}, 'zh-Hans': zhHans, ja };
