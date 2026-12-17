import { en } from './en'
import type { BundledLocale, Translations } from './types'

/** The only catalog compiled into the app: English. Every other language is a
 *  language pack (`<lang>.desktop.yaml`) installed on demand and delivered by
 *  the backend over `i18n.catalog`, or a plugin registration — both resolve
 *  through `resolveTranslations()` in `./registry`, layered over English. The
 *  `<lang>.ts` sources stay on disk as the pack exporter's input; importing
 *  one here would ship it in the bundle again. */
export const TRANSLATIONS: { en: Translations } & Partial<Record<BundledLocale, Translations>> = { en }

export const BUNDLED_LOCALES = Object.keys(TRANSLATIONS) as readonly BundledLocale[]

export function isBundledLocale(value: unknown): value is BundledLocale {
  return typeof value === 'string' && Object.hasOwn(TRANSLATIONS, value)
}
