import type { BundledLocale } from './types'

export const BUNDLED_LOCALES: readonly BundledLocale[] = [
  'en',
  'zh',
  'zh-hant',
  'ja',
  'ar',
  'ru',
  'fr',
  'de',
  'es'
]

const BUNDLED_LOCALE_SET: ReadonlySet<string> = new Set(BUNDLED_LOCALES)

export function isBundledLocale(value: unknown): value is BundledLocale {
  return typeof value === 'string' && BUNDLED_LOCALE_SET.has(value)
}
