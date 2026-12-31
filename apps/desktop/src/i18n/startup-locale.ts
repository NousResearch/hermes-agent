import { resolveInitialLocale } from './languages'
import { readLocaleHint } from './locale-hint'

export { LOCALE_HINT_STORAGE_KEY } from './locale-hint'

export function startupLocale() {
  return resolveInitialLocale(readLocaleHint(), globalThis.navigator?.language)
}
