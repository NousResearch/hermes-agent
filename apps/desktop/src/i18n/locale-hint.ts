/** Last locale an authoritative decision (saved config or an explicit user
 *  pick) landed on. A first-paint hint only — config stays authoritative, so
 *  a stale or hand-edited value self-corrects on the normal startup read. */
export const LOCALE_HINT_STORAGE_KEY = 'desktop.i18n.localeHint'

export function readLocaleHint(): string | null {
  try {
    return window.localStorage.getItem(LOCALE_HINT_STORAGE_KEY)
  } catch {
    return null
  }
}
