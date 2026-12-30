/**
 * The Webapp's early look at the saved language. `I18nProvider` reads `display.language` once the
 * app is running, and only then would a non-English window start downloading its translations. This
 * asks the same server for the same setting next to the first preferences read, so `main.tsx` can
 * start that download as soon as the app's code is in. It only warms the cache: the provider's own
 * read still decides which language shows. Native Desktop loads these files from disk and skips it.
 *
 * Runs before the app (`lib/ui-preferences/boot`): keep translations and stores out of the imports.
 */
import { browserApi, type BrowserBootstrap } from '@/lib/browser-transport'
import { initialGatewayProfile } from '@/lib/platform'

const READ_TIMEOUT_MS = 5000

let early: null | Promise<unknown> = null

/** Ask for the profile's saved language now; a failure just means nothing is warmed. */
export function readBootLanguage(bootstrap: BrowserBootstrap): void {
  early = browserApi<{ display?: { language?: unknown } } | null>(bootstrap, {
    path: '/api/config?include_defaults=false',
    profile: initialGatewayProfile(),
    timeoutMs: READ_TIMEOUT_MS
  }).then(
    config => config?.display?.language,
    () => undefined
  )
}

/** The answer to `readBootLanguage`, or `null` when this window never asked. */
export function bootLanguage(): null | Promise<unknown> {
  return early
}
