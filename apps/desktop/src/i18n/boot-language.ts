/**
 * The Webapp's early read of the saved language. `I18nProvider` reads the profile's config once the
 * app is running, and only then would a non-English window start downloading its translations. This
 * makes that same first read next to the first preferences read: `main.tsx` starts the download as
 * soon as the app's code is in, and the provider takes the answer instead of asking again. Native
 * Desktop loads these files from disk and skips it.
 *
 * Runs before the app (`lib/ui-preferences/boot`): keep translations and stores out of the imports.
 */
import { browserApi, type BrowserBootstrap } from '@/lib/browser-transport'
import { initialGatewayProfile } from '@/lib/platform'
import type { HermesConfigRecord } from '@/types/hermes'

const READ_TIMEOUT_MS = 5000

let early: null | Promise<HermesConfigRecord | null> = null

/** Read the starting profile's saved settings now; `null` when that fails. */
export function readBootConfig(bootstrap: BrowserBootstrap): void {
  early = browserApi<HermesConfigRecord | null>(bootstrap, {
    path: '/api/config?include_defaults=false',
    profile: initialGatewayProfile(),
    timeoutMs: READ_TIMEOUT_MS
  }).catch(() => null)
}

export function peekBootConfig(): null | Promise<HermesConfigRecord | null> {
  return early
}

/** The early answer, once: every later read must see the settings as they are then. */
export function takeBootConfig(): null | Promise<HermesConfigRecord | null> {
  const taken = early
  early = null

  return taken
}
