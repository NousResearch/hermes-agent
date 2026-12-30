// Runs BEFORE the app's module graph (see src/entry.ts): the localStorage cache
// must match this machine's shared preferences before any store module reads
// it, or a plain-atom store keeps a stale value and its next write clobbers the
// host's. A static import order cannot promise that (a bundler hoists shared
// chunks above the entry body, and ESM evaluates sibling imports before a
// top-level await settles), so the app is loaded only after `bootRenderer`
// hydrated. Keep this module's imports free of stores.
// Native Desktop's preload hands the snapshot over synchronously. A browser
// asks the server that serves it, bounded so an unreachable host never holds
// the first paint for long (then it boots on its local cache).
import { readBootLanguage } from '@/i18n/boot-language'
import { browserApi, browserBootstrap } from '@/lib/browser-transport'
import { setBrowserUiPreferencesBootSnapshot } from '@/lib/browser-ui-preferences'

import { captureOwnPreferences, hydrateFromSnapshot, type UiPreferencesSnapshot } from './sync'

const BROWSER_FIRST_READ_MS = 1500

function isUiPreferencesSnapshot(value: unknown): value is UiPreferencesSnapshot {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return false
  }

  const candidate = value as Record<string, unknown>

  return (
    typeof candidate.exists === 'boolean' &&
    typeof candidate.revision === 'number' &&
    candidate.values !== null &&
    typeof candidate.values === 'object' &&
    !Array.isArray(candidate.values) &&
    (candidate.generation === undefined || typeof candidate.generation === 'string')
  )
}

async function browserSnapshot(): Promise<null | UiPreferencesSnapshot> {
  const bootstrap = browserBootstrap()

  if (!bootstrap) {
    return null
  }

  readBootLanguage(bootstrap)

  const read = browserApi<UiPreferencesSnapshot>(bootstrap, {
    path: '/api/ui-preferences',
    timeoutMs: BROWSER_FIRST_READ_MS
  })
    .then(value => (isUiPreferencesSnapshot(value) ? value : null))
    .catch(() => null)

  let timer: ReturnType<typeof setTimeout> | null = null

  const late = new Promise<null>(resolve => {
    timer = setTimeout(() => resolve(null), BROWSER_FIRST_READ_MS)
  })

  try {
    return await Promise.race([read, late])
  } finally {
    if (timer !== null) {
      clearTimeout(timer)
    }
  }
}

/** Hydrate this window's shared preferences, then load the app. */
export async function bootRenderer<T>(loadApp: () => Promise<T>): Promise<T> {
  if (typeof window !== 'undefined') {
    captureOwnPreferences()
    setBrowserUiPreferencesBootSnapshot(null)
    const nativeSnapshot = window.hermesDesktop?.uiPreferences?.snapshot
    const snapshot = nativeSnapshot ?? (await browserSnapshot())

    if (!nativeSnapshot && snapshot) {
      setBrowserUiPreferencesBootSnapshot(snapshot)
    }

    hydrateFromSnapshot(snapshot)
  }

  try {
    return await loadApp()
  } finally {
    setBrowserUiPreferencesBootSnapshot(null)
  }
}
