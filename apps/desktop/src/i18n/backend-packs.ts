/**
 * Backend-delivered language packs. A Hermes language-pack plugin (or a user
 * overlay under `$HERMES_HOME/locales/`) ships `<lang>.desktop.yaml`; the
 * gateway serves the flattened strings over `i18n.catalog {lang, surface:
 * 'desktop'}` and the selectable languages over `i18n.languages`. Both land
 * in the app-locale registry under source `backend`, merged over the bundled
 * catalog exactly like a plugin registration.
 *
 * Pure: the caller hands in the JSON-RPC door. Older gateways predate both
 * methods — method-not-found is silence, not an error, and any other failure
 * leaves whatever the registry already holds (never blank the UI over i18n).
 */

import type { LocaleSurface } from '@hermes/shared'
import { isRecord } from '@hermes/shared/i18n'
import { atom } from 'nanostores'

import { isMissingRpcMethod } from '@/lib/gateway-rpc'

import { isBundledLocale } from './catalog'
import {
  type AppLocaleRegistration,
  normalizeLocaleId,
  registeredLocaleMeta,
  replaceAppLocaleSource,
  unregisterAppLocaleSource
} from './registry'

export type BackendLocaleRequest = <T>(method: string, params: Record<string, unknown>) => Promise<T>

/** One row of `i18n.languages` (`agent.i18n.language_options()`). */
export interface BackendLanguageOption {
  id: string
  endonym?: string
  rtl?: boolean
  source?: string
  /** Surfaces some backend layer has strings for. Absent on older backends. */
  surfaces?: LocaleSurface[]
}

/** Where an offered-but-not-installed pack row comes from: the plugin catalog. */
const CATALOG_SOURCE = 'catalog'

/** Ids the backend offers as installable catalog packs (not installed yet). */
export const $installableLocales = atom<ReadonlySet<string>>(new Set())

/** The backend lists every language it translates for any surface (core,
 *  TUI). A language the Desktop does not bundle renders in English unless the
 *  backend has Desktop strings for it, so only those enter the picker. Rows
 *  without `surfaces` (older backends) are kept. */
function hasDesktopStrings(id: string, row: BackendLanguageOption): boolean {
  return isBundledLocale(id) || !Array.isArray(row.surfaces) || row.surfaces.includes(DESKTOP_SURFACE)
}

/** `i18n.catalog` reply: the pack + overlay layer for one surface, flat. */
export interface BackendLocaleCatalog {
  lang: string
  surface: string
  messages: Record<string, string>
}

export const DESKTOP_SURFACE = 'desktop'

function languageRows(value: unknown): BackendLanguageOption[] {
  const rows = isRecord(value) && Array.isArray(value.languages) ? value.languages : Array.isArray(value) ? value : []

  return rows.filter(
    (row): row is BackendLanguageOption => isRecord(row) && typeof row.id === 'string' && row.id.trim() !== ''
  )
}

function catalogMessages(value: unknown): Record<string, string> {
  if (!isRecord(value) || !isRecord(value.messages)) {
    return {}
  }

  const messages: Record<string, string> = {}

  for (const [key, text] of Object.entries(value.messages)) {
    if (typeof text === 'string') {
      messages[key] = text
    }
  }

  return messages
}

async function tolerant<T>(call: () => Promise<T>): Promise<T | null> {
  try {
    return await call()
  } catch (error) {
    if (!isMissingRpcMethod(error)) {
      console.debug('[i18n] backend language pack unavailable', error)
    }

    return null
  }
}

/**
 * Pull the backend's language list plus the desktop pack for `lang` and swap
 * them into the registry's `backend` layer. `isCurrent` guards the apply: a
 * profile switch or a newer language pick mid-flight must not write a stale
 * pack over the winner's. Resolves whether the backend answered (and its
 * layer is now the registry's).
 */
export async function syncBackendLocalePacks(
  request: BackendLocaleRequest,
  lang: null | string,
  isCurrent: () => boolean = () => true
): Promise<boolean> {
  const result = await applyBackendLocalePacks(request, lang, isCurrent)

  if (result.applied && !result.delivered && lang && $installableLocales.get().has(normalizeLocaleId(lang)) && isCurrent()) {
    // The server decides from its own saved profile, never a renderer preference.
    const restored = await tolerant(() => request<{ installed: boolean }>('i18n.restore', {}))

    if (restored?.installed && isCurrent()) {
      return (await applyBackendLocalePacks(request, lang, isCurrent)).applied
    }
  }

  return result.applied
}

/** Drop the backend layer and its install offers: they belonged to the
 *  previous scope's backend, which may offer different packs. */
export function dropBackendLocalePacks(): void {
  unregisterAppLocaleSource('backend')
  $installableLocales.set(new Set())
}

interface BackendLocaleSync {
  /** The backend answered and its layer is now the registry's. */
  applied: boolean
  /** That layer carries Desktop strings for the requested language. */
  delivered: boolean
}

async function applyBackendLocalePacks(
  request: BackendLocaleRequest,
  lang: null | string,
  isCurrent: () => boolean
): Promise<BackendLocaleSync> {
  const wanted = lang ? normalizeLocaleId(lang) : ''

  const [languages, catalog] = await Promise.all([
    tolerant(() => request<unknown>('i18n.languages', {})),
    wanted ? tolerant(() => request<unknown>('i18n.catalog', { lang: wanted, surface: DESKTOP_SURFACE })) : null
  ])

  if (!isCurrent()) {
    return { applied: false, delivered: false }
  }

  if (languages === null && catalog === null) {
    // Nothing answered (old backend, socket dropped): keep the current layer.
    return { applied: false, delivered: false }
  }

  const registrations = new Map<string, { id: string } & AppLocaleRegistration>()
  const installable = new Set<string>()

  for (const row of languageRows(languages)) {
    const id = normalizeLocaleId(row.id)

    if (id && hasDesktopStrings(id, row)) {
      if (row.source === CATALOG_SOURCE) {
        installable.add(id)
      }

      registrations.set(id, {
        id,
        endonym: typeof row.endonym === 'string' ? row.endonym : undefined,
        rtl: typeof row.rtl === 'boolean' ? row.rtl : undefined
      })
    }
  }

  const messages = catalogMessages(catalog)
  const delivered = Boolean(wanted) && Object.keys(messages).length > 0

  if (delivered) {
    const existing = registrations.get(wanted) ?? { id: wanted }
    registrations.set(wanted, { ...existing, translations: messages })
  }

  if (languages !== null) {
    $installableLocales.set(installable)
  }

  replaceAppLocaleSource('backend', [...registrations.values()])

  return { applied: true, delivered }
}

/**
 * Make `lang` renderable before an explicit pick switches to it: install its
 * pack when the backend offers it from the catalog (`i18n.install`, which
 * only installs — the pick itself persists `display.language`), then reload
 * the language list and its desktop catalog. English is compiled in and
 * never downloads; a language no backend pack covers (a plugin registration)
 * needs nothing. Throws when the install fails or the catalog does not
 * arrive, so the picker reports it instead of silently rendering English.
 * `isCurrent` guards the layer swap like `syncBackendLocalePacks`'s: a scope
 * that changed mid-install resolves quietly and its caller drops the pick.
 */
export async function ensureBackendLocalePack(
  request: BackendLocaleRequest,
  lang: string,
  isCurrent: () => boolean = () => true
): Promise<void> {
  const id = normalizeLocaleId(lang)

  if (!id || isBundledLocale(id)) {
    return
  }

  const needsInstall = $installableLocales.get().has(id)

  if (!needsInstall && !isBackendPackLocale(id)) {
    return
  }

  if (needsInstall) {
    await request<unknown>('i18n.install', { lang: id })
  }

  const { applied, delivered } = await applyBackendLocalePacks(request, id, isCurrent)

  if (!isCurrent()) {
    return
  }

  if (!applied || !delivered) {
    throw new Error(`The ${id} language pack did not load`)
  }
}

/** A language only the backend's pack layer provides (not a plugin's). */
function isBackendPackLocale(id: string): boolean {
  const sources = registeredLocaleMeta(id).map(entry => entry.source)

  return sources.includes('backend') && !sources.some(source => source.startsWith('plugin:'))
}
