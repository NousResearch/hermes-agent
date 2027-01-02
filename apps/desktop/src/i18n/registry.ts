/**
 * App-locale registry — the runtime half of the desktop catalog. `catalog.ts`
 * is what ships in the binary; this registry layers languages that arrive
 * later: a plugin's `host.i18n.registerAppLocale` / `ctx.i18n.registerAppLocale`
 * (source `plugin:<id>`), and the backend's `.desktop.yaml` language packs
 * delivered over `i18n.catalog` (source `backend`). Every registration is
 * PARTIAL: it merges over the bundled catalog for that id (or English for a
 * new language) via `mergeTranslations`; a pack string sitting where English
 * has a function is wrapped into a positional `{0}`/`{1}` formatter.
 *
 * Resolution order for one id: bundled <id> (or en) → the redesigned shell's
 * wording overlay when this window renders that shell (`./redesign`) →
 * registrations in the order they arrived (last wins per key), so packs win
 * over both shells' wording. `$appLocaleVersion` bumps on every change so
 * React translators re-resolve; the shell is read per call from the
 * presentation leaf, so a toggle flip re-resolves without a reload. Picker
 * metadata (endonym, English name, direction) is composed with the bundled
 * table in `./languages`.
 *
 * English and its redesign overlay are in the boot bundle; the other eight
 * locales are code-split. Resolving one whose chunk has not landed answers
 * with English for this tick and starts the import; `ensureBundledCopy` bumps
 * the version once it arrives, so subscribers repaint in the target locale.
 * An import that fails is retried once (`./lazy-store`); a locale whose retry
 * also failed keeps English until `resetLazyCatalogs` — an explicit locale
 * pick, a shell switch or a gateway reconnect — asks again.
 */

import {
  adaptStringOverrides,
  type FlatMessages,
  isRecord,
  mergeTranslations,
  type TranslationOverride,
  unflattenMessages
} from '@hermes/shared/i18n'
import { atom } from 'nanostores'

import { brandTranslations, brandingSignature } from '@/lib/branding'
import { portalPresentation } from '@/store/shell-presentation'

import {
  bundledCatalog,
  EN_CATALOG,
  isBundledCatalogFailed,
  isBundledCatalogLoaded,
  isBundledLocale,
  loadBundledCatalog,
  resetBundledCatalogs
} from './catalog'
import {
  isRedesignOverlayFailed,
  isRedesignOverlayLoaded,
  loadRedesignOverlay,
  redesignCatalog,
  resetRedesignOverlays
} from './redesign'
import type { BundledLocale, Locale, Translations } from './types'

/** Who registered a language: the backend's pack layer, a plugin, or app code. */
export type AppLocaleSource = 'app' | 'backend' | `plugin:${string}`

export interface AppLocaleRegistration {
  /** Native name shown in the switcher (`Polski`). Falls back to the shared
   *  endonym table, then the id. */
  endonym?: string
  /** Search-only English name (`Polish`) so an English speaker can find it. */
  englishName?: string
  /** Right-to-left script — drives `<html dir>`. */
  rtl?: boolean
  /** The strings. Either a nested partial of `Translations` (TypeScript
   *  plugins) or a flat `{ "common.save": "Zapisz" }` map (YAML packs).
   *  Missing keys fall back to the bundled catalog, then English. */
  translations?: FlatMessages | Record<string, unknown> | TranslationOverride<Translations>
}

/** What one source said about a language, minus the strings. */
export interface RegisteredLocaleMeta {
  endonym?: string
  englishName?: string
  rtl?: boolean
  source: AppLocaleSource
}

interface Entry extends RegisteredLocaleMeta {
  id: Locale
  /** Nested, already unflattened; adapted against the base at resolve time. */
  translations?: Record<string, unknown>
}

/** Which shell's wording a catalog is in. Classic is the base catalog verbatim. */
export type ShellWording = 'classic' | 'redesign'

const entries = new Map<Locale, Entry[]>()
const resolved = new Map<string, { version: number; value: Translations }>()

/** Bumps whenever a language is registered or dropped. Translators key on it. */
export const $appLocaleVersion = atom(0)

const bump = () => {
  resolved.clear()
  $appLocaleVersion.set($appLocaleVersion.get() + 1)
}

/** Lowercase, `_` → `-`, trimmed — the same identity the backend uses. */
export function normalizeLocaleId(id: string): string {
  return id.trim().toLowerCase().replace(/_/g, '-')
}

function baseCatalog(id: Locale): Translations {
  return (isBundledLocale(id) ? bundledCatalog(id) : undefined) ?? EN_CATALOG
}

function toTree(translations: AppLocaleRegistration['translations'], base: Translations): Record<string, unknown> {
  if (!isRecord(translations)) {
    return {}
  }

  const flat = Object.keys(translations).some(key => key.includes('.'))

  if (!flat) {
    return translations
  }

  const leaves: FlatMessages = {}

  for (const [key, value] of Object.entries(translations)) {
    if (typeof value === 'string') {
      leaves[key] = value
    }
  }

  return unflattenMessages(leaves, base)
}

function makeEntry(id: Locale, registration: AppLocaleRegistration, source: AppLocaleSource): Entry {
  return {
    id,
    source,
    endonym: registration.endonym?.trim() || undefined,
    englishName: registration.englishName?.trim() || undefined,
    rtl: registration.rtl,
    translations: registration.translations ? toTree(registration.translations, baseCatalog(id)) : undefined
  }
}

/**
 * Register (or replace) a language for one source. Returns a disposer that
 * drops exactly this registration; other sources' entries for the same id
 * stay. An empty id is a no-op. Registering does NOT change the active
 * locale — that stays with `display.language`.
 */
export function registerAppLocale(
  rawId: string,
  registration: AppLocaleRegistration,
  source: AppLocaleSource = 'app'
): () => void {
  const id = normalizeLocaleId(rawId)

  if (!id) {
    return () => {}
  }

  const entry = makeEntry(id, registration, source)

  const list = (entries.get(id) ?? []).filter(existing => existing.source !== source)
  list.push(entry)
  entries.set(id, list)
  bump()

  return () => {
    const current = entries.get(id)

    if (!current) {
      return
    }

    const next = current.filter(existing => existing !== entry)

    if (next.length) {
      entries.set(id, next)
    } else {
      entries.delete(id)
    }

    bump()
  }
}

/** Drop every language one source registered (the backend layer on a profile
 *  switch, a plugin on unload). */
export function unregisterAppLocaleSource(source: AppLocaleSource): void {
  if (dropSource(source)) {
    bump()
  }
}

/** Atomically swap one source's whole set of languages — one version bump,
 *  so a refresh never paints an intermediate "no languages" state, and none
 *  when the set is what the source already holds: every agent switch re-syncs
 *  the backend layer, and a bump re-renders every translated component. */
export function replaceAppLocaleSource(
  source: AppLocaleSource,
  registrations: ReadonlyArray<{ id: string } & AppLocaleRegistration>
): void {
  const next = registrations.flatMap(({ id: rawId, ...registration }) => {
    const id = normalizeLocaleId(rawId)

    return id ? [makeEntry(id, registration, source)] : []
  })

  if (holdsExactly(source, next)) {
    return
  }

  dropSource(source)

  for (const entry of next) {
    entries.set(entry.id, [...(entries.get(entry.id) ?? []), entry])
  }

  bump()
}

// Packs are flat strings, so their JSON is their identity.
const entryIdentity = ({ endonym, englishName, id, rtl, translations }: Entry) =>
  JSON.stringify([id, endonym, englishName, rtl, translations])

/** `source` holds exactly `next`, each entry still last (winning) for its id. */
function holdsExactly(source: AppLocaleSource, next: Entry[]): boolean {
  const held = [...entries.values()].flat().filter(entry => entry.source === source)

  return (
    held.length === next.length &&
    next.every(entry => {
      const list = entries.get(entry.id)
      const winner = list?.[list.length - 1]

      return winner?.source === source && entryIdentity(winner) === entryIdentity(entry)
    })
  )
}

function dropSource(source: AppLocaleSource): boolean {
  let changed = false

  for (const [id, list] of entries) {
    const next = list.filter(entry => entry.source !== source)

    if (next.length !== list.length) {
      changed = true

      if (next.length) {
        entries.set(id, next)
      } else {
        entries.delete(id)
      }
    }
  }

  return changed
}

export function isRegisteredLocale(value: unknown): value is Locale {
  return typeof value === 'string' && entries.has(value)
}

/** Ids at least one source registered, in registration order. */
export function registeredLocaleIds(): Locale[] {
  return [...entries.keys()]
}

/** Per-source metadata for one id (registration order). */
export function registeredLocaleMeta(locale: Locale): RegisteredLocaleMeta[] {
  return (entries.get(locale) ?? []).map(({ endonym, englishName, rtl, source }) => ({
    endonym,
    englishName,
    rtl,
    source
  }))
}

/** The wording a window renders: the redesign's when it shows the portal shell (never a popped-out
 *  Browser, which always renders classic). */
export function shellWordingFor(portalShell: boolean): ShellWording {
  return portalShell ? 'redesign' : 'classic'
}

/** THIS window's wording right now, for translators outside React. */
export function currentShellWording(): ShellWording {
  return shellWordingFor(portalPresentation())
}

/** Locales whose copy is still landing, keyed to the repaint that follows. Holds no load state
 *  (the `lazy-store` instances own that): a second resolve — `resolveTranslations` also runs from
 *  non-React translators on every call — joins the pending repaint instead of requesting again or
 *  bumping twice for one landing. */
const pendingRepaints = new Map<BundledLocale, Promise<void>>()

/**
 * Start the code-split chunks a resolution needs, without waiting. A chunk that is still in flight
 * (or failed) is never requested again, and a locale's base catalog and overlay share ONE version
 * bump, so a foreign-locale boot repaints once. That bump makes every subscriber re-resolve.
 */
function ensureBundledCopy(locale: Locale, shell: ShellWording): void {
  if (!isBundledLocale(locale) || pendingRepaints.has(locale)) {
    return
  }

  const loads: Promise<unknown>[] = []

  if (!isBundledCatalogLoaded(locale) && !isBundledCatalogFailed(locale)) {
    loads.push(loadBundledCatalog(locale))
  }

  if (shell === 'redesign' && !isRedesignOverlayLoaded(locale) && !isRedesignOverlayFailed(locale)) {
    loads.push(loadRedesignOverlay(locale))
  }

  if (!loads.length) {
    return
  }

  pendingRepaints.set(
    locale,
    Promise.all(loads).then(chunks => {
      pendingRepaints.delete(locale)

      // A failed chunk resolves `undefined`; only a landed one is worth a repaint.
      if (chunks.some(chunk => chunk !== undefined)) {
        bump()
      }
    })
  )
}

/** Start `locale`'s missing copy; the promise settles once it landed or gave up, and is
 *  `null` when there is nothing to wait for. A caller switching language waits on it so the
 *  strings, the runtime locale and the document direction change together. */
export function loadLocaleCopy(locale: Locale, shell: ShellWording = currentShellWording()): null | Promise<void> {
  ensureBundledCopy(locale, shell)

  return isBundledLocale(locale) ? (pendingRepaints.get(locale) ?? null) : null
}

/** Download `locale`'s copy before anything renders in it. No repaint: the provider that switches to
 *  the locale finds the chunks in memory, or joins the same download. */
export function warmLocaleCopy(locale: Locale): void {
  if (!isBundledLocale(locale)) {
    return
  }

  void loadBundledCatalog(locale)

  if (currentShellWording() === 'redesign') {
    void loadRedesignOverlay(locale)
  }
}

/** Ask again for chunks whose imports gave up. An explicit locale pick or a shell switch is the user
 *  saying "I want this wording now", and a gateway reconnect means the Webapp's chunk server is
 *  back — a transient failure must not keep the window in English for the life of the window. The
 *  bump is what makes subscribers resolve (and so request) again; nothing failed, nothing repaints. */
export function resetLazyCatalogs(): void {
  const catalogsFailed = resetBundledCatalogs()
  const overlaysFailed = resetRedesignOverlays()

  if (catalogsFailed || overlaysFailed) {
    bump()
  }
}

/** The merged catalog for `locale` in `shell`'s wording: bundled (or English),
 *  the redesign overlay when asked, then every registration layered on.
 *  Memoized per (locale, shell) and registry version. A bundled locale whose
 *  chunk has not loaded resolves to English now and repaints after the bump. */
export function resolveTranslations(locale: Locale, shell: ShellWording = currentShellWording()): Translations {
  ensureBundledCopy(locale, shell)

  const version = $appLocaleVersion.get()
  const cacheKey = `${shell}:${locale}:${brandingSignature()}`
  const cached = resolved.get(cacheKey)

  if (cached && cached.version === version) {
    return cached.value
  }

  let value = shell === 'redesign' ? redesignCatalog(locale, baseCatalog(locale)) : baseCatalog(locale)

  for (const entry of entries.get(locale) ?? []) {
    if (entry.translations) {
      value = mergeTranslations<Translations>(
        value,
        adaptStringOverrides(value, entry.translations) as TranslationOverride<Translations>
      )
    }
  }

  value = brandTranslations(value)
  resolved.set(cacheKey, { version, value })

  return value
}

/** Test seam: forget every registration. */
export function resetAppLocaleRegistry(): void {
  entries.clear()
  bump()
}

/** The string trees every source registered for `locale`, in arrival order (last wins). For layers
 *  that resolve their own slice of a pack, such as the redesigned shell's copy modules. */
export function registeredTranslations(locale: string): Record<string, unknown>[] {
  return (entries.get(normalizeLocaleId(locale)) ?? []).flatMap(entry =>
    entry.translations ? [entry.translations] : []
  )
}
