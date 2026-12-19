/**
 * App-locale registry — the runtime half of the desktop catalog. `TRANSLATIONS`
 * is what ships in the binary; this registry layers languages that arrive
 * later: a plugin's `host.i18n.registerAppLocale` / `ctx.i18n.registerAppLocale`
 * (source `plugin:<id>`), and the backend's `.desktop.yaml` language packs
 * delivered over `i18n.catalog` (source `backend`). Every registration is
 * PARTIAL: it merges over the bundled catalog for that id (or English for a
 * new language) via `mergeTranslations`; a pack string sitting where English
 * has a function is wrapped into a positional `{0}`/`{1}` formatter, and its
 * `<key>#<case>` lines (plural forms, optional parts) select among templates
 * by the language's plural rules (`messageFromCases`).
 *
 * Resolution order for one id: bundled <id> (or en) → the redesigned shell's
 * wording overlay when this window renders that shell (`./redesign`) →
 * registrations in the order they arrived (last wins per key), so packs win
 * over both shells' wording. A registration's `redesign.catalog.<key>`
 * strings are its redesign-only wording, layered right after its own strings
 * in the redesigned shell and never in classic (what `./redesign/<lang>.ts`
 * did while the language was bundled). `$appLocaleVersion` bumps on every change so
 * React translators re-resolve; the shell is read per call from the
 * presentation leaf, so a toggle flip re-resolves without a reload. Picker
 * metadata (endonym, English name, direction) is composed with the bundled
 * table in `./languages`.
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

import { portalPresentation } from '@/store/shell-presentation'

import { isBundledLocale, TRANSLATIONS } from './catalog'
import { redesignCatalog } from './redesign'
import type { Locale, Translations } from './types'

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
  /** The `redesign.catalog` slice of `translations`, re-split against the
   *  base catalog; the redesigned shell layers it over `translations`. */
  redesign?: Record<string, unknown>
}

/** Pack root of the redesigned shell's own copy (`./redesign-copy`); its
 *  `catalog` segment holds catalog keys in the redesign's wording, so no copy
 *  module may take `catalog` as its namespace. */
const REDESIGN_ROOT = 'redesign'
const REDESIGN_CATALOG_SEGMENT = 'catalog'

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
  return (isBundledLocale(id) && TRANSLATIONS[id]) || TRANSLATIONS.en
}

/** A YAML pack's `{ "common.save": "Zapisz" }`, not a TypeScript plugin's nested partial. */
const isFlatMessages = (translations: Record<string, unknown>) =>
  Object.keys(translations).some(key => key.includes('.'))

function toTree(translations: AppLocaleRegistration['translations'], base: Translations): Record<string, unknown> {
  if (!isRecord(translations)) {
    return {}
  }

  if (!isFlatMessages(translations)) {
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

const REDESIGN_CATALOG_PREFIX = `${REDESIGN_ROOT}.${REDESIGN_CATALOG_SEGMENT}.`

/** A registration's redesign-only catalog wording as a tree. A flat pack's
 *  `redesign.catalog.<key>` lines are split against `base` on their own: the
 *  whole-pack split has no guide below `redesign` (the catalog has no such
 *  key), so a dotted catalog key (`keybinds.actions["session.slot.1"]`) would
 *  come apart. A nested registration already holds the tree. */
function redesignSlice(translations: unknown, base: Translations): Record<string, unknown> | undefined {
  if (!isRecord(translations)) {
    return undefined
  }

  if (!isFlatMessages(translations)) {
    const root = translations[REDESIGN_ROOT]
    const slice = isRecord(root) ? root[REDESIGN_CATALOG_SEGMENT] : undefined

    return isRecord(slice) ? slice : undefined
  }

  const leaves: FlatMessages = {}

  for (const [key, value] of Object.entries(translations)) {
    if (key.startsWith(REDESIGN_CATALOG_PREFIX) && typeof value === 'string') {
      leaves[key.slice(REDESIGN_CATALOG_PREFIX.length)] = value
    }
  }

  return Object.keys(leaves).length ? unflattenMessages(leaves, base) : undefined
}

function makeEntry(id: Locale, registration: AppLocaleRegistration, source: AppLocaleSource): Entry {
  const base = baseCatalog(id)

  return {
    id,
    source,
    endonym: registration.endonym?.trim() || undefined,
    englishName: registration.englishName?.trim() || undefined,
    rtl: registration.rtl,
    translations: registration.translations ? toTree(registration.translations, base) : undefined,
    redesign: redesignSlice(registration.translations, base)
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

/** Some source registered strings for `locale` — not just a picker row (an
 *  installable pack the backend offers before its strings arrive). */
export function hasRegisteredTranslations(locale: Locale): boolean {
  return (entries.get(locale) ?? []).some(entry => entry.translations !== undefined)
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

/** The merged catalog for `locale` in `shell`'s wording: bundled (or English),
 *  the redesign overlay when asked, then every registration layered on.
 *  Memoized per (locale, shell) and registry version. */
export function resolveTranslations(locale: Locale, shell: ShellWording = currentShellWording()): Translations {
  const version = $appLocaleVersion.get()
  const cacheKey = `${shell}:${locale}`
  const cached = resolved.get(cacheKey)

  if (cached && cached.version === version) {
    return cached.value
  }

  let value = shell === 'redesign' ? redesignCatalog(locale, baseCatalog(locale)) : baseCatalog(locale)

  for (const entry of entries.get(locale) ?? []) {
    for (const layer of shell === 'redesign' ? [entry.translations, entry.redesign] : [entry.translations]) {
      if (layer) {
        value = mergeTranslations<Translations>(
          value,
          adaptStringOverrides(value, layer, locale) as TranslationOverride<Translations>
        )
      }
    }
  }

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
  return (entries.get(normalizeLocaleId(locale)) ?? []).flatMap(entry => (entry.translations ? [entry.translations] : []))
}
