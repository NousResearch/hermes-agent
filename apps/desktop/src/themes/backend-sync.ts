/**
 * Live skin sync from the Hermes backend.
 *
 * The backend resolves the active skin (built-in or `$HERMES_HOME/skins/*.yaml`)
 * and announces it on `gateway.ready` / `skin.changed`, and answers `config.get
 * skin` with the same payload. `ingestBackendSkin` folds that into the desktop:
 *
 *   1. Registers the converted theme in `$backendThemes` so it appears wherever a
 *      built-in does — Appearance, Cmd-K, `/skin` — with no per-surface wiring
 *      (`listAllThemes` merges this store).
 *   2. When asked to apply (an explicit change), requests the switch via
 *      `$pendingSkinApply`, which the ThemeProvider applies to that agent alone.
 *
 * `gateway.ready` seeds the baseline WITHOUT applying, so a fresh connect never
 * stomps the user's persisted desktop theme; only a genuine name change (Hermes
 * authoring/activating a skin from a prompt, or `/skin` elsewhere) repaints.
 */

import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import type { HermesSkin } from '@hermes/shared/skin'
import { atom } from 'nanostores'

import { readJson, writeJson } from '@/lib/storage'
import { $focusedWindowProfile } from '@/store/focused-agent'
import { normalizeProfileKey } from '@/store/profile'
import { $connection } from '@/store/session'

import { BUILTIN_THEMES, DEFAULT_SKIN_NAME, RETIRED_SKINS } from './presets'
import { skinToDesktopTheme } from './skin'
import { type DesktopTheme, isValidTheme } from './types'

// Cached so the boot-time paint (which runs before the gateway connects) can
// resolve a persisted skin pick synchronously, like a built-in or a user
// install. Without it the stored name failed `resolveTheme` on every launch
// and the app silently painted the default until the next `skin.changed`.
const BACKEND_THEMES_KEY = 'hermes-desktop-backend-themes-v1'

// Electron reads the active local `display.skin` before it creates the
// renderer. Seed it alongside the existing cache so an unreachable primary
// gateway cannot leave a first-time custom skin unknown to the theme registry.
const localSkinPayload = typeof window === 'undefined' ? null : (window.hermesDesktop?.localSkin ?? null)
const localSkin = localSkinPayload?.skin ?? null
const localDisplaySkinName = (localSkin?.name ?? '').trim() || null
export const localDisplaySkinProfile = localDisplaySkinName
  ? (localSkinPayload?.profile ?? '').trim() || 'default'
  : null

// Built-in names keep their desktop palette and retired names resolve to the
// default skin, so a cached theme under either is a shadow nothing should list.
const cacheable = (name: string) => !BUILTIN_THEMES[name] && !RETIRED_SKINS.has(name)

// Dropped entries are written back out, so a stale shadow (the reverted #130015
// build cached the CLI `default` skin as a second "Classic Hermes") is gone from
// disk on the first launch, not only hidden until the next registry change.
const readCached = (): Record<string, DesktopTheme> => {
  const stored = Object.entries(readJson<Record<string, unknown>>(BACKEND_THEMES_KEY) ?? {})

  const kept = Object.fromEntries(
    stored.filter((entry): entry is [string, DesktopTheme] => cacheable(entry[0]) && isValidTheme(entry[1]))
  )

  if (Object.keys(kept).length !== stored.length) {
    writeJson(BACKEND_THEMES_KEY, kept)
  }

  return kept
}

/** Skins pushed by the backend, keyed by name. Merged by `listAllThemes`. */
export const $backendThemes = atom<Record<string, DesktopTheme>>(typeof window === 'undefined' ? {} : readCached())

$backendThemes.listen(themes => writeJson(BACKEND_THEMES_KEY, themes))

/** Custom CSS carried by a user skin whose name is `default` or a desktop
 *  built-in. The palette policy keeps built-in palettes (a user `mono.yaml`
 *  must not shadow the desktop's hand-tuned mono), but the user's CSS is still
 *  the skin file's truth — keyed by the name the desktop resolves the skin
 *  under (`default` → `nous`). Merged into the active theme in context.tsx. */
export const $backendCustomCSS = atom<Record<string, string>>({})

/** Non-default backend skin name last reported per profile (seeded from
 *  `gateway.ready.profile_skins` / `gateway.ready.skin` or `skin.changed`).
 *  Used as a fallback by ThemeProvider when that profile has no explicit
 *  Desktop-side theme pick of its own. */
export const $backendProfileSkins = atom<Record<string, string>>({})

/** One-shot skin name the ThemeProvider should switch to (it clears this). */
export const $pendingSkinApply = atom<string | null>(null)

/** One-shot skin switch of an agent that is not on screen (the ThemeProvider clears this). */
export const $backgroundSkinSwitch = atom<null | { name: string; profile: string }>(null)

// Per-owner (gateway connection + profile) last skin name synced from the backend + whether it was
// ever APPLIED (vs merely seeded at connect). Keyed by owner so seeding or applying one profile's
// skin, on a multiplexed gateway or on another gateway with the same profile name, never
// suppresses or downgrades another owner's apply.
const lastSyncedByOwner = new Map<string, { applied: boolean; name: string }>()

// Every skin each owner reported, by owner (gateway connection + profile) then name.
// `$backendThemes` and `$backendCustomCSS` are keyed by skin name alone, and two profiles, or the
// same profile on two gateways, can each own a `neon.yaml` (or a `mono` with its own CSS): a copy
// that is not on screen waits here and replaces the shared entries only when its owner becomes
// the active one. A gateway switch reuses the open socket, so no fresh `gateway.ready` repaints it.
const skinsByOwner = new Map<string, Map<string, HermesSkin>>()
// Each owner's current skin name, so a gateway switch rebuilds `$backendProfileSkins` from its own.
const currentSkinByOwner = new Map<string, string>()
// The connection on screen (`''` until one is named: a single-gateway session never names it).
let activeConnectionKey = ''

const OWNER_SEPARATOR = '\u0000'
const ownerKey = (connection: string, profile: string) => `${connection}${OWNER_SEPARATOR}${profile}`

/** The connection a skin report or activation names. An unnamed one is the connection on screen:
 *  a single-gateway session and a failed reconnect (`$connection` dropped to null) name none.
 *  Reports and activations both resolve through here, so one gateway never sits under two keys. */
const ownerConnection = (connectionId?: null | string) => connectionId?.trim() || activeConnectionKey

/** Whether `$backendProfileSkins` speaks for `connectionId`'s agents. */
export const skinConnectionOnScreen = (connectionId?: null | string): boolean =>
  ownerConnection(connectionId) === activeConnectionKey

// Electron's boot-time local skin (`localSkin`): this computer's `display.skin`, i.e. the local
// gateway's, read before that gateway reports. It is the boot profile's fallback until the local
// gateway reports that profile, and it applies only while the local gateway is on screen.
let bootSkin: null | { name: string; profile: string; skin: HermesSkin } = null

/** The boot skin when the connection on screen is this computer's (`local`, or not yet named). */
const bootSkinOnScreen = () =>
  bootSkin && (!activeConnectionKey || activeConnectionKey === LOCAL_CONNECTION_ID) ? bootSkin : null

function ownedProfiles(connection: string): string[] {
  const prefix = ownerKey(connection, '')

  return [...skinsByOwner.keys()].filter(key => key.startsWith(prefix)).map(key => key.slice(prefix.length))
}

/** Test-only: reset the module's apply guard + registry between cases. */
export function __resetBackendSkinSync(): void {
  lastSyncedByOwner.clear()
  skinsByOwner.clear()
  currentSkinByOwner.clear()
  activeConnectionKey = ''
  bootSkin = null
  $backendThemes.set({})
  $backendProfileSkins.set({})
  $pendingSkinApply.set(null)
  $backgroundSkinSwitch.set(null)
  $backendCustomCSS.set({})
}

export interface IngestBackendSkinOptions {
  apply: boolean
  /** Owning profile for this skin (falls back to `skin.profile`, then `'default'`). */
  profile?: string | null
  /** From the connection on screen (default true): only its skins fill `$backendProfileSkins`
   *  and replace the shared entries; another connection's skin is kept for that connection and
   *  registers its palette (never its CSS) only under a name nothing has registered yet. */
  activeConnection?: boolean
  /** Belongs to a profile of the active connection other than the one on screen: kept for that
   *  profile and published into the name-keyed stores when it becomes active (default false). */
  background?: boolean
  /** The reporting gateway connection (omitted: the connection on screen). Its skins are kept for
   *  it and republished by `activateConnectionSkins` when it becomes the active connection. */
  connectionId?: null | string
}

const cssKeyOf = (name: string) => (name === 'default' ? DEFAULT_SKIN_NAME : name)

function syncBuiltInCustomCSS(name: string, rawCSS: string | undefined): void {
  const css = rawCSS?.trim() ?? ''
  const cssKey = cssKeyOf(name)
  const current = $backendCustomCSS.get()

  if (css) {
    if (current[cssKey] !== css) {
      $backendCustomCSS.set({ ...current, [cssKey]: css })
    }
  } else if (current[cssKey]) {
    const next = { ...current }
    delete next[cssKey]
    $backendCustomCSS.set(next)
  }
}

function recordBackendProfileSkin(profileKey: string, name: string): void {
  const currentByProfile = $backendProfileSkins.get()

  if (name === 'default' || RETIRED_SKINS.has(name)) {
    if (profileKey in currentByProfile) {
      const next = { ...currentByProfile }
      delete next[profileKey]
      $backendProfileSkins.set(next)
    }
  } else if (currentByProfile[profileKey] !== name) {
    $backendProfileSkins.set({ ...currentByProfile, [profileKey]: name })
  }
}

/** A host-scoped `gateway.ready` lists every served profile that is off the stock skin, so each
 *  profile it leaves out reports the stock skin, exactly as a live switch to it would: its fallback
 *  goes, the stylesheet on its `default` skin goes, its other remembered skins stay (they are skin
 *  files it can switch back to), and a named-skin apply baseline turns into a stock one, so
 *  switching back repaints while a later `default` report keeps its own baseline. */
export function retainBackendProfileSkins(reported: ReadonlySet<string>, connectionId?: null | string): void {
  const active = $focusedWindowProfile.get()

  // Every $backendProfileSkins entry has its skin remembered here first (ingestBackendSkin), except
  // the boot seed's, which no connection owns: the snapshot speaks for that profile too.
  const profiles = new Set(ownedProfiles(ownerConnection(connectionId)))
  const boot = bootSkinOnScreen()

  if (boot) {
    profiles.add(boot.profile)
  }

  for (const profile of profiles) {
    if (!reported.has(profile)) {
      ingestBackendSkin({ name: 'default' }, { apply: false, profile, background: profile !== active, connectionId })
    }
  }
}

function publishSkin(name: string, theme: DesktopTheme | null, customCSS: string | undefined, css: boolean): void {
  // `default` (like every retired name) is "no opinion" on the PALETTE — the desktop keeps its
  // own default (nous), so a converted theme is never registered under `default`, and built-in
  // names (mono/slate/…) keep their hand-tuned desktop palette. Both are still apply targets.
  if (theme) {
    const current = $backendThemes.get()

    if (JSON.stringify(current[name]) !== JSON.stringify(theme)) {
      $backendThemes.set({ ...current, [name]: theme })
    }
  } else if (css) {
    // Built-in/default-named user skins never shadow the desktop palette, but their customCSS
    // still belongs to the user's skin file. Carry it separately so applyTheme can inject it on
    // top of the built-in palette; dropping the field from the YAML clears the entry.
    syncBuiltInCustomCSS(name, customCSS)
  }
}

/** Another connection's converted theme without its stylesheet, or nothing once the name is
 *  registered: the name-keyed store (and its localStorage cache) holds one palette per skin name,
 *  and only the active connection may replace it. Another gateway's same-named `neon.yaml` still
 *  makes `neon` listable while no one else holds it, but never repaints the active profile's; it
 *  takes the name when its own connection becomes the active one (`activateConnectionSkins`). */
function paletteOnly(name: string, theme: DesktopTheme | null): DesktopTheme | null {
  if (!theme || name in $backendThemes.get()) {
    return null
  }

  const { customCSS: _remote, ...palette } = theme

  return palette
}

function rememberOwnerSkin(owner: string, name: string, skin: HermesSkin): void {
  const skins = skinsByOwner.get(owner) ?? new Map<string, HermesSkin>()
  // Report order: `default` and `nous` share a stylesheet key, and the later report wins it.
  skins.delete(name)
  skins.set(name, skin)
  skinsByOwner.set(owner, skins)
  currentSkinByOwner.set(owner, name)
}

/** The owner on screen changed (profile or gateway): its own copies of every skin it reported take
 *  the shared entries, and the built-in-named CSS becomes exactly its own (a name it never reported
 *  carries none). */
function publishOwnerSkins(): void {
  const css: Record<string, string> = {}
  const profileKey = $focusedWindowProfile.get()
  const boot = bootSkinOnScreen()
  const bootSheet = boot?.profile === profileKey && !cacheable(boot.name) ? boot.skin.customCSS?.trim() : ''

  if (boot && bootSheet) {
    css[cssKeyOf(boot.name)] = bootSheet
  }

  for (const [name, skin] of skinsByOwner.get(ownerKey(activeConnectionKey, profileKey)) ?? []) {
    const sheet = skin.customCSS?.trim()

    if (cacheable(name)) {
      publishSkin(name, skinToDesktopTheme(skin), undefined, false)
    } else if (sheet) {
      css[cssKeyOf(name)] = sheet
    } else {
      delete css[cssKeyOf(name)]
    }
  }

  const current = $backendCustomCSS.get()

  if (
    Object.keys(css).length !== Object.keys(current).length ||
    Object.keys(css).some(key => css[key] !== current[key])
  ) {
    $backendCustomCSS.set(css)
  }
}

$focusedWindowProfile.listen(publishOwnerSkins)
// Follow gateway switches here so the connection store need not load chat focus or the theme registry.
$connection.listen((connection, previous) => {
  const id = connection?.connectionId ?? null

  if (id !== (previous?.connectionId ?? null)) {
    activateConnectionSkins(id)
  }
})

/** `connectionId` became the active connection: its profiles' skins take the shared entries and the
 *  per-profile fallbacks back, exactly as its own `gateway.ready` left them. */
export function activateConnectionSkins(connectionId: null | string): void {
  activeConnectionKey = ownerConnection(connectionId)

  const fallbacks: Record<string, string> = {}

  const boot = bootSkinOnScreen()

  if (boot && boot.name !== 'default' && !RETIRED_SKINS.has(boot.name)) {
    fallbacks[boot.profile] = boot.name
  }

  for (const profile of ownedProfiles(activeConnectionKey)) {
    const name = currentSkinByOwner.get(ownerKey(activeConnectionKey, profile))

    if (name && name !== 'default' && !RETIRED_SKINS.has(name)) {
      fallbacks[profile] = name
    }
  }

  $backendProfileSkins.set(fallbacks)
  publishOwnerSkins()
}

/** Keep the report for its owner, whose key it returns (`null`: another gateway that named no
 *  connection); only the connection on screen fills `$backendProfileSkins`. */
function rememberReport(
  skin: HermesSkin,
  name: string,
  profileKey: string,
  options: IngestBackendSkinOptions
): null | string {
  const reporter = options.connectionId?.trim() || ''

  if (options.activeConnection ?? true) {
    activeConnectionKey = ownerConnection(reporter)
    const owner = ownerKey(activeConnectionKey, profileKey)
    rememberOwnerSkin(owner, name, skin)
    recordBackendProfileSkin(profileKey, name)

    if (bootSkinOnScreen()?.profile === profileKey) {
      // The local gateway has spoken for the boot profile: its own skins take the CSS back.
      bootSkin = null
      publishOwnerSkins()
    }

    return owner
  }

  if (!reporter) {
    return null
  }

  const owner = ownerKey(reporter, profileKey)
  rememberOwnerSkin(owner, name, skin)

  return owner
}

/** `apply: false` records the connect-time baseline; `apply: true` requests a repaint on a change,
 *  or, for a `background` profile, reports the switch (never an edit of the skin it already has). */
function recordApplyBaseline(
  owner: string,
  name: string,
  { apply, background, profile }: { apply: boolean; background: boolean; profile: string }
): void {
  const lastSynced = lastSyncedByOwner.get(owner) ?? null

  if (!apply) {
    // Connect-time seed: record without painting. A reconnect re-seed keeps an
    // earlier real apply's flag so repeat events can't override a manual switch.
    if (lastSynced?.name !== name || !lastSynced.applied) {
      lastSyncedByOwner.set(owner, { applied: false, name })
    }

    return
  }

  if (background) {
    // The connect-time list leaves out profiles on the stock skin.
    if (name !== (lastSynced?.name ?? 'default')) {
      lastSyncedByOwner.set(owner, { applied: true, name })
      $backgroundSkinSwitch.set({ name, profile })
    }

    return
  }

  if (name !== lastSynced?.name || !lastSynced.applied) {
    lastSyncedByOwner.set(owner, { applied: true, name })
    $pendingSkinApply.set(name)
  }
}

/**
 * Fold a resolved skin into the desktop. `apply: false` (connect-time seed) only
 * records the baseline; `apply: true` (runtime change / poll) repaints on a name
 * change. Built-in names keep the desktop's own palette but can still be applied.
 */
export function ingestBackendSkin(skin: HermesSkin | undefined | null, options: IngestBackendSkinOptions): void {
  const { apply, activeConnection = true, background = false } = options
  const name = (skin && typeof skin === 'object' ? (skin.name ?? '') : '').trim()

  if (!name) {
    return
  }

  const theme = cacheable(name) ? skinToDesktopTheme(skin as HermesSkin) : null

  if (cacheable(name) && !theme) {
    return
  }

  const profileKey = normalizeProfileKey(options.profile ?? skin?.profile ?? null)
  const owner = rememberReport(skin as HermesSkin, name, profileKey, options)

  if (!background) {
    publishSkin(name, activeConnection ? theme : paletteOnly(name, theme), skin?.customCSS, activeConnection)
  }

  if (owner) {
    // Another gateway only seeds its own baseline; it never requests a repaint.
    recordApplyBaseline(owner, name, { apply: apply && activeConnection, background, profile: profileKey })
  }
}

// This is a boot fallback, not a remote activation. ThemeProvider uses the
// name only when the desktop has no saved appearance of its own, while this
// registers the custom palette early enough for that first paint to resolve.
if (localSkin && localDisplaySkinName && localDisplaySkinProfile) {
  const theme = cacheable(localDisplaySkinName) ? skinToDesktopTheme(localSkin) : null

  if (theme || !cacheable(localDisplaySkinName)) {
    const profile = normalizeProfileKey(localDisplaySkinProfile)
    bootSkin = { name: localDisplaySkinName, profile, skin: localSkin }
    publishSkin(localDisplaySkinName, theme, localSkin.customCSS, true)
    recordBackendProfileSkin(profile, localDisplaySkinName)
  }
}
