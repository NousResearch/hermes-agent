import { atom } from 'nanostores'

import type { DesktopInstructionsRoute, DesktopInstructionsRouteTarget } from '@/global'
import { translateNow } from '@/i18n'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { notify } from '@/store/notifications'

// ── Per-profile remote overrides (connection.json `profiles.<name>`) ────────
// The Electron main already routes a profile with a remote entry to its own
// pooled backend (profileRemoteOverride → resolveProfileBackendRoute case 2);
// until now the only way to WRITE that entry was hand-editing connection.json
// (#91349). This store is the renderer-side cache of which profiles carry an
// override, so the rail can badge them and the dialog can be opened from
// anywhere (context menu, auth-failure toast) without threading callbacks.
//
// Deliberately no import from store/profile: profile.ts imports THIS module
// for the auth-failure toast, so the dependency must stay one-way.

export interface ProfileRemoteOverride {
  /** hostname[:port] parsed from the override URL — the display label. */
  host: string
  /** Set when a desktop plugin's launcher runs this profile (a sandbox on this
   *  computer) rather than a remote host the user connected. */
  launcher?: { plugin: string }
  url: string
}

/** profile key → its remote override, refreshed from Electron on demand. */
export const $profileRemoteOverrides = atom<Record<string, ProfileRemoteOverride>>({})

/** Where Electron routes each profile's project instructions requests, read on the same refresh
 *  from its own route decisions (electron/project-instructions-route.ts): the renderer keeps no
 *  copy of that ladder. `unprofiledLocal` is profile-independent; the newest successful read wins. */
export interface ProfileRouteFacts {
  routes: Record<string, DesktopInstructionsRoute>
  unprofiledLocal?: DesktopInstructionsRouteTarget
  /** Profiles whose last read failed: Electron may route them anywhere, so nothing above holds. */
  unknown?: Record<string, true>
}

export const $profileRouteFacts = atom<ProfileRouteFacts>({ routes: {} })

// Refreshes overlap (a route-change push, then the apply's own): only the newest one publishes.
let refreshGeneration = 0
let requestedProfiles: string[] = []
// The newest refresh still reading, so a single-profile read can wait for its answer.
let pendingRefresh: null | { done: Promise<void>; names: Set<string> } = null
// Bumped when a route moves: any answer read before it may name the previous machine.
let routeMoveEpoch = 0
// Profiles whose route only a single-profile read supplied since the last move.
const singleReads = new Set<string>()

function knownRoute(profile: string): boolean {
  const facts = $profileRouteFacts.get()

  return Boolean(facts.routes[profile]) && !facts.unknown?.[profile]
}

/** Waits out every refresh that reads *profile*, following newer ones that supersede it. */
async function settleRefreshFor(profile: string): Promise<void> {
  for (let refresh = pendingRefresh; refresh?.names.has(profile); refresh = pendingRefresh) {
    await refresh.done

    if (pendingRefresh === refresh) {
      return
    }
  }
}

// The classic sidebar need not mount the profile rail. Read just this route without replacing
// other profiles' facts. Only this profile's own state invalidates the answer: another profile's
// read landing first keeps it, and a route move re-reads it rather than publish the old machine.
export async function ensureInstructionsRoute(profile: string): Promise<void> {
  // Each retry follows one route move; past a few, the next open reads again.
  for (let attempt = 0; attempt < 4; attempt++) {
    // Read at once unless a refresh already reads it: the dialog asks Electron synchronously.
    if (pendingRefresh?.names.has(profile)) {
      await settleRefreshFor(profile)
    }

    if (knownRoute(profile)) {
      return
    }

    const epoch = routeMoveEpoch
    const config = await window.hermesDesktop?.getConnectionConfig?.(profile)

    if (!config?.instructionsRoute) {
      return
    }

    if (epoch !== routeMoveEpoch) {
      continue
    }

    // A newer answer for this profile (a refresh that read it) already landed: keep that one.
    if (knownRoute(profile)) {
      return
    }

    const { unknown: was, ...facts } = $profileRouteFacts.get()
    const unknown = { ...was }

    delete unknown[profile]
    singleReads.add(profile)
    $profileRouteFacts.set({
      ...facts,
      routes: { ...facts.routes, [profile]: config.instructionsRoute },
      ...(Object.keys(unknown).length ? { unknown } : {})
    })

    return
  }
}

// The profile whose "Connect to a remote host" dialog is open, or null. An
// atom (not component state) so the rail's context menu AND the re-enter-token
// toast action can both open the same dialog.
export const $remoteOverrideDialogProfile = atom<null | string>(null)

export function openRemoteOverrideDialog(profile: string): void {
  $remoteOverrideDialogProfile.set(profile)
}

export function closeRemoteOverrideDialog(): void {
  $remoteOverrideDialogProfile.set(null)
}

/** hostname[:port] for a gateway URL, or '' when it does not parse. */
export function remoteHostLabel(url: string): string {
  try {
    const parsed = new URL(String(url || ''))

    if (!parsed.hostname) {
      return ''
    }

    return parsed.port && parsed.port !== '80' && parsed.port !== '443'
      ? `${parsed.hostname}:${parsed.port}`
      : parsed.hostname
  } catch {
    return ''
  }
}

interface ProfileReads {
  overrides: Record<string, ProfileRemoteOverride>
  routes: Record<string, DesktopInstructionsRoute>
  unprofiledLocal?: DesktopInstructionsRouteTarget
  unread: Record<string, true>
}

async function readProfiles(
  keys: Set<string>,
  getConnectionConfig: NonNullable<NonNullable<typeof window.hermesDesktop>['getConnectionConfig']>
): Promise<ProfileReads> {
  const reads: ProfileReads = { overrides: {}, routes: {}, unread: {} }

  await Promise.all(
    [...keys].map(async key => {
      try {
        const config = await getConnectionConfig(key)

        if (config.instructionsRoute) {
          reads.routes[key] = config.instructionsRoute
          reads.unprofiledLocal ??= config.instructionsRoute.unprofiledLocal
        } else {
          reads.unread[key] = true
        }

        // The browser bridge reports its serving origin as remote for every profile.
        // That describes the tab's transport, not a per-profile connection override.
        if (!isBrowserHostedDesktop() && (config.mode === 'remote' || config.mode === 'cloud') && config.remoteUrl) {
          reads.overrides[key] = {
            host: remoteHostLabel(config.remoteUrl) || config.remoteUrl,
            ...(config.launcher ? { launcher: config.launcher } : {}),
            url: config.remoteUrl
          }
        }
      } catch {
        // Backend bridge hiccup: leave this profile unbadged until the next refresh, and its route
        // unknown rather than local (an override saved meanwhile would be missed).
        reads.unread[key] = true
      }
    })
  )

  return reads
}

/**
 * Re-pull each named profile's connection scope from Electron and publish the
 * ones that resolve to a remote/cloud override. Best-effort per profile: a
 * single failed read keeps that profile unbadged rather than failing the lot.
 * Profiles this refresh did not read keep the route a single-profile read gave
 * them since the last route move.
 */
export async function refreshProfileRemoteOverrides(names: string[]): Promise<void> {
  const getConnectionConfig = window.hermesDesktop?.getConnectionConfig

  if (!getConnectionConfig) {
    return
  }

  requestedProfiles = names
  const generation = ++refreshGeneration
  const keys = new Set(names.map(name => String(name || '').trim()).filter(Boolean))
  const done = Promise.withResolvers<void>()
  const refresh = { done: done.promise, names: keys }

  pendingRefresh = refresh

  try {
    const reads = await readProfiles(keys, getConnectionConfig)

    if (generation !== refreshGeneration) {
      return
    }

    // A route a single-profile read added (never cleared by a move since) outlives a refresh
    // that did not read it: a hidden or partial rail must not take an open dialog's machine away.
    const kept = $profileRouteFacts.get().routes
    const routes: Record<string, DesktopInstructionsRoute> = {}

    for (const key of singleReads) {
      if (keys.has(key)) {
        singleReads.delete(key)
      } else if (kept[key]) {
        routes[key] = kept[key]
      }
    }

    Object.assign(routes, reads.routes)
    $profileRemoteOverrides.set(reads.overrides)
    $profileRouteFacts.set({
      routes,
      ...(reads.unprofiledLocal ? { unprofiledLocal: reads.unprofiledLocal } : {}),
      ...(Object.keys(reads.unread).length ? { unknown: reads.unread } : {})
    })
  } finally {
    // Settle waiters only after publishing, so they read this refresh's answer.
    if (pendingRefresh === refresh) {
      pendingRefresh = null
    }

    done.resolve()
  }
}

/** Called by the window's gateway listeners, even without a profile rail. Invalidate synchronously:
 *  a menu opened before the IPC reply must wait, not restore a draft for the previous machine. */
export function refreshMovedProfileRoutes(): void {
  const facts = $profileRouteFacts.get()
  const names = new Set([...requestedProfiles, ...Object.keys(facts.routes), ...Object.keys(facts.unknown ?? {})])

  routeMoveEpoch++
  singleReads.clear()
  $profileRouteFacts.set({ routes: {} })
  void refreshProfileRemoteOverrides([...names])
}

// The token-rotation failure shape: the remote host answered but refused the
// credentials. Connectivity failures (timeout, refused, DNS) stay generic so a
// down host doesn't misread as a revoked token.
const AUTH_FAILURE_RE =
  /\b(401|403|unauthorized|forbidden)\b|invalid[_ ]?token|token .*(expired|invalid|rejected)|authenticat\w+ (failed|required|expired)/i

/**
 * When switching to a profile with a remote override fails because the host
 * rejected the saved token (rotated/revoked), surface a re-enter-token toast
 * whose action reopens the override dialog — never a silently dead profile.
 * Returns true when the toast was shown (callers keep their generic handling
 * for everything else).
 */
export function notifyRemoteOverrideAuthFailure(profile: string, error: unknown): boolean {
  const key = String(profile || '').trim()
  const override = key ? $profileRemoteOverrides.get()[key] : undefined

  // A launcher's token belongs to its plugin, not to a field the user fills.
  if (!override || override.launcher) {
    return false
  }

  const message = error instanceof Error ? error.message : String(error ?? '')

  if (!AUTH_FAILURE_RE.test(message)) {
    return false
  }

  notify({
    kind: 'error',
    title: translateNow('profiles.remoteOverride.authFailedTitle'),
    message: translateNow('profiles.remoteOverride.authFailedMessage', key, override.host),
    action: {
      label: translateNow('profiles.remoteOverride.updateToken'),
      onClick: () => openRemoteOverrideDialog(key)
    }
  })

  return true
}
