import { atom } from 'nanostores'

import type { DesktopInstructionsRoute, DesktopInstructionsRouteTarget } from '@/global'
import { translateNow } from '@/i18n'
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

// The classic sidebar need not mount the profile rail. Read just this route without replacing
// other profiles' badges or letting an older IPC answer overwrite a newer refresh.
export async function ensureInstructionsRoute(profile: string): Promise<void> {
  const generation = refreshGeneration
  const before = $profileRouteFacts.get()

  if (before.routes[profile] && !before.unknown?.[profile]) {
    return
  }

  const config = await window.hermesDesktop?.getConnectionConfig?.(profile)
  const facts = $profileRouteFacts.get()

  if (!config?.instructionsRoute || generation !== refreshGeneration || facts !== before) {
    return
  }

  const unknown = { ...facts.unknown }

  delete unknown[profile]
  $profileRouteFacts.set({ ...facts, routes: { ...facts.routes, [profile]: config.instructionsRoute }, unknown })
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

/**
 * Re-pull each named profile's connection scope from Electron and publish the
 * ones that resolve to a remote/cloud override. Best-effort per profile: a
 * single failed read keeps that profile unbadged rather than failing the lot.
 */
export async function refreshProfileRemoteOverrides(names: string[]): Promise<void> {
  const getConnectionConfig = window.hermesDesktop?.getConnectionConfig

  if (!getConnectionConfig) {
    return
  }

  const generation = ++refreshGeneration
  const next: Record<string, ProfileRemoteOverride> = {}
  const routes: Record<string, DesktopInstructionsRoute> = {}
  const unread: Record<string, true> = {}
  let unprofiledLocal: DesktopInstructionsRouteTarget | undefined

  await Promise.all(
    names.map(async name => {
      const key = String(name || '').trim()

      if (!key) {
        return
      }

      try {
        const config = await getConnectionConfig(key)

        if (config.instructionsRoute) {
          routes[key] = config.instructionsRoute
          unprofiledLocal ??= config.instructionsRoute.unprofiledLocal
        } else {
          unread[key] = true
        }

        if ((config.mode === 'remote' || config.mode === 'cloud') && config.remoteUrl) {
          next[key] = {
            host: remoteHostLabel(config.remoteUrl) || config.remoteUrl,
            ...(config.launcher ? { launcher: config.launcher } : {}),
            url: config.remoteUrl
          }
        }
      } catch {
        // Backend bridge hiccup: leave this profile unbadged until the next refresh, and its route
        // unknown rather than local (an override saved meanwhile would be missed).
        unread[key] = true
      }
    })
  )

  if (generation !== refreshGeneration) {
    return
  }

  $profileRemoteOverrides.set(next)
  $profileRouteFacts.set({
    routes,
    ...(unprofiledLocal ? { unprofiledLocal } : {}),
    ...(Object.keys(unread).length ? { unknown: unread } : {})
  })
}

/** Keeps this window's copy current: every push that can move a profile's route re-reads it. A
 *  per-profile Settings apply reaches other windows only as route-changed (sent after the write);
 *  a plugin's switch sends route-changed before its write and applied after, and the newest
 *  refresh wins. Returns the unsubscribe. */
export function watchProfileRouteMoves(names: string[]): () => void {
  const refresh = () => void refreshProfileRemoteOverrides(names)
  const desktop = window.hermesDesktop
  const offs = [desktop?.onConnectionApplied?.(refresh), desktop?.onConnectionRouteChanged?.(refresh)]

  return () => offs.forEach(off => off?.())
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
