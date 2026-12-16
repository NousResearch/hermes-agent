import { atom } from 'nanostores'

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

// profile key → where its door resolved on its latest successful read: the override URL, or ''
// (this device). Only a successful read writes a key. A failed read, or a profile missing from a
// refresh's list (the rail's list is briefly empty while it reloads), is UNKNOWN: it neither
// removes nor re-points anything, so consumers can tell it apart from an authoritative change.
const readDestinations = new Map<string, string>()
// profile key → read ticket last applied, so a slow older read never lands over a newer one.
const appliedReads = new Map<string, number>()
let readTicket = 0

/** Each profile's door destination as last read ('' = this device); unread profiles are absent. */
export function readProfileDoorDestinations(): ReadonlyMap<string, string> {
  return readDestinations
}

/**
 * Re-pull each named profile's connection scope from Electron and publish the
 * ones that resolve to a remote/cloud override. Best-effort per profile: a
 * failed read keeps that profile's last known entry rather than failing the lot.
 */
export async function refreshProfileRemoteOverrides(names: string[]): Promise<void> {
  const getConnectionConfig = window.hermesDesktop?.getConnectionConfig

  if (!getConnectionConfig) {
    return
  }

  const keys = [...new Set(names.map(name => String(name || '').trim()).filter(Boolean))]

  const reads = await Promise.all(
    keys.map(async key => {
      const ticket = ++readTicket

      try {
        return { config: await getConnectionConfig(key), key, ticket }
      } catch {
        // Backend bridge hiccup: unknown, not a removal. The next refresh reads it again.
        return null
      }
    })
  )

  // Merge into the CURRENT cache: profiles this refresh did not read keep their entries.
  const next = { ...$profileRemoteOverrides.get() }

  for (const read of reads) {
    if (!read || (appliedReads.get(read.key) ?? 0) > read.ticket) {
      continue
    }

    const { config, key, ticket } = read
    appliedReads.set(key, ticket)

    if ((config.mode === 'remote' || config.mode === 'cloud') && config.remoteUrl) {
      next[key] = {
        host: remoteHostLabel(config.remoteUrl) || config.remoteUrl,
        ...(config.launcher ? { launcher: config.launcher } : {}),
        url: config.remoteUrl
      }
      readDestinations.set(key, config.remoteUrl)
    } else {
      delete next[key]
      readDestinations.set(key, '')
    }
  }

  $profileRemoteOverrides.set(next)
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
