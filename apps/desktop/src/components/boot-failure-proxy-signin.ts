import { isGatewayReauthRequired } from '@hermes/shared'

import type { DesktopConnectionConfig, DesktopOauthLoginResult } from '@/global'
import { translateNow } from '@/i18n'
import { type NotificationAction, notify, notifyError } from '@/store/notifications'
import { clearAllSidebarSnapshots } from '@/store/sidebar-snapshot'

import { isRemoteReauthFailure } from './boot-failure-reauth'

/** Connection identity for one-click Auth proxy reauth (mirrors the registry row). */
export interface ProxyReauthIdentity {
  connectionId: null | string
  kind: 'remote'
  label?: string
}

function activeDesktop(desktop: null | undefined | Window['hermesDesktop']): undefined | Window['hermesDesktop'] {
  if (desktop !== undefined) {
    return desktop ?? undefined
  }

  return typeof window === 'undefined' ? undefined : window.hermesDesktop
}

/**
 * The active window's connection config: main answers with the window's
 * registry-scoped row when there is one, else the legacy v1 config. Missing or
 * failed IPC reads resolve to null so callers keep their non-remote fallback.
 */
export async function readWindowConnectionConfig(
  desktop: null | undefined | Window['hermesDesktop'] = typeof window === 'undefined' ? undefined : window.hermesDesktop
): Promise<DesktopConnectionConfig | null> {
  if (!desktop) {
    return null
  }

  try {
    if (typeof desktop.getWindowConnectionConfig === 'function') {
      return (await desktop.getWindowConnectionConfig()) ?? null
    }

    if (typeof desktop.getConnectionConfig === 'function') {
      return (await desktop.getConnectionConfig()) ?? null
    }

    return null
  } catch {
    return null
  }
}

export function proxyReauthIdentity(config: DesktopConnectionConfig): ProxyReauthIdentity {
  return {
    connectionId: config.connectionId ?? null,
    ...(config.connectionLabel === undefined ? {} : { label: config.connectionLabel }),
    kind: 'remote'
  }
}

/**
 * A boot failure that the Auth proxy fast sign-in can fix: the window is on a
 * remote/cloud proxy row and the failure is reauth-shaped. The boot error may
 * be main's generic expired-session latch (`Your remote gateway session has
 * expired…`), not the proxy's own phrase, so this shares the overlay's
 * classification (`isRemoteReauthFailure`) plus structured reauth flags.
 */
export function isProxyReauthFailure(config: DesktopConnectionConfig | null | undefined, error: unknown): boolean {
  if (!config || (config.mode !== 'remote' && config.mode !== 'cloud') || config.remoteAuthMode !== 'proxy') {
    return false
  }

  const message = error instanceof Error ? error.message : error == null ? '' : String(error)

  return isRemoteReauthFailure(config, message) || isGatewayReauthRequired(error)
}

/** Clear the proxy session, then re-run the connection's proxy login window. */
export async function signInProxyConnection(
  config: DesktopConnectionConfig,
  desktop: null | undefined | Window['hermesDesktop'] = typeof window === 'undefined' ? undefined : window.hermesDesktop
): Promise<DesktopOauthLoginResult | undefined> {
  const bridge = activeDesktop(desktop)
  const identity = proxyReauthIdentity(config)

  await bridge?.oauthLogoutConnectionConfig?.(config.remoteUrl, { ...identity, authMode: 'proxy' })
  // Re-authenticating may land a different account on this gateway.
  clearAllSidebarSnapshots()

  return bridge?.oauthLoginConnectionConfig?.(config.remoteUrl, { ...identity, authMode: 'proxy' })
}

export type ProxySignInOutcome = { kind: 'cancelled' } | { kind: 'connected' } | { error?: string; kind: 'incomplete' }

/** Run the fast proxy sign-in and classify its outcome; throws on an IPC failure. */
export async function runProxySignIn(
  config: DesktopConnectionConfig,
  desktop: null | undefined | Window['hermesDesktop'] = typeof window === 'undefined' ? undefined : window.hermesDesktop
): Promise<ProxySignInOutcome> {
  const result = await signInProxyConnection(config, desktop)

  if (result?.cancelled) {
    return { kind: 'cancelled' }
  }

  if (result?.connected) {
    return { kind: 'connected' }
  }

  return { ...(result?.error ? { error: result.error } : {}), kind: 'incomplete' }
}

/** Toast button action: the boot failure toast's one-click fast proxy sign-in. */
export async function fastProxySignInFromNotification(
  config: DesktopConnectionConfig,
  desktop: null | undefined | Window['hermesDesktop'] = typeof window === 'undefined' ? undefined : window.hermesDesktop
): Promise<void> {
  try {
    const outcome = await runProxySignIn(config, desktop)

    // A Deny/cancel in the proxy window is the user's choice: quiet.
    if (outcome.kind === 'cancelled') {
      return
    }

    if (outcome.kind === 'connected') {
      notify({
        kind: 'success',
        title: translateNow('boot.failure.signedInTitle'),
        message: translateNow('boot.failure.signedInMessage')
      })
      window.location.reload()

      return
    }

    notify({
      kind: 'warning',
      title: translateNow('boot.failure.signInIncompleteTitle'),
      message: outcome.error
        ? `${translateNow('boot.failure.signInIncompleteMessage')}: ${outcome.error}`
        : translateNow('boot.failure.signInIncompleteMessage')
    })
  } catch (err) {
    notifyError(err, translateNow('boot.failure.signInFailed'))
  }
}

/**
 * Notification action for a boot failure when this window's active connection
 * is an Auth proxy needing reauth; undefined for every other failure/connection.
 */
export async function proxyReauthNotificationAction(
  error: unknown,
  desktop: null | undefined | Window['hermesDesktop'] = typeof window === 'undefined' ? undefined : window.hermesDesktop
): Promise<NotificationAction | undefined> {
  const config = await readWindowConnectionConfig(desktop)

  if (!config || !isProxyReauthFailure(config, error)) {
    return undefined
  }

  return {
    label: translateNow('boot.errors.signInAgain'),
    onClick: () => {
      void fastProxySignInFromNotification(config, activeDesktop(desktop))
    }
  }
}

/** Boot/soft-switch failure toast, with a fast proxy sign-in action when applicable. */
export async function notifyDesktopBootFailure(
  error: unknown,
  desktop: null | undefined | Window['hermesDesktop'] = typeof window === 'undefined' ? undefined : window.hermesDesktop
): Promise<void> {
  const action = await proxyReauthNotificationAction(error, desktop)
  const title = translateNow('boot.errors.desktopBootFailed')

  if (action) {
    notifyError(error, title, { action })
  } else {
    notifyError(error, title)
  }
}
