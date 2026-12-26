import { atom } from 'nanostores'

import { sessionReadOwnerPin } from '@/api/client'
import type { ProfileScope } from '@/hermes'
import { translateNow } from '@/i18n'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { reconnectGateway } from '@/store/gateway-reconnect'
import { notifyError } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $gatewayState, requestSessionResume } from '@/store/session'
import type { SessionOwnerRoute } from '@/store/session-request-router'
import { clearAllSidebarSnapshots } from '@/store/sidebar-snapshot'

/** Electron's IPC transport retains the HTTP status and JSON in the error message. */
function isHistorySessionRejection(error: unknown): boolean {
  if (!(error instanceof Error)) {
    return false
  }

  const body = /^(?:Error invoking remote method 'hermes:api': Error: )?401:\s*(\{[\s\S]*\})$/.exec(error.message)?.[1]

  if (!body) {
    return false
  }

  try {
    const refusal = JSON.parse(body)

    return (
      (refusal.error === 'unauthenticated' || refusal.error === 'session_expired') &&
      typeof refusal.reason === 'string' &&
      refusal.reason.length > 0
    )
  } catch {
    return false
  }
}

interface SignInTarget {
  connectionId?: string
  url: string
}

function signInTarget(scope: ProfileScope, storedSessionId: string): SignInTarget | null {
  const connectionId = typeof scope === 'object' ? scope?.connectionId : null
  const row = $connectionsRegistry.get()?.connections.find(candidate => candidate.id === connectionId)

  if (row) {
    return row.kind === 'remote' && row.authMode === 'oauth' && row.url ? { connectionId: row.id, url: row.url } : null
  }

  // A legacy profile-only remote has no registry pin. Its descriptor must
  // still own this request; never sign in to whichever other gateway is active.
  const connection = $connection.get()
  const profile = typeof scope === 'string' ? scope : scope?.profile

  if (
    connectionId ||
    sessionReadOwnerPin(storedSessionId, scope).connectionId ||
    connection?.mode !== 'remote' ||
    connection.authMode !== 'oauth' ||
    connection.remoteKind === 'cloud' ||
    (profile && profile !== $activeGatewayProfile.get())
  ) {
    return null
  }

  return connection.baseUrl ? { url: connection.baseUrl } : null
}

interface HistorySignInRequest {
  error: unknown
  isCurrent: () => boolean
  owner?: SessionOwnerRoute
  scope: ProfileScope
  storedSessionId: string
}

export interface HistorySignIn {
  connectionId?: string
  pending: boolean
  signIn: () => void
  storedSessionId: string
}

/** Only the currently selected chat owns this presentation state. */
export const $historySignIn = atom<HistorySignIn | null>(null)

/** A selected chat whose history still needs authentication gets one manual recovery action. */
export function offerHistorySignIn({ error, isCurrent, owner, scope, storedSessionId }: HistorySignInRequest): boolean {
  if (isBrowserHostedDesktop() || !isHistorySessionRejection(error) || !isCurrent()) {
    return false
  }

  const desktop = window.hermesDesktop
  const target = signInTarget(scope, storedSessionId)

  if (!target || !desktop?.oauthLoginConnectionConfig) {
    return false
  }

  const stillCurrent = () => {
    const current = signInTarget(scope, storedSessionId)

    return (
      $historySignIn.get()?.signIn === signIn &&
      isCurrent() &&
      current?.url === target.url &&
      current.connectionId === target.connectionId
    )
  }

  const setPending = (pending: boolean) => {
    const current = $historySignIn.get()

    if (current?.signIn === signIn) {
      $historySignIn.set({ ...current, pending })
    }
  }

  const signIn = async () => {
    const current = $historySignIn.get()

    if (current?.signIn !== signIn || current.pending || !stillCurrent()) {
      return
    }

    setPending(true)

    try {
      // The visible login must not settle immediately on the refused cookie.
      await desktop.oauthLogoutConnectionConfig(target.url)

      if (!stillCurrent()) {
        return
      }

      const result = await desktop.oauthLoginConnectionConfig(
        target.url,
        target.connectionId ? { connectionId: target.connectionId, kind: 'remote', authMode: 'oauth' } : undefined
      )

      if (!stillCurrent() || result.cancelled) {
        return
      }

      if (!result.connected) {
        notifyError(result.error, translateNow('boot.failure.signInFailed'))

        return
      }

      // Signing in may change the account. Invalidate the saved sidebar
      // snapshot as the existing boot reauthentication flow does.
      clearAllSidebarSnapshots()
      requestSessionResume(storedSessionId, owner)

      if ($gatewayState.get() !== 'open' && $connection.get()?.baseUrl === target.url) {
        await reconnectGateway({ forceRevalidate: true })
      }
    } catch (loginError) {
      if (stillCurrent()) {
        notifyError(loginError, translateNow('boot.failure.signInFailed'))
      }
    } finally {
      setPending(false)
    }
  }

  $historySignIn.set({ connectionId: target.connectionId, pending: false, signIn, storedSessionId })

  return true
}
