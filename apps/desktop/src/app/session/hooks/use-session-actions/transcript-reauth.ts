import { isGatewayReauthRequired } from '@hermes/shared'
import { atom } from 'nanostores'

import { sessionReadOwnerPin } from '@/api/client'
import type { ProfileScope, SessionInfo } from '@/hermes'
import { translateNow } from '@/i18n'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { reconnectGateway } from '@/store/gateway-reconnect'
import { onMachineSignedIn, signInToGateway } from '@/store/machine-sign-in'
import { notifyError } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $gatewayState, requestSessionResume } from '@/store/session'
import {
  type SessionOwnerRoute,
  sessionOwnerRouteFromScope,
  type SessionOwnerScope,
  type SessionProfileRoute
} from '@/store/session-request-router'

import { transcriptRestScope } from './provisional-transcript'
import { openResumeGateway, rememberResolvedResumeOwner, resolveResumeOwner } from './resume-owner'
import { resolveStoredSession } from './utils'

/** The gateway refused this chat's sign-in: the dial's own verdict, or a history read's 401, whose HTTP
 *  status and JSON Electron's IPC transport keeps in the error message. */
function isHistorySessionRejection(error: unknown): boolean {
  if (isGatewayReauthRequired(error)) {
    return true
  }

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
  owner?: SessionOwnerRoute
  pending: boolean
  signIn: () => void
  storedSessionId: string
}

/** Only the currently selected chat owns this presentation state. */
export const $historySignIn = atom<HistorySignIn | null>(null)

/** Take the prompt down and load its chat. Whoever gets here first does it, so a sign-in resumes once. */
function resumeSignedInChat(prompt: HistorySignIn): void {
  $historySignIn.set(null)
  requestSessionResume(prompt.storedSessionId, prompt.owner)
}

// However the machine was signed in to (this prompt, its notice, Settings → Machines, another
// window) or came back, the prompt does not outlive it.
onMachineSignedIn(connectionId => {
  const prompt = $historySignIn.get()

  if (prompt?.connectionId === connectionId) {
    resumeSignedInChat(prompt)
  }
})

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
      if (!(await signInToGateway(target, stillCurrent))) {
        return
      }

      const prompt = $historySignIn.get()

      if (prompt) {
        resumeSignedInChat(prompt)
      }

      if ($gatewayState.get() !== 'open' && $connection.get()?.baseUrl === target.url) {
        await reconnectGateway({ forceRevalidate: true })
      }
    } catch (reconnectError) {
      if (stillCurrent()) {
        notifyError(reconnectError, translateNow('boot.failure.signInFailed'))
      }
    } finally {
      setPending(false)
    }
  }

  $historySignIn.set({ connectionId: target.connectionId, owner, pending: false, signIn, storedSessionId })

  return true
}

export interface PreparedResumeGateway {
  offerFallbackSignIn: (fallbackError: unknown, err: unknown) => boolean
  offerSignIn: (error: unknown) => boolean
  offerSignInIfEmpty: (error: unknown, historyReadError: unknown, messageCount: number) => boolean
  resolvedConnectionId: string
  sessionOwner: SessionOwnerScope
  sessionProfile: string | undefined
  sessionRestScope: ProfileScope
  storedForProfile: SessionInfo | undefined
}

/**
 * Probe stored session ownership, resolve its target gateway, and dial it —
 * latching `$historySignIn` when the dial is refused (#178429). A refused
 * metadata read decides nothing: the dial may renew the sign-in silently.
 */
export async function prepareResumeGateway(params: {
  ambientConnectionId: string
  closeEarlyReadPaint: () => void
  isCurrent: () => boolean
  ownerRoute: SessionProfileRoute | undefined
  paintProvisional: (scope: ProfileScope) => void
  storedSessionId: string
}): Promise<PreparedResumeGateway | null> {
  const storedForProfile = await resolveStoredSession(params.storedSessionId, params.ownerRoute)
  const sessionProfile = storedForProfile?.profile

  if (!params.isCurrent()) {
    params.closeEarlyReadPaint()

    return null
  }

  const { resolvedConnectionId, sessionOwner } = resolveResumeOwner(
    params.ownerRoute,
    storedForProfile,
    params.ambientConnectionId
  )

  rememberResolvedResumeOwner(params.storedSessionId, params.ownerRoute, storedForProfile, sessionOwner)

  const sessionRestScope = transcriptRestScope(params.ownerRoute, storedForProfile, params.ambientConnectionId)
  params.paintProvisional(sessionRestScope)

  const offerSignIn = (error: unknown) =>
    offerHistorySignIn({
      error,
      isCurrent: params.isCurrent,
      owner: sessionOwnerRouteFromScope(sessionOwner),
      scope: sessionRestScope,
      storedSessionId: params.storedSessionId
    })

  try {
    await openResumeGateway(resolvedConnectionId, params.ownerRoute, sessionProfile).finally(
      params.closeEarlyReadPaint
    )
  } catch (dialError) {
    if (offerSignIn(dialError)) {
      return null
    }

    throw dialError
  }

  return {
    offerFallbackSignIn: (fallbackError, err) => Boolean(fallbackError && (offerSignIn(fallbackError) || offerSignIn(err))),
    offerSignIn,
    offerSignInIfEmpty: (error, historyReadError, messageCount) =>
      messageCount === 0 && isHistorySessionRejection(historyReadError) && offerSignIn(error),
    resolvedConnectionId,
    sessionOwner,
    sessionProfile,
    sessionRestScope,
    storedForProfile
  }
}
