import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import { NEW_CHAT_ROUTE, sessionRoute } from '@/app/routes'
import type { SessionInfo } from '@/hermes'
import { sessionRouteOwnerForWindow } from '@/lib/browser-session-url'
import { activeGatewayConnectionId, isActivePrimary, openGatewayForAgent, openGatewayForProfile } from '@/store/gateway'
import { $showAllProfiles, ensureGatewayAgent, ensureGatewayProfile, normalizeProfileKey } from '@/store/profile'
import { $connection, setSessionOwnerHint } from '@/store/session'
import {
  sessionOwnerMatchesRoute,
  sessionOwnerRouteFromScope,
  type SessionOwnerScope,
  type SessionProfileRoute
} from '@/store/session-request-router'
import { dropSessionState, runtimeSessionOwner } from '@/store/session-states'

import type { ClientSessionState } from '../../../types'

import {
  createPersistedDisplayTranscriptProvenance,
  hasPersistedDisplayTranscriptProvenance,
  type TranscriptProvenanceScope
} from './transcript-provenance'

/**
 * Connection that supplied the current session list, captured before resume's
 * async metadata lookup.
 *
 * A connection switch clears/reloads the session rows before this path runs,
 * so an untagged row belongs to the connection that supplied the current list.
 * If we reduce it to the profile string `default`, requestForSessionProfile
 * resolves the local default socket and sends an SSH session id to the wrong
 * machine ("resume failed: session not found").
 */
export function ambientResumeConnectionId(): string {
  const ambientConnection = $connection.get()

  // Keep the legacy primary-local profile door: main may resolve a named
  // profile to its own remote override (#94166). A registry secondary is
  // already an explicit source, even when it is This device under Home.
  const described =
    ambientConnection?.mode === 'remote' || (ambientConnection?.registryScoped && !isActivePrimary())
      ? ambientConnection.connectionId?.trim() || ''
      : ''

  if (described || isActivePrimary()) {
    return described
  }

  // The descriptor is published after the socket in front, and a failed lookup
  // keeps the previous one, so it can still name this device while a saved
  // machine's socket is in front. That socket's own connection is then the
  // source of the list: the dial, the session owner, the transcript scope and
  // every later request must name it, or the chat is dialed there and asked
  // for here.
  const front = activeGatewayConnectionId()

  return front && front !== LOCAL_CONNECTION_ID ? front : ''
}

/**
 * Route a resumed session by the composite (connection, profile).
 *
 * A row spliced from a CONNECTED registry gateway (#88880) carries its owning
 * connection. A row fetched directly after activating a registry gateway can
 * be untagged, so retain the captured ambient connection too. Either way,
 * route by the composite (connection, profile), never by a same-named profile
 * alone.
 */
export function resolveResumeOwner(
  ownerRoute: SessionProfileRoute | undefined,
  storedForProfile: SessionInfo | undefined,
  ambientConnectionId: string
): { resolvedConnectionId: string; sessionOwner: SessionOwnerScope } {
  const sessionProfile = storedForProfile?.profile
  const resolvedConnectionId = ownerRoute?.connectionId || storedForProfile?.connection_id || ambientConnectionId

  const sessionOwner: SessionOwnerScope =
    ownerRoute ||
    (resolvedConnectionId
      ? {
          connectionId: resolvedConnectionId,
          profile: sessionProfile || 'default'
        }
      : sessionProfile)

  return { resolvedConnectionId, sessionOwner }
}

/**
 * Preserve this resolved source for later prompt/approval RPCs too; otherwise
 * an untagged row falls back to its bare profile after resume. Only for a row
 * the ambient source actually returned: an id that did not resolve (deep link,
 * routed restore) proves nothing about its owner, and a persisted hint would
 * pin it to whichever source was in front.
 */
export function rememberResolvedResumeOwner(
  storedSessionId: string,
  ownerRoute: SessionProfileRoute | undefined,
  storedForProfile: SessionInfo | undefined,
  sessionOwner: SessionOwnerScope
): void {
  if (
    !ownerRoute &&
    storedForProfile &&
    !storedForProfile.connection_id &&
    sessionOwner &&
    typeof sessionOwner === 'object'
  ) {
    setSessionOwnerHint(storedSessionId, sessionOwner)
  }
}

/**
 * Dial the backend that owns a resumed session.
 *
 * All-profiles / plugin navigation must not steal chrome API-home: dial the
 * owning backend without moving $activeGatewayProfile.
 */
export async function openResumeGateway(
  resolvedConnectionId: string,
  ownerRoute: SessionProfileRoute | undefined,
  sessionProfile: string | undefined
): Promise<void> {
  if ($showAllProfiles.get()) {
    if (resolvedConnectionId) {
      await openGatewayForAgent(resolvedConnectionId, ownerRoute?.profile || sessionProfile || 'default', {
        spawnPriority: 'foreground'
      })
    } else if (sessionProfile) {
      await openGatewayForProfile(normalizeProfileKey(sessionProfile), { spawnPriority: 'foreground' })
    }
  } else if (resolvedConnectionId) {
    await ensureGatewayAgent(resolvedConnectionId, ownerRoute?.profile || sessionProfile || 'default')
  } else {
    // An ownerless row — no captured route, no `connection_id`, nothing
    // remembered — cannot prove it belongs to this machine. The bare profile
    // door resolves the name against the PRIMARY route, and every source
    // exposes `default`, so reaching it while a registry connection is in front
    // re-homes the window onto the local gateway: the pick that put it there is
    // undone and the sidebar follows it back to this machine's sessions. An
    // ownerless row resumed on the source the window is already looking at
    // keeps that source; the local pool (and an unpublished source) keeps the
    // profile door unchanged.
    const profile = ownerRoute?.profile || sessionProfile || 'default'
    const activeConnection = activeGatewayConnectionId()

    if (activeConnection && activeConnection !== LOCAL_CONNECTION_ID) {
      await ensureGatewayAgent(activeConnection, profile)
    } else {
      await ensureGatewayProfile(sessionProfile)
    }
  }
}

/**
 * `session.resume` params for a primary-view resume.
 *
 * REST is the transcript authority for Desktop. Avoid duplicating a
 * potentially huge compression lineage in the WebSocket response. Watch
 * windows attach lazily (live mirror). Every other cold resume gets the
 * gateway's default deferred build: the RPC returns the transcript immediately
 * instead of blocking the switch on _make_agent (MCP discovery / prompt
 * build), and the agent pre-warms in the background while the prefetch paints
 * the transcript.
 */
export function primaryResumeParams(
  storedSessionId: string,
  watchWindow: boolean,
  sessionProfile: string | undefined
): Record<string, unknown> {
  return {
    session_id: storedSessionId,
    cols: 96,
    source: 'desktop',
    defer_history: !watchWindow,
    ...(watchWindow ? { lazy: true } : { omit_messages: true }),
    ...(sessionProfile ? { profile: sessionProfile } : {})
  }
}

export function boundSessionOwnerRoute(
  activeRuntimeId: null | string | undefined,
  mappedRuntimeId: null | string | undefined,
  statesByRuntimeId: ReadonlyMap<string, ClientSessionState>,
  storedSessionId?: string
): SessionProfileRoute | undefined {
  for (const runtimeId of [activeRuntimeId, mappedRuntimeId]) {
    if (!runtimeId) {
      continue
    }

    const state = statesByRuntimeId.get(runtimeId)

    if (storedSessionId && state?.storedSessionId && state.storedSessionId !== storedSessionId) {
      continue
    }

    const route = sessionOwnerRouteFromScope(state?.owner ?? runtimeSessionOwner(runtimeId))

    if (route) {
      return route
    }
  }

  return undefined
}

export function takeWarmSessionCache(
  storedSessionId: string,
  runtimeIdByStoredSessionId: Map<string, string>,
  sessionStateByRuntimeId: Map<string, ClientSessionState>,
  requestedOwner: SessionProfileRoute | undefined,
  hasPaintedTranscript: boolean
): { runtimeId: string; state: ClientSessionState } | null {
  const runtimeId = runtimeIdByStoredSessionId.get(storedSessionId)
  const state = runtimeId ? sessionStateByRuntimeId.get(runtimeId) : undefined

  if (!runtimeId || !state) {
    return null
  }

  if (state.storedSessionId !== storedSessionId) {
    runtimeIdByStoredSessionId.delete(storedSessionId)
    sessionStateByRuntimeId.delete(runtimeId)
    dropSessionState(runtimeId)

    return null
  }

  if (requestedOwner && !sessionOwnerMatchesRoute(state.owner ?? runtimeSessionOwner(runtimeId), requestedOwner)) {
    return null
  }

  // A session.info heartbeat can create a metadata-only slice while detached.
  // Check the cache before grafting pending rows makes it look populated.
  if (hasPaintedTranscript && !state.messages.length) {
    return null
  }

  return { runtimeId, state }
}

// session.info followed by message.delta can populate a replacement runtime
// with just a live tail. Only the runtime that owned this view or a proven
// history page may displace its painted transcript before session.resume.
export function warmActivationProof(
  hit: ReturnType<typeof takeWarmSessionCache>,
  stored: SessionInfo | undefined,
  storedSessionId: string,
  scope: TranscriptProvenanceScope,
  viewRuntimeId: null | string,
  keepsPaintedTranscript: boolean,
  paintedMessageCount: number
) {
  const expectedProvenance = stored
    ? createPersistedDisplayTranscriptProvenance({
        lineageRootId: stored._lineage_root_id ?? null,
        scope,
        storedSessionId
      })
    : null
  const hasValidProvenance = Boolean(
    hit && expectedProvenance && hasPersistedDisplayTranscriptProvenance(hit.state, expectedProvenance)
  )
  const canActivate = !keepsPaintedTranscript || !paintedMessageCount || hit?.runtimeId === viewRuntimeId || hasValidProvenance

  return { canActivate, expectedProvenance, hasValidProvenance }
}

export function isSameSelectedSession(
  selectedStoredId: null | string,
  targetStoredId: string,
  activeRuntimeId: null | string,
  mappedRuntimeId: string | undefined,
  statesByRuntimeId: ReadonlyMap<string, ClientSessionState>,
  requestedOwner: SessionProfileRoute | undefined
): boolean {
  if (selectedStoredId !== targetStoredId) {
    return false
  }

  if (!requestedOwner) {
    return true
  }

  const runtimeId = activeRuntimeId ?? mappedRuntimeId

  if (!runtimeId) {
    return false
  }

  const bound = statesByRuntimeId.get(runtimeId)?.owner ?? runtimeSessionOwner(runtimeId)

  return sessionOwnerMatchesRoute(bound, requestedOwner)
}

/** A resume may keep rows already painted for the same chat: a reconnect
 *  re-resume, or a dial that could not prove the owner while that chat was on
 *  screen. A genuine route change moved the selection first, so it clears. */
/** True when the runtime bound for this resume belongs to a DIFFERENT owner
 *  than the one requested: twin stored ids across machines/profiles must never
 *  share a transcript. No bound runtime or no requested owner is unproven. */
export function resumeOwnerConflict(
  activeRuntimeId: null | string,
  mappedRuntimeId: string | undefined,
  statesByRuntimeId: ReadonlyMap<string, ClientSessionState>,
  requestedOwner: SessionProfileRoute | undefined
): boolean {
  if (!requestedOwner) {
    return false
  }

  const runtimeId = activeRuntimeId ?? mappedRuntimeId

  if (!runtimeId) {
    return false
  }

  const bound = statesByRuntimeId.get(runtimeId)?.owner ?? runtimeSessionOwner(runtimeId)

  return Boolean(bound) && !sessionOwnerMatchesRoute(bound, requestedOwner)
}

export function keepsPaintedResume(
  resumedSameSelectedSession: boolean,
  selectedStoredSessionIdAtEntry: null | string,
  storedSessionId: string,
  paintedMessageCount: number,
  activeRuntimeId: null | string,
  mappedRuntimeId: string | undefined,
  statesByRuntimeId: ReadonlyMap<string, ClientSessionState>,
  requestedOwner: SessionProfileRoute | undefined
): boolean {
  if (resumeOwnerConflict(activeRuntimeId, mappedRuntimeId, statesByRuntimeId, requestedOwner)) {
    return false
  }

  return (
    resumedSameSelectedSession ||
    (selectedStoredSessionIdAtEntry === storedSessionId && paintedMessageCount > 0)
  )
}

export function closeSettingsRoute(
  selectedStoredSessionId: null | string,
  activeRuntimeId: null | string | undefined,
  runtimeIdByStoredSessionId: ReadonlyMap<string, string>,
  statesByRuntimeId: ReadonlyMap<string, ClientSessionState>,
  rememberedOwner: (storedId: string) => SessionProfileRoute | undefined
): string {
  if (!selectedStoredSessionId) {
    return NEW_CHAT_ROUTE
  }

  const owner =
    boundSessionOwnerRoute(
      activeRuntimeId,
      runtimeIdByStoredSessionId.get(selectedStoredSessionId),
      statesByRuntimeId,
      selectedStoredSessionId
    ) ?? rememberedOwner(selectedStoredSessionId)

  return sessionRoute(selectedStoredSessionId, sessionRouteOwnerForWindow(owner))
}

export { sessionRouteOwnerForWindow } from '@/lib/browser-session-url'
