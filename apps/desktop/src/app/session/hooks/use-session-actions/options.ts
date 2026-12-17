// The hook's option bag and the branch-call shapes useSessionActions exposes.
import type { MutableRefObject } from 'react'
import type { NavigateFunction } from 'react-router'

import type { ChatMessage } from '@/lib/chat-messages'
import type { SessionOwnerScope } from '@/store/session-request-router'

import type { ClientSessionState } from '../../../types'

export interface SessionActionsOptions {
  activeSessionId: string | null
  activeSessionIdRef: MutableRefObject<string | null>
  busyRef: MutableRefObject<boolean>
  creatingSessionRef: MutableRefObject<boolean>
  ensureSessionState: (sessionId: string, storedSessionId?: string | null) => ClientSessionState
  getRouteToken: () => string
  getRoutedStoredSessionId: () => null | string
  holdSessionTranscriptView?: (runtimeId: string) => () => void
  navigate: NavigateFunction
  onFreshDraftRouteIntent?: () => void
  // `signal`: a dispatch guard (`@/api/dispatch-signal`), only passed by guarded requests.
  requestGateway: <T>(
    method: string,
    params?: Record<string, unknown>,
    timeoutMs?: number,
    signal?: AbortSignal
  ) => Promise<T>
  resetViewSync: () => void
  // Live route session id from the router. Used to drop creatingSessionRef only
  // after navigate to a freshly created/forked stored id has actually landed
  // (setTimeout(0) cleared the guard before the route caught up — #66057).
  routedSessionId: string | null
  runtimeIdByStoredSessionIdRef: MutableRefObject<Map<string, string>>
  selectedStoredSessionId: string | null
  selectedStoredSessionIdRef: MutableRefObject<string | null>
  sessionStateByRuntimeIdRef: MutableRefObject<Map<string, ClientSessionState>>
  syncSessionStateToView: (sessionId: string, state: ClientSessionState) => void
  updateSessionState: (
    sessionId: string,
    updater: (state: ClientSessionState) => ClientSessionState,
    storedSessionId?: string | null
  ) => ClientSessionState
}

export interface BranchLoadedSessionOptions {
  busy: boolean
  contextDrift?: () => null | string
  cwd?: string
  /** Set when the clicked bubble is on a history page (a timeline-rail jump), so it
   *  is not in `messages`: its durable row, or null when it has none. */
  historyRowId?: null | number
  messageId?: string
  messages: ChatMessage[]
  /** The machine/profile the initiating pane captured. A stored id is not
   *  unique across machines, so a tile's own owner outranks the cached row. */
  owner?: SessionOwnerScope
  runtimeId: null | string
  storedSessionId: null | string
}

/** The chat a composer's command resolved against (a split tile's, not the foreground's). */
export interface BranchTarget {
  owner?: SessionOwnerScope
  runtimeId: string
  storedSessionId: null | string
}
