import type { AgentProfileRoute } from '@/store/profile'
import {
  setActiveSessionId,
  setFreshDraftReady,
  setNewChatWorkspaceTarget,
  setSelectedStoredSessionId,
  setSessionStartedAt
} from '@/store/session'
import { broadcastSessionsChanged } from '@/store/session-sync'
import type { SessionCreateResponse } from '@/types/hermes'

import { sessionRoute } from '../../../routes'

import type { SessionCreateOverrides } from './create-overrides'
import { adoptNewSessionDraft } from './draft-adoption'
import type { SessionActionsOptions } from './options'
import { sessionRouteOwnerForWindow } from './resume-owner'
import { runtimeOwner } from './runtime-owner'
import { applyRuntimeInfo } from './utils'

export interface HeldCreatedViewGuard {
  getRouteToken: () => string
  selectedStoredSessionIdRef: { current: null | string }
  pendingCreatedStoredSessionIdRef: { current: null | string }
}

/** Hand a submit the created chat's view publication to run once its prompt is on the wire. The
 *  user may pick another chat before then (a `/new <name>` title RPC, a slow attachment stage):
 *  that choice wins, so a route or selection that moved since the hold abandons the view instead
 *  of navigating back onto the chat the user just left. Abandoning only drops the create guard;
 *  the chat stays in the sidebar like any chat the user switched away from. */
export function holdCreatedSessionView(
  view: CreatedSessionView,
  hold: (publish: () => boolean, abandon: () => void) => void,
  guard: HeldCreatedViewGuard
): void {
  const heldRouteToken = guard.getRouteToken()

  const abandon = () => {
    if (view.stored && guard.pendingCreatedStoredSessionIdRef.current === view.stored) {
      view.releaseCreatingSessionGuard()
    }
  }

  hold(() => {
    if (guard.getRouteToken() !== heldRouteToken || guard.selectedStoredSessionIdRef.current !== view.stored) {
      abandon()

      return false
    }

    publishCreatedSessionView(view)

    return true
  }, abandon)
}

export interface CreatedSessionView {
  created: SessionCreateResponse
  stored: null | string
  capturedRoute: AgentProfileRoute | null
  capturedProfile: string | undefined
  runtimeStartedAt: number
  createOverrides?: SessionCreateOverrides
  navigate: SessionActionsOptions['navigate']
  releaseCreatingSessionGuard: () => void
  updateSessionState: SessionActionsOptions['updateSessionState']
}

/** What the view renders a freshly created chat from: its seeded turn, route, selection and active
 *  runtime. A submit holds this until its prompt is on the wire (holdViewPublish): published first,
 *  the new chat's render and mount-effect RPCs ran ahead of prompt.submit. */
export function publishCreatedSessionView(view: CreatedSessionView): void {
  const { created, stored, capturedRoute, createOverrides, runtimeStartedAt } = view

  createOverrides?.onRuntimeCreated?.(created.session_id, stored)

  if (stored) {
    adoptNewSessionDraft(stored)
    createOverrides?.onComposerScopeAssigned?.(stored)

    try {
      void view.navigate(sessionRoute(stored, sessionRouteOwnerForWindow(capturedRoute)), { replace: true })
    } catch {
      view.releaseCreatingSessionGuard()
    }

    // Other windows (e.g. a pop-out's main window) re-pull the shared list to see it.
    broadcastSessionsChanged()
  }

  setFreshDraftReady(false)
  setNewChatWorkspaceTarget(undefined)
  setActiveSessionId(created.session_id)
  setSelectedStoredSessionId(stored)
  setSessionStartedAt(runtimeStartedAt)
  const createdOwner = runtimeOwner(capturedRoute, view.capturedProfile)
  const runtimeInfo = applyRuntimeInfo(created.info, { owner: createdOwner })

  view.updateSessionState(
    created.session_id,
    state => ({ ...state, ...(runtimeInfo ?? {}), owner: createdOwner ?? state.owner, runtimeStartedAt }),
    stored
  )
}
