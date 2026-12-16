import { freshDraftScope } from '@/store/composer'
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
import { routeTargetFromToken } from '../session-context-drift'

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
  startingFreshDraftKey?: string
}

/** Hand a submit the created chat's view publication to run once its prompt is on the wire. The
 *  user may pick another chat before then (a `/new <name>` title RPC, a slow attachment stage):
 *  that choice wins, so a route or selection that moved to a different chat since the hold abandons
 *  the view instead of navigating back onto the chat the user just left. Abandoning only drops the create guard;
 *  the chat stays in the sidebar like any chat the user switched away from. */
export function holdCreatedSessionView(
  view: CreatedSessionView,
  hold: (publish: () => boolean, abandon: () => void) => void,
  guard: HeldCreatedViewGuard
): void {
  const heldRouteToken = guard.getRouteToken()
  const heldFreshDraftKey = guard.startingFreshDraftKey ?? freshDraftScope()

  const abandon = () => {
    if (view.stored && guard.pendingCreatedStoredSessionIdRef.current === view.stored) {
      view.releaseCreatingSessionGuard()
    }
  }

  // The create guard's own retry navigates onto the created chat when the hold outlasts it (a slow
  // `/new <name>` title RPC): that route is where this publication goes anyway, not a user switch.
  const routeStillOurs = () => {
    const token = guard.getRouteToken()

    return token === heldRouteToken || (view.stored !== null && routeTargetFromToken(token) === view.stored)
  }

  const freshDraftStillOurs = () =>
    freshDraftScope() === heldFreshDraftKey ||
    (view.stored !== null && routeTargetFromToken(guard.getRouteToken()) === view.stored)

  hold(() => {
    if (!routeStillOurs() || guard.selectedStoredSessionIdRef.current !== view.stored || !freshDraftStillOurs()) {
      abandon()

      return false
    }

    publishCreatedSessionView(view)

    return true
  }, abandon)
}

export function deliverCreatedSessionView(
  view: CreatedSessionView,
  yoloArmed: boolean,
  guard: HeldCreatedViewGuard
): void {
  if (yoloArmed || !view.createOverrides?.holdViewPublish) {
    publishCreatedSessionView(view)
  } else {
    holdCreatedSessionView(view, view.createOverrides.holdViewPublish, guard)
  }
}

export function retryPendingCreatedNavigation(
  storedId: string,
  originFreshKey: string,
  navigate: SessionActionsOptions['navigate'],
  releaseGuard: () => void
): void {
  if (freshDraftScope() === originFreshKey) {
    try {
      void navigate(sessionRoute(storedId), { replace: true })
    } catch {
      // Ignore — release below still unblocks recovery.
    }
  }

  releaseGuard()
}

export interface CreatedSessionView {
  created: SessionCreateResponse
  stored: null | string
  capturedRoute: AgentProfileRoute | null
  capturedProfile: string | undefined
  originFreshDraftKey?: string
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
  const { created, stored, capturedRoute, createOverrides, originFreshDraftKey, runtimeStartedAt } = view

  createOverrides?.onRuntimeCreated?.(created.session_id, stored)

  if (stored) {
    adoptNewSessionDraft(stored, originFreshDraftKey)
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
