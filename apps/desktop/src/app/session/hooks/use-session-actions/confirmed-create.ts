import type { ComposerConfirmedResult, ConfirmedSubmitGuard } from '@/app/chat/composer/confirmed-submit'
import { newChatDraftOwner } from '@/store/focused-agent'
import { requestGatewayForAgent } from '@/store/gateway'
import { type AgentProfileRoute, normalizeProfileKey } from '@/store/profile'
import type { SessionCreateResponse } from '@/types/hermes'

import {
  createGatewaySessionForSend,
  discardPendingProjectCreate,
  type PreparedPendingProjectCreate
} from './pending-project-create'

type RequestGateway = <T>(method: string, params?: Record<string, unknown>) => Promise<T>

/**
 * The create barrier of a confirmed submit (`SessionCreateOverrides.confirmed`): the agent the
 * create is actually routed to, and the model its chat actually starts on, must be the ones the
 * caller showed the user. Checked on what this create captured and what the backend answered,
 * never on ambient atoms read later. A refusal settles `mismatch` here; the caller sends nothing.
 */

/** The owner this create captured: its route, else the profile it read (the draft-owner shape). */
function capturedOwner(route: AgentProfileRoute | null, profile: string) {
  const ambientConnection = newChatDraftOwner().connectionId

  return route
    ? { connectionId: route.connectionId.trim() || ambientConnection, profile: normalizeProfileKey(route.profile) }
    : { connectionId: ambientConnection, profile: normalizeProfileKey(profile) }
}

/** Settle the refusal and disarm the create's armed project: no session lands for it. */
function refuse(
  guard: ConfirmedSubmitGuard,
  pending: PreparedPendingProjectCreate,
  result: ComposerConfirmedResult
): false {
  discardPendingProjectCreate(pending)
  guard.settle(result)

  return false
}

/** Recheck after the owner socket lease and propagate the deadline through field retries. */
export async function createAfterLease(
  guard: ConfirmedSubmitGuard | undefined,
  route: AgentProfileRoute | null,
  profile: string,
  params: Record<string, unknown>,
  pending: PreparedPendingProjectCreate,
  request: Parameters<typeof createGatewaySessionForSend>[2]
): Promise<SessionCreateResponse | null> {
  if (!confirmCreateRequest(guard, route, profile, params, pending)) {
    return null
  }

  try {
    return await createGatewaySessionForSend(route, params, request, pending, guard?.isSettled)
  } catch (error) {
    if (!guard?.isSettled?.()) {
      throw error
    }

    discardPendingProjectCreate(pending)

    return null
  }
}

/** Before `session.create`: captured route + profile, and the model override when one rides. */
export function confirmCreateRequest(
  guard: ConfirmedSubmitGuard | undefined,
  route: AgentProfileRoute | null,
  profile: string,
  params: Record<string, unknown>,
  pending: PreparedPendingProjectCreate
): boolean {
  if (!guard) {
    return true
  }

  if (guard.isSettled?.()) {
    discardPendingProjectCreate(pending)
    return false
  }

  const owner = capturedOwner(route, profile)
  const { expect } = guard

  if (
    owner.profile !== normalizeProfileKey(expect.profile) ||
    owner.connectionId !== String(expect.connectionId ?? '').trim()
  ) {
    return refuse(guard, pending, { actual: owner, reason: 'route', status: 'mismatch' })
  }

  // A default pick sends no override: the backend's answer below is the only proof then.
  const model = typeof params.model === 'string' ? params.model.trim() : ''

  return (
    !model ||
    model === expect.model.trim() ||
    refuse(guard, pending, { actual: { model }, reason: 'model', status: 'mismatch' })
  )
}

/** After `session.create`, before activation: the model the backend says this chat starts on. */
export function confirmCreatedModel(
  guard: ConfirmedSubmitGuard | undefined,
  created: SessionCreateResponse,
  pending: PreparedPendingProjectCreate
): boolean {
  if (!guard) {
    return true
  }

  if (guard.isSettled?.()) {
    discardPendingProjectCreate(pending)
    return false
  }

  const model = typeof created.info?.model === 'string' ? created.info.model.trim() : ''

  return (
    (model !== '' && model === guard.expect.model.trim()) ||
    refuse(guard, pending, { actual: { model }, reason: 'model', status: 'mismatch' })
  )
}

/** Release a minted session nobody will use, on the backend that minted it. A canonical owner
 *  serves no `session.close`: hand its subscription back with a plain `session.detach` (the
 *  idle, never-admitted session ends; its row is never deleted). Legacy backends keep `session.close`. */
export function closeCreatedSession(
  created: SessionCreateResponse,
  route: AgentProfileRoute | null,
  requestGateway: RequestGateway
): Promise<unknown> {
  const raw = (created as { subscription_id?: unknown }).subscription_id
  const subscription = typeof raw === 'string' && raw ? raw : null
  const method = subscription ? 'session.detach' : 'session.close'
  const params = subscription
    ? { session_id: created.session_id, subscription_id: subscription }
    : { session_id: created.session_id }

  return (
    route ? requestGatewayForAgent(route.connectionId, route.profile, method, params) : requestGateway(method, params)
  ).catch(() => undefined)
}
