import { useAuiState } from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { createContext, useContext, useLayoutEffect, useState } from 'react'

import type { SessionView } from '@/app/chat/session-view'
import type { SubscriptionStateResponse } from '@/app/settings/billing/types'
import type { ChatMessage } from '@/lib/chat-messages'
import { type ErrorSurface, scheduledRetryDelayMs } from '@/lib/error-surface'
import { useStoresSelector } from '@/lib/use-session-slice'
import { attachFreePlanRecovery, type FreeLimitPhase, type FreePlanRecovery } from '@/store/free-plan-limit'
import { $activeGatewayRoute, $gateway, activeGatewayRoute } from '@/store/gateway'
import { ambientRequestFor } from '@/store/session-gone-latch'
import { ambientGatewayOwnsEverySession } from '@/store/session-owner-resolution'
import { knownOwnerForSession, requestForOwnedSession } from '@/store/session-states'

interface BoundTurn {
  checkActiveOwner(): boolean
  key: string
  messageId: string
  sessionId: string
  surface: ErrorSurface
  flow: FreePlanRecovery | null
}

const Turn = createContext<BoundTurn | null>(null)
export const FreePlanLimitProvider = Turn.Provider
const inactive = atom<FreeLimitPhase>('inactive')
const blocked = atom<FreeLimitPhase>('blocked')

function limitOwner(sessionId: string) {
  const owner = knownOwnerForSession(sessionId)

  if (typeof owner === 'object' && owner) {
    return owner
  }

  if (owner) {
    return { connectionId: null, profile: owner, targetProfile: undefined }
  }

  return ambientGatewayOwnsEverySession() ? { ...activeGatewayRoute(), targetProfile: undefined } : null
}

function limitTail(messages: readonly ChatMessage[], busy = false, isHistorical = false) {
  if (busy || isHistorical) {
    return undefined
  }

  const tail = messages.findLast(message => !message.hidden)

  return tail?.role === 'assistant' && tail.errorSurface?.code === 'free_plan_limit' ? tail : undefined
}

interface OwnerOptions {
  busy: boolean
  isHistorical: boolean
  messages: readonly ChatMessage[]
  sessionId: string | null
  storedId: string | null
  view: SessionView
  reload: (messageId: string) => Promise<void>
}

// Lives at the runtime boundary, not the transcript row. Scrolling the card out
// of the virtual list must not retire a queue, a focus listener, or the strip.
export function useFreePlanLimitOwner({
  messages,
  busy,
  isHistorical,
  sessionId,
  storedId,
  view,
  reload
}: OwnerOptions) {
  const tail = limitTail(messages, busy, isHistorical)
  const surface = tail?.errorSurface
  const messageId = tail?.id
  const promptId = tail && messages.findLast(message => message.role === 'user' && !message.hidden)?.id
  const owner = sessionId && messageId ? limitOwner(sessionId) : null
  const connection = owner?.connectionId
  const profile = owner?.profile
  const target = owner?.targetProfile ?? profile

  // Skip recovery binding when tools may have run so a plan refresh cannot offer or trigger blind prompt reload.
  const key =
    owner && promptId && surface?.toolsMayHaveRun !== true
      ? JSON.stringify([
          connection,
          profile,
          target,
          sessionId,
          storedId,
          promptId,
          messageId,
          surface?.orgId,
          surface?.resetsAt
        ])
      : null

  const [bound, setBound] = useState<BoundTurn | null>(null)

  useLayoutEffect(() => {
    if (!key || !profile || !sessionId || !messageId || !surface) {
      return
    }

    const current = () => {
      if (view.$runtimeId.get() !== sessionId || view.$storedId.get() !== storedId || view.$busy.get()) {
        return false
      }

      const messages = view.$messages.get()
      const live = limitTail(messages)

      if (
        live?.id !== messageId ||
        messages.findLast(message => message.role === 'user' && !message.hidden)?.id !== promptId ||
        live.errorSurface?.resetsAt !== surface.resetsAt ||
        live.errorSurface?.orgId !== surface.orgId
      ) {
        return false
      }

      const route = limitOwner(sessionId)

      return (
        route?.profile === profile &&
        route.connectionId === connection &&
        (route.targetProfile ?? route.profile) === target
      )
    }

    const subscription = async () => {
      const gateway = $gateway.get()

      if (!gateway) {
        throw new Error('Gateway unavailable')
      }

      return requestForOwnedSession<SubscriptionStateResponse>(
        sessionId,
        ambientRequestFor(gateway),
        'subscription.state',
        {
          profile: target
        }
      )
    }

    const { flow, detach } = attachFreePlanRecovery(
      key,
      { current, reload: () => reload(messageId), subscription },
      surface.resetsAt,
      surface.orgId
    )

    const checkActiveOwner = () => {
      const active = activeGatewayRoute()

      return current() && active.profile === profile && active.profile === target && active.connectionId === connection
    }

    setBound({ checkActiveOwner, key, messageId, sessionId, surface, flow })

    return detach
  }, [connection, key, messageId, profile, promptId, reload, sessionId, storedId, surface, target, view])

  if (bound && bound.key === key) {
    return bound
  }

  // An unresolved owner or unloaded prompt has no safe retry adapter. The
  // attributed failure can still show its original card, portal link and strip.
  return sessionId && messageId && surface
    ? { checkActiveOwner: noActiveOwner, key: '', messageId, sessionId, surface, flow: null }
    : null
}

// A foreign profile visible in a split can recover its own session but must
// not record telemetry through the active profile's identity.
const noActiveOwner = () => false

function useActiveOwner(turn: BoundTurn | null) {
  const checkActiveOwner = turn?.checkActiveOwner ?? noActiveOwner
  const isActiveOwner = useStoresSelector([$gateway, $activeGatewayRoute], checkActiveOwner)

  return { checkActiveOwner, isActiveOwner }
}

export function useFreePlanLimitCard(surface: ErrorSurface) {
  const turn = useContext(Turn)
  const messageId = useAuiState(state => state.message.id)
  const bound = turn?.messageId === messageId ? turn : null
  const flow = bound?.flow
  const phase = useStore(flow?.phase ?? (bound ? blocked : inactive))
  const attribution = useActiveOwner(bound)

  return {
    ...attribution,
    phase,
    canQueue: Boolean(flow) && phase === 'blocked' && scheduledRetryDelayMs(surface.resetsAt) !== null,
    queue: () => flow?.queue(),
    cancel: () => flow?.cancel(),
    retry: () => flow?.retry()
  }
}

export function useFreePlanLimitStrip(sessionId: string | null) {
  const turn = useContext(Turn)
  const phase = useStore(turn?.flow?.phase ?? (turn ? blocked : inactive))
  const attribution = useActiveOwner(turn)

  return turn?.sessionId === sessionId && (phase === 'blocked' || phase === 'queued')
    ? { ...attribution, surface: turn.surface }
    : null
}
