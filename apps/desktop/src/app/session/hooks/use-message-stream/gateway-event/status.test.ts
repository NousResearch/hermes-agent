// @vitest-environment jsdom
// The gateway `error` event (tui_gateway/prompt_turn.py) carries only a
// message — no error_surface. The dispatcher must still classify the two
// refusals it can mean so the card and toast read like a classified turn:
// plain words up front, raw text demoted to the detail line, and Retry gone
// where retrying reproduces the failure.
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $notifications, dismissNotification } from '@/store/notifications'
import { requestDesktopOnboarding } from '@/store/onboarding'
import { clearAllPrompts, sessionApprovalRequests, setApprovalRequest } from '@/store/prompts'
import {
  handleProviderAuthChanged,
  resetProviderAuthHealthForGatewaySwitch,
  resetProviderAuthHealthForTests
} from '@/store/provider-auth-health'

import { handleStatusEvent } from './status'
import type { GatewayEventContext } from './types'

vi.mock('@/store/native-notifications', () => ({ dispatchNativeNotification: vi.fn() }))
vi.mock('@/store/onboarding', () => ({ requestDesktopOnboarding: vi.fn() }))

const OWNED_REFUSAL =
  'Session 20260909_095312_6b93f5 already has a live owner (tui, pid 32977, lease age 22m). ' +
  'Attach through a compatible owner, or close the session in its owning surface before resuming here.'

function errorContext(message: string, code?: string) {
  const failAssistantMessage = vi.fn()
  const payload = { code, message } as GatewayEventContext['payload']

  const ctx: GatewayEventContext = {
    deps: {
      compactedTurnRef: { current: new Set<string>() },
      failAssistantMessage,
      flushQueuedDeltas: vi.fn(),
      hydrateFromStoredSession: vi.fn(),
      queryClient: { invalidateQueries: vi.fn() },
      sessionStateByRuntimeIdRef: { current: new Map() },
      updateSessionState: vi.fn()
    } as unknown as GatewayEventContext['deps'],
    event: { payload, session_id: 'sess-1', type: 'error' },
    explicitSid: 'sess-1',
    fromActiveSource: () => true,
    isActiveEvent: false,
    occurredAt: 1_700_000_100,
    payload,
    scheduleConfigRefresh: vi.fn(),
    sessionId: 'sess-1'
  }

  return { ctx, failAssistantMessage }
}

afterEach(() => {
  $notifications.set([])
  vi.mocked(requestDesktopOnboarding).mockClear()
})

it('shows the same failure again after automatic recovery but honors manual dismissal', () => {
  const stale = {
    checked_at: 1,
    cli_command: '',
    provider: 'anthropic',
    provider_label: 'Anthropic',
    status: 'stale'
  }
  const id = 'provider-auth:primary:default:anthropic'
  const visible = () => $notifications.get().some(item => item.id === id)

  try {
    handleProviderAuthChanged(stale)
    expect(visible()).toBe(true)
    handleProviderAuthChanged({ ...stale, status: 'healthy' })
    expect(visible()).toBe(false)
    handleProviderAuthChanged(stale)
    expect(visible()).toBe(true)
    dismissNotification(id)
    handleProviderAuthChanged(stale)
    expect(visible()).toBe(false)

    // Connection-scoped absent event must withdraw the connection-scoped toast.
    const scopedId = 'provider-auth:gw-1:default:anthropic'
    handleProviderAuthChanged({ ...stale, checked_at: 10 }, 'gw-1')
    expect($notifications.get().some(item => item.id === scopedId)).toBe(true)
    handleProviderAuthChanged({ ...stale, checked_at: 11, status: 'absent' }, 'gw-1')
    expect($notifications.get().some(item => item.id === scopedId)).toBe(false)

    // Primary backend switch reset must withdraw primary stale toasts while keeping surviving secondary gateways.
    handleProviderAuthChanged({ ...stale, checked_at: 12, provider: 'openai-codex', provider_label: 'OpenAI Codex' })
    handleProviderAuthChanged({ ...stale, checked_at: 12 }, 'gw-secondary')
    expect($notifications.get().some(item => item.id === 'provider-auth:primary:default:openai-codex')).toBe(true)
    expect($notifications.get().some(item => item.id === 'provider-auth:gw-secondary:default:anthropic')).toBe(true)
    resetProviderAuthHealthForGatewaySwitch()
    expect($notifications.get().some(item => item.id === 'provider-auth:primary:default:openai-codex')).toBe(false)
    expect($notifications.get().some(item => item.id === 'provider-auth:gw-secondary:default:anthropic')).toBe(true)
  } finally {
    resetProviderAuthHealthForTests()
  }
})

describe('gateway `error` event → error card + toast', () => {
  it('keeps folder and site cards open when the turn ends with an error, and drops command approvals', () => {
    // The card's sender waits on a folder or site card, so the end of the turn does not close it.
    setApprovalRequest({ command: 'rm -rf build', description: 'd', requestId: 'cmd', sessionId: 'sess-1' })
    setApprovalRequest({
      command: '',
      description: 'Allow C:\\docs',
      kind: 'access',
      requestId: 'folder',
      sessionId: 'sess-1',
      target: { access: 'read', path: 'C:\\docs' }
    })
    setApprovalRequest({
      command: '',
      description: 'Allow the sandbox to reach pypi.org',
      kind: 'network',
      requestId: 'site',
      sessionId: 'sess-1',
      target: { host: 'pypi.org' }
    })

    expect(handleStatusEvent(errorContext('The provider returned an error.').ctx)).toBe(true)
    expect(
      sessionApprovalRequests('sess-1')
        .get()
        .map(request => request.requestId)
    ).toEqual(['folder', 'site'])

    clearAllPrompts()
  })

  it('stamps SESSION_NOT_OWNED on a live-owner refusal so the card drops Retry', () => {
    const { ctx, failAssistantMessage } = errorContext(OWNED_REFUSAL)

    expect(handleStatusEvent(ctx)).toBe(true)

    expect(failAssistantMessage).toHaveBeenCalledWith(
      'sess-1',
      OWNED_REFUSAL,
      1_700_000_100,
      expect.objectContaining({ code: 'SESSION_NOT_OWNED', retryable: false })
    )
  })

  it('toasts the plain explanation, not the lease jargon, and keeps the raw text as detail', () => {
    const { ctx } = errorContext(OWNED_REFUSAL)

    handleStatusEvent(ctx)

    const toast = $notifications.get()[0]

    expect(toast.message).toBeTruthy()
    expect(toast.message).not.toMatch(/lease|pid|live owner/i)
    expect(toast.detail).toBe(OWNED_REFUSAL)
    expect(toast.action).toBeUndefined()
  })

  it('routes a blank install to onboarding on the gateway code, whatever the sentence says', () => {
    // agent init with no usable provider: the gateway stamps code=provider_not_configured
    // (tui_gateway/server.py). The fix for this chat is setup, so the user must land there and
    // not on a toast — even after the sentence is reworded again.
    const { ctx } = errorContext(
      'Hermes could not start the assistant. Details: something new we never matched.',
      'provider_not_configured'
    )

    handleStatusEvent(ctx)

    expect(requestDesktopOnboarding).toHaveBeenCalledTimes(1)
  })

  it('does not route an unrelated failure to onboarding', () => {
    const { ctx } = errorContext('Hermes could not finish this turn. Try again.')

    handleStatusEvent(ctx)

    expect(requestDesktopOnboarding).not.toHaveBeenCalled()
  })

  it("keeps the server's own plain copy as the toast message when no code was recovered", () => {
    // tui_gateway/user_messages.py already writes actionable sentences for
    // pre-turn failures; the generic "couldn't finish" gloss must not bury them.
    const serverCopy = 'Hermes could not start the assistant for this chat. Check your model settings and try again.'
    const { ctx, failAssistantMessage } = errorContext(serverCopy)

    handleStatusEvent(ctx)

    expect(failAssistantMessage).toHaveBeenCalledWith('sess-1', serverCopy, 1_700_000_100, null)
    const toast = $notifications.get()[0]
    expect(toast.message).toBe(serverCopy)
    expect(toast.detail).toBeUndefined()
  })

  it('raises no toast for the session on screen when its card explains the code (one event, one surface)', () => {
    const { ctx, failAssistantMessage } = errorContext('[Errno 28] No space left on device')

    handleStatusEvent({ ...ctx, isActiveEvent: true })

    expect(failAssistantMessage).toHaveBeenCalledTimes(1)
    expect($notifications.get()).toEqual([])
  })

  it("still toasts a bare error's server sentence on screen: the card copy is generic", () => {
    const sentence = 'Another Hermes process holds the auth store lock. Wait for it to finish or close it, then retry.'
    const { ctx } = errorContext(sentence)

    handleStatusEvent({ ...ctx, isActiveEvent: true })

    expect($notifications.get()).toEqual([expect.objectContaining({ message: sentence })])
  })
})

// One credits toast per key stands for every chat that raised it; a chat leaving the Nous route
// (`notification.clear` with `scope: 'session'`, agent/credits_tracker.py clear_off_route_notices)
// withdraws only its own claim.
describe('credits notice shared across sessions', () => {
  const DEPLETED = { key: 'credits.depleted', kind: 'sticky', level: 'error', text: '✕ Credits used up' }

  function frame(
    type: 'notification.clear' | 'notification.show',
    sessionId: string,
    payload: object,
    connectionId = 'local'
  ) {
    const ctx = errorContext('').ctx
    const typed = payload as GatewayEventContext['payload']

    return {
      ...ctx,
      event: { connectionId, payload: typed, session_id: sessionId, type },
      explicitSid: sessionId,
      payload: typed,
      sessionId
    } as GatewayEventContext
  }

  /** A frame with no `session_id` that the dispatcher routed to the focused chat. */
  function sessionless(type: 'notification.clear' | 'notification.show', focused: string, payload: object) {
    const ctx = frame(type, focused, payload)

    return { ...ctx, event: { ...ctx.event, session_id: undefined }, explicitSid: '' } as GatewayEventContext
  }

  const depletedToasts = () => $notifications.get().filter(item => item.id === 'credits.depleted')

  it("a sessionless show is no chat's claim, even routed to the focused chat", () => {
    handleStatusEvent(sessionless('notification.show', 'sess-a', DEPLETED))
    handleStatusEvent(frame('notification.show', 'sess-a', DEPLETED))

    handleStatusEvent(frame('notification.clear', 'sess-a', { key: 'credits.depleted', scope: 'session' }))
    expect(depletedToasts()).toHaveLength(1)

    handleStatusEvent(frame('notification.clear', 'sess-a', { key: 'credits.depleted' }))
    expect(depletedToasts()).toHaveLength(0)
  })

  it('a claim ends with its toast: once the user closes it, a later chat owns the next one alone', () => {
    handleStatusEvent(frame('notification.show', 'sess-a', DEPLETED))
    dismissNotification('credits.depleted')

    handleStatusEvent(frame('notification.show', 'sess-b', DEPLETED))
    handleStatusEvent(frame('notification.clear', 'sess-b', { key: 'credits.depleted', scope: 'session' }))
    expect(depletedToasts()).toHaveLength(0)
  })

  it('keeps the toast when one chat leaves Nous while another still raised it', () => {
    handleStatusEvent(frame('notification.show', 'sess-a', DEPLETED))
    handleStatusEvent(frame('notification.show', 'sess-b', DEPLETED))
    expect(depletedToasts()).toHaveLength(1)

    handleStatusEvent(frame('notification.clear', 'sess-a', { key: 'credits.depleted', scope: 'session' }))
    expect(depletedToasts()).toHaveLength(1)

    handleStatusEvent(frame('notification.clear', 'sess-b', { key: 'credits.depleted', scope: 'session' }))
    expect(depletedToasts()).toHaveLength(0)
  })

  it('an unscoped clear (credits restored) dismisses it for every chat', () => {
    handleStatusEvent(frame('notification.show', 'sess-a', DEPLETED))
    handleStatusEvent(frame('notification.show', 'sess-b', DEPLETED))

    handleStatusEvent(frame('notification.clear', 'sess-a', { key: 'credits.depleted' }))
    expect(depletedToasts()).toHaveLength(0)

    // The claims went with the toast: a later show by A alone is withdrawn by A alone.
    handleStatusEvent(frame('notification.show', 'sess-a', DEPLETED))
    handleStatusEvent(frame('notification.clear', 'sess-a', { key: 'credits.depleted', scope: 'session' }))
    expect(depletedToasts()).toHaveLength(0)
  })
  it("an account recovery on one backend leaves another backend's claim", () => {
    handleStatusEvent(frame('notification.show', 'sess-a', DEPLETED, 'local'))
    handleStatusEvent(frame('notification.show', 'sess-b', DEPLETED, 'remote'))

    handleStatusEvent(frame('notification.clear', 'sess-a', { key: 'credits.depleted', scope: 'account' }, 'local'))
    expect(depletedToasts()).toHaveLength(1)

    handleStatusEvent(frame('notification.clear', 'sess-b', { key: 'credits.depleted', scope: 'account' }, 'remote'))
    expect(depletedToasts()).toHaveLength(0)
  })

  it('an account recovery ends every claim of its backend, sessionless ones included', () => {
    handleStatusEvent(frame('notification.show', 'sess-a', DEPLETED))
    handleStatusEvent(frame('notification.show', 'sess-b', DEPLETED))
    handleStatusEvent(sessionless('notification.show', 'sess-a', DEPLETED))

    handleStatusEvent(sessionless('notification.clear', 'sess-a', { key: 'credits.depleted', scope: 'account' }))
    expect(depletedToasts()).toHaveLength(0)
  })

  it('a session clear naming no session withdraws nothing', () => {
    handleStatusEvent(frame('notification.show', 'sess-a', DEPLETED))

    handleStatusEvent(sessionless('notification.clear', 'sess-a', { key: 'credits.depleted', scope: 'session' }))
    expect(depletedToasts()).toHaveLength(1)

    handleStatusEvent(frame('notification.clear', 'sess-a', { key: 'credits.depleted' }))
  })

  it("a replacement show of the same key keeps the other sessions' claims", () => {
    const usage = (text: string) => ({ key: 'credits.usage', kind: 'sticky', level: 'warn', text })
    const usageToasts = () => $notifications.get().filter(item => item.id === 'credits.usage')

    handleStatusEvent(frame('notification.show', 'sess-a', usage('$5 of $10')))
    handleStatusEvent(frame('notification.show', 'sess-b', usage('$5 of $10')))
    handleStatusEvent(frame('notification.show', 'sess-a', usage('$8 of $10')))

    handleStatusEvent(frame('notification.clear', 'sess-a', { key: 'credits.usage', scope: 'session' }))
    expect(usageToasts()).toEqual([expect.objectContaining({ message: '$8 of $10' })])

    handleStatusEvent(frame('notification.clear', 'sess-b', { key: 'credits.usage', scope: 'session' }))
    expect(usageToasts()).toHaveLength(0)
  })

  it('property: over any sequence of shows and clears, the toast is up iff an owner remains', () => {
    // A small deterministic PRNG (mulberry32) so a failure replays from its seed.
    function rng(seed: number) {
      return () => {
        seed = (seed + 0x6d2b79f5) | 0
        let t = Math.imul(seed ^ (seed >>> 15), 1 | seed)
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t

        return ((t ^ (t >>> 14)) >>> 0) / 4294967296
      }
    }

    const backends = ['local', 'remote']
    const sessions = ['s1', 's2', 's3', '']
    const scopes = ['session', 'account', 'session', 'account', undefined]

    for (let seed = 1; seed <= 200; seed++) {
      const next = rng(seed)
      const pick = <T>(items: T[]) => items[Math.floor(next() * items.length)]
      const owners = new Set<string>()

      handleStatusEvent(frame('notification.clear', 's1', { key: 'credits.depleted' })) // reset: an unscoped clear

      for (let step = 0; step < 40; step++) {
        const backend = pick(backends)
        const session = pick(sessions)
        const show = next() < 0.5
        const scope = show ? undefined : pick(scopes)
        const payload = show ? DEPLETED : { key: 'credits.depleted', ...(scope ? { scope } : {}) }
        const ctx = frame(show ? 'notification.show' : 'notification.clear', session, payload, backend)

        handleStatusEvent(
          session ? ctx : ({ ...ctx, event: { ...ctx.event, session_id: undefined } } as GatewayEventContext)
        )

        if (show) {
          owners.add(`${backend}/${session}`)
        } else if (!scope) {
          owners.clear()
        } else if (scope === 'account') {
          ;[...owners].filter(owner => owner.startsWith(`${backend}/`)).forEach(owner => owners.delete(owner))
        } else if (session) {
          owners.delete(`${backend}/${session}`)
        }

        expect({ seed, step, visible: depletedToasts().length === 1 }).toEqual({ seed, step, visible: owners.size > 0 })
      }
    }
  })
})
