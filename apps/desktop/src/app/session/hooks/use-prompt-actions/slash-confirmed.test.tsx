import { renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { checkDispatch } from '@/api/dispatch-signal'
import { en } from '@/i18n/en'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection } from '@/store/session'
import { $sessionStates } from '@/store/session-states'

import { useSlashCommand } from './slash'

// Synthetic: the created chat's owner is Alice while the ambient socket is Bob's.
const fixture = vi.hoisted(() => ({
  created: 'rt-created',
  routed: [] as { method: string; owner: unknown; params?: Record<string, unknown>; signal?: AbortSignal }[],
  replies: {} as Record<string, unknown>
}))

vi.mock('@/store/session-states', async original => ({
  ...(await original<Record<string, unknown>>()),
  knownOwnerForSession: (id: null | string | undefined) =>
    id === fixture.created ? { connectionId: 'conn-alice', profile: 'alice' } : undefined
}))

vi.mock('@/store/session-request-router', async original => ({
  ...(await original<Record<string, unknown>>()),
  requestForSessionProfile: async (
    owner: unknown,
    _ambient: unknown,
    method: string,
    params?: Record<string, unknown>,
    _timeoutMs?: number,
    signal?: AbortSignal
  ) => {
    fixture.routed.push({ method, owner, params, signal })

    return fixture.replies[method] ?? {}
  }
}))

const ref = <T,>(current: T) => ({ current })

function setup(activeRuntimeId: null | string = null) {
  const ambient = vi.fn(async (method: string) => fixture.replies[method] ?? {})
  const create = vi.fn(async () => fixture.created)
  const submitPromptText = vi.fn(async () => true)
  const settle = vi.fn()
  const verify = vi.fn(() => null)
  const confirmed = { expect: { connectionId: 'conn-alice', model: 'm', profile: 'alice' }, settle, verify }

  const { result } = renderHook(() =>
    useSlashCommand({
      activeSessionIdRef: ref(activeRuntimeId),
      appendSessionTextMessage: vi.fn(),
      branchCurrentSession: vi.fn(async () => true),
      busyRef: ref(false),
      copy: en.desktop,
      createBackendSessionForSend: create,
      getRoutedStoredSessionId: () => null,
      getRuntimeIdForStoredSession: () => null,
      handleSkinCommand: () => '',
      handoffSession: vi.fn(async () => ({ ok: true })),
      openMemoryGraph: vi.fn(),
      refreshSessions: vi.fn(async () => undefined),
      requestGateway: ambient as never,
      resumeStoredSession: vi.fn(),
      selectedStoredSessionIdRef: ref(null),
      startFreshSessionDraft: vi.fn(),
      submitPromptText,
      updateSessionState: vi.fn() as never
    })
  )

  return { ambient, confirmed, create, run: (text: string) => result.current(text, { confirmed }), settle, submitPromptText, verify }
}

beforeEach(() => {
  fixture.routed = []
  fixture.replies = {}
  $connection.set({ mode: 'local', profile: 'bob' } as never)
  $activeGatewayProfile.set('bob')
})

afterEach(() => {
  $connection.set(null)
  $sessionStates.set({})
  vi.restoreAllMocks()
})

describe('confirmed slash submit', () => {
  it('sends /learn as one direct prompt on the chat its create minted, guard in hand', async () => {
    fixture.replies['command.learn_prompt'] = { message: 'LEARN PROMPT', type: 'send' }
    const { ambient, confirmed, create, run, settle, submitPromptText, verify } = setup()

    await run('/learn the repo')

    // The guard rode into the create; the slash never re-judged ambient state after it.
    expect(create).toHaveBeenCalledWith('/learn the repo', expect.objectContaining({ confirmed }))
    expect(verify).not.toHaveBeenCalled()
    // Direct prompt: no slash worker, and the dispatch went to Alice's chat, not Bob's socket.
    expect(fixture.routed.map(call => call.method)).toEqual(['command.learn_prompt'])
    expect(fixture.routed[0]!.owner).toEqual({ connectionId: 'conn-alice', profile: 'alice' })
    expect(ambient.mock.calls.map(([method]) => method)).not.toContain('slash.exec')
    expect(ambient.mock.calls.map(([method]) => method)).not.toContain('command.learn_prompt')

    const [text, options] = submitPromptText.mock.calls[0]! as unknown as [string, Record<string, any>]
    expect(text).toBe('LEARN PROMPT')
    expect(options.confirmed).toBe(confirmed)
    expect(options.sessionId).toBe(fixture.created)
    expect(options.destination.source).toEqual({ connectionId: 'conn-alice', profile: 'alice' })
    // Submit owns the settle from here (its admission callback).
    expect(settle).not.toHaveBeenCalled()
  })

  it('routes command.learn_prompt to its owner with a dispatch signal that refuses once settled', async () => {
    fixture.replies['command.learn_prompt'] = { message: 'LEARN PROMPT', type: 'send' }
    let settled = false
    const { confirmed, run } = setup()
    Object.assign(confirmed, { isSettled: () => settled })

    await run('/learn the repo')

    const [learn] = fixture.routed
    expect(learn).toMatchObject({ method: 'command.learn_prompt', owner: { connectionId: 'conn-alice', profile: 'alice' } })
    expect(learn!.signal).toBeInstanceOf(AbortSignal)
    expect(() => checkDispatch(learn!.signal)).not.toThrow()
    settled = true
    expect(() => checkDispatch(learn!.signal)).toThrow(expect.objectContaining({ name: 'AbortError' }))
    expect(learn!.signal!.aborted).toBe(false)
  })

  it.each([
    ['a desktop action', '/new title'],
    ['a picker', '/model'],
    ['an unverified backend command', '/custom-plugin do something'],
    ['an empty command', '/ ']
  ])('refuses %s before any effect', async (_label, command) => {
    const { ambient, create, run, settle, submitPromptText } = setup()

    await run(command)

    expect(settle).toHaveBeenCalledWith({ reason: 'invalid', status: 'unavailable' })
    expect(create).not.toHaveBeenCalled()
    expect(ambient).not.toHaveBeenCalled()
    expect(submitPromptText).not.toHaveBeenCalled()
  })

  it.each([
    ['an alias', { target: 'learn', type: 'alias' }],
    ['a prefill', { message: 'draft', type: 'prefill' }]
  ])('refuses %s reply without following it', async (_label, reply) => {
    fixture.replies['command.learn_prompt'] = reply
    const { run, settle, submitPromptText } = setup()

    await run('/learn x')

    expect(settle).toHaveBeenCalledWith({ reason: 'invalid', status: 'unavailable' })
    expect(fixture.routed.map(call => call.method)).toEqual(['command.learn_prompt'])
    expect(submitPromptText).not.toHaveBeenCalled()
  })

  it('refuses a busy chat before the command runs, and queues nothing', async () => {
    $sessionStates.set({ 'rt-busy': { busy: true } } as never)
    const { run, settle, submitPromptText, verify } = setup('rt-busy')

    await run('/learn x')

    expect(verify).toHaveBeenCalledOnce()
    expect(settle).toHaveBeenCalledWith({ reason: 'busy', status: 'unavailable' })
    expect(fixture.routed).toEqual([])
    expect(submitPromptText).not.toHaveBeenCalled()
  })
})
