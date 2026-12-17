import { JsonRpcGatewayError } from '@hermes/shared'
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { checkDispatch } from '@/api/dispatch-signal'
import type { ComposerConfirmedResult, ConfirmedSubmitGuard } from '@/app/chat/composer/confirmed-submit'
import * as contrib from '@/app/chat/composer/contrib'
import { useMiddlewareSubmit } from '@/app/chat/composer/hooks/use-middleware-submit'
import { en } from '@/i18n/en'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $composerAttachments } from '@/store/composer'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $sessions } from '@/store/session'
import { $sessionStates } from '@/store/session-states'

import type { SessionCreateOverrides } from '../use-session-actions/create-overrides'

import { useSubmitPrompt } from './submit'
import type { GatewayRequest, SubmitTextOptions } from './utils'

vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  retainGatewayForSessionTurn: vi.fn(async () => () => undefined)
}))

type ClientSessionState = ReturnType<typeof createClientSessionState>

// The agent the plugin showed the user: the ambient local socket's `default` profile on model m1.
const EXPECT = { connectionId: '', model: 'm1', profile: 'default' }

beforeEach(() => {
  window.localStorage.clear()
  $sessions.set([])
  $sessionStates.set({})
  $connection.set(null)
  $activeGatewayProfile.set('default')
})
afterEach(() => {
  cleanup()
  $composerAttachments.set([])
  vi.restoreAllMocks()
})

function guard() {
  const settled: ComposerConfirmedResult[] = []
  const verify = vi.fn(() => null)

  const confirmed: ConfirmedSubmitGuard = {
    expect: EXPECT,
    settle: result => void settled.push(result),
    verify
  }

  return { confirmed, settled, verify }
}

function putState(sid: string, state: ClientSessionState) {
  $sessionStates.set({ ...$sessionStates.get(), [sid]: state })
}

// The created chat as session.create leaves it: selected, its state slice reporting `model`.
function createdChat(refs: Refs, model = 'm1') {
  refs.activeSessionIdRef.current = 'rt-new'
  refs.selectedStoredSessionIdRef.current = 'stored-new'
  putState('rt-new', { ...createClientSessionState('stored-new'), model })

  return 'rt-new'
}

interface Refs {
  activeSessionIdRef: { current: null | string }
  selectedStoredSessionIdRef: { current: null | string }
}

function harness(opts: {
  activeRuntime?: string
  create?: (refs: Refs, overrides?: SessionCreateOverrides) => Promise<null | string>
  receipt?: Record<string, unknown>
  submitError?: unknown
  firstSubmitError?: unknown
  syncTo?: string
}) {
  const refs: Refs = {
    activeSessionIdRef: { current: opts.activeRuntime ?? null },
    selectedStoredSessionIdRef: { current: null }
  }

  const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
    if (method === 'prompt.submit' && opts.submitError) {
      throw opts.submitError
    }

    if (method === 'prompt.submit' && opts.firstSubmitError) {
      const error = opts.firstSubmitError
      opts.firstSubmitError = undefined

      throw error
    }

    return { session_id: params?.session_id, status: 'started', submission_id: params?.submission_id, ...opts.receipt }
  }) as unknown as GatewayRequest & ReturnType<typeof vi.fn>

  const create = vi.fn(
    async (_preview?: null | string, overrides?: SessionCreateOverrides) =>
      (await opts.create?.(refs, overrides)) ?? createdChat(refs)
  )

  const deps = {
    ...refs,
    busyRef: { current: false },
    copy: en.desktop,
    createBackendSessionForSend: create,
    getRoutedStoredSessionId: () => null,
    getRuntimeIdForStoredSession: (id: string) => (id === 'stored-new' ? 'rt-new' : null),
    getRouteToken: () => 'route',
    requestGateway,
    runtimeIdByStoredSessionIdRef: { current: new Map([['stored-new', 'rt-new']]) },
    resumeStoredSession: vi.fn(),
    syncAttachmentsForSubmit: vi.fn(async (sessionId: string) => ({ sessionId: opts.syncTo ?? sessionId, attachments: [] })),
    updateSessionState: vi.fn((sid: string, updater: (s: ClientSessionState) => ClientSessionState) => {
      const next = updater($sessionStates.get()[sid] ?? createClientSessionState())
      putState(sid, next)

      return next
    })
  }

  const { result } = renderHook(() => useSubmitPrompt(deps as never))
  const calls = (method: string) => requestGateway.mock.calls.filter(([m]) => m === method)

  return {
    create,
    refs,
    sync: deps.syncAttachmentsForSubmit,
    send: (text: string, options: SubmitTextOptions) => result.current(text, options),
    submits: () => calls('prompt.submit'),
    resumes: () => calls('session.resume')
  }
}

// A plugin's confirmed send rides the create (which verifies the owner and initial model), lands
// exactly once on the chat it created, and reports admission through the send's own callback.
it('passes the guard to create and admits once on the created chat', async () => {
  const { confirmed, settled, verify } = guard()
  const onAccepted = vi.fn()
  const { create, send, submits } = harness({})

  await act(async () => {
    expect(await send('teach me', { confirmed, onAccepted })).toBe(true)
  })

  expect(create.mock.calls[0][1]?.confirmed).toBe(confirmed)
  expect(submits()).toHaveLength(1)
  expect(submits()[0][1]).toMatchObject({ session_id: 'rt-new', text: 'teach me' })
  expect(onAccepted).toHaveBeenCalledWith({ runtimeSessionId: 'rt-new', storedSessionId: 'stored-new' })
  expect(settled).toEqual([])
  // The send never re-reads the ambient draft: the composer verified it, create verified the chat.
  expect(verify).not.toHaveBeenCalled()
})

it('keeps a draft photo private when a middleware returns text alone for a confirmed send', async () => {
  const photo = { id: 'private', kind: 'image', label: 'private.png', path: '/draft/private.png', refText: 'private.png' }
  $composerAttachments.set([photo as never])
  vi.spyOn(contrib, 'runComposerMiddleware').mockImplementation(async ({ text }) => ({ text }))
  const { confirmed } = guard()
  const { send, submits, sync } = harness({})
  const submit = vi.fn((value: string, options?: SubmitTextOptions) => send(value, options ?? {}))
  const { result } = renderHook(() => useMiddlewareSubmit(submit))
  await act(async () => {
    await result.current.onSubmit('teach me', { attachments: [], confirmed, onAccepted: vi.fn() })
  })
  expect(submits()).toHaveLength(1)
  expect(JSON.stringify(submits())).not.toContain('private.png')
  expect($composerAttachments.get()).toEqual([photo])
  expect(sync).not.toHaveBeenCalled()
  expect(submit.mock.calls[0]?.[1]?.attachments).toEqual([])
})

// The settle check rides each prompt.submit (the older-backend api_text resend too) to the wire, so a
// timeout landing while the request routes refuses it there; an unconfirmed send keeps its arity.
it('guards every confirmed prompt.submit, api_text fallback included, with a dispatch signal', async () => {
  const { confirmed, settled } = guard()
  confirmed.isSettled = () => settled.length > 0
  const refusal = new JsonRpcGatewayError('invalid params for prompt.submit: api_text: extra', { code: 4000 })
  const { send, submits } = harness({ firstSubmitError: refusal })

  await act(async () => {
    expect(await send('teach me', { agentNote: ' [note]', confirmed, onAccepted: vi.fn() })).toBe(true)
  })

  expect(submits().map(call => 'api_text' in (call[1] as object))).toEqual([true, false])
  const signals = submits().map(call => call[3] as AbortSignal | undefined)
  expect(signals.every(signal => signal instanceof AbortSignal)).toBe(true)
  signals.forEach(signal => expect(() => checkDispatch(signal)).not.toThrow())
  confirmed.settle({ reason: 'timeout', status: 'unconfirmed' })
  signals.forEach(signal => expect(() => checkDispatch(signal)).toThrow(expect.objectContaining({ name: 'AbortError' })))
  expect(signals.some(signal => signal?.aborted)).toBe(false)

  const plain = harness({})
  await act(async () => {
    await plain.send('hello', {})
  })
  expect(plain.submits()).toHaveLength(1)
  expect(plain.submits()[0]).toHaveLength(3)
})

it('never dispatches after the plugin timed out during create', async () => {
  const { confirmed, settled } = guard()
  confirmed.isSettled = () => settled.length > 0
  const onAccepted = vi.fn()
  const { send, submits } = harness({ create: async refs => {
    confirmed.settle({ reason: 'timeout', status: 'unconfirmed' })
    return createdChat(refs)
  } })
  await act(async () => { await send('teach me', { confirmed, onAccepted }) })
  expect(submits()).toHaveLength(0)
  expect(onAccepted).not.toHaveBeenCalled()
  expect(settled).toHaveLength(1)
})

// Every path that would put the text anywhere but a fresh admission on the verified chat refuses
// with nothing sent: an existing chat on screen, a busy target, a queue drain, a model changed on
// the created chat before the send, an attach step that recovered onto another runtime.
it.each([
  ['an existing chat is active', { activeRuntime: 'rt-old' }, {}, { reason: 'route', status: 'mismatch' }],
  ['the target is mid-turn', { activeRuntime: 'rt-old' }, { busy: true }, { reason: 'busy', status: 'unavailable' }],
  ['it is a queue drain', {}, { fromQueue: true }, { reason: 'busy', status: 'unavailable' }],
  [
    'the created chat runs another model',
    { create: async (refs: Refs) => createdChat(refs, 'm2') },
    {},
    { actual: { model: 'm2' }, reason: 'model', status: 'mismatch' }
  ],
  ['staging recovered onto another runtime', { syncTo: 'rt-recovered' }, { attach: true }, { reason: 'route', status: 'mismatch' }]
] as const)('sends nothing when %s', async (_label, setup, extra, expected) => {
  const { confirmed, settled } = guard()
  const onAccepted = vi.fn()

  if ('busy' in extra) {
    putState('rt-old', { ...createClientSessionState(), busy: true, model: 'm1' })
  }

  const { send, submits } = harness(setup)

  const attachments =
    'attach' in extra ? [{ id: 'a', kind: 'file', label: 'notes.md', path: '/x/notes.md', refText: '@file:notes.md' }] : undefined

  await act(async () => {
    expect(
      await send('teach me', {
        attachments: attachments as never,
        confirmed,
        onAccepted,
        ...('fromQueue' in extra && { fromQueue: true })
      })
    ).toBe(false)
  })

  expect(submits()).toHaveLength(0)
  expect(onAccepted).not.toHaveBeenCalled()
  expect(settled[0]).toMatchObject(expected)
})

// A stale runtime answers "session not found": a plain send resumes and re-submits on the
// recovered runtime, a confirmed one goes out once and is never rerouted.
it('never recovers or re-sends a confirmed prompt onto another runtime', async () => {
  const { confirmed } = guard()
  const onAccepted = vi.fn()
  const { resumes, send, submits } = harness({ submitError: Object.assign(new Error('session not found'), { code: 4001 }) })

  await act(async () => {
    expect(await send('teach me', { confirmed, onAccepted })).toBe(false)
  })

  expect(submits()).toHaveLength(1)
  expect(resumes()).toHaveLength(0)
  expect(onAccepted).not.toHaveBeenCalled()
})

// A receipt that is not a fresh admission (forwarded to an owner FIFO, deduped) settles as not
// admitted, and the composer's acceptance callback never fires for it.
it.each([
  ['forwarded', { forwarded: true, status: 'queued' }],
  ['deduplicated', { status: 'terminal' }]
])('reports a %s receipt as not admitted', async (_label, receipt) => {
  const { confirmed, settled } = guard()
  const onAccepted = vi.fn()
  const { send } = harness({ receipt })

  await act(async () => {
    await send('teach me', { confirmed, onAccepted })
  })

  expect(settled).toEqual([{ reason: 'not-admitted', status: 'unconfirmed' }])
  expect(onAccepted).not.toHaveBeenCalled()
})

// `/learn` on a fresh draft: slash created the chat, rendered its notice, then submits the kickoff
// into it explicitly while the ambient draft has moved on. The follow-up is judged on that chat
// (owner, model, no earlier user turn), never on the ambient draft; an older chat is refused.
it('sends a /learn follow-up into the chat it created without rechecking the ambient draft', async () => {
  const { confirmed, settled, verify } = guard()
  const onAccepted = vi.fn()
  const { create, send, submits } = harness({})

  putState('rt-learn', {
    ...createClientSessionState('stored-learn'),
    model: 'm1',
    messages: [{ id: 'notice', parts: [], role: 'system' }]
  })
  $activeGatewayProfile.set('default')

  await act(async () => {
    expect(
      await send('<learn skill body>', { confirmed, onAccepted, sessionId: 'rt-learn', storedSessionId: 'stored-learn' })
    ).toBe(true)
  })

  expect(create).not.toHaveBeenCalled()
  expect(submits()).toHaveLength(1)
  expect(onAccepted).toHaveBeenCalledOnce()
  expect(verify).not.toHaveBeenCalled()
  expect(settled).toEqual([])

  const older = guard()

  putState('rt-old', {
    ...createClientSessionState('stored-old'),
    model: 'm1',
    messages: [{ id: 'user-earlier', parts: [], role: 'user' }]
  })

  await act(async () => {
    expect(
      await send('<learn skill body>', { confirmed: older.confirmed, sessionId: 'rt-old', storedSessionId: 'stored-old' })
    ).toBe(false)
  })

  expect(submits()).toHaveLength(1)
  expect(older.settled[0]).toMatchObject({ reason: 'route', status: 'mismatch' })
})
