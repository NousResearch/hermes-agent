import { useStore } from '@nanostores/react'
import { act, cleanup, render, waitFor } from '@testing-library/react'
import { startTransition, Suspense, useLayoutEffect, useRef } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { createSessionRpcDispatcher } from '@/app/contrib/session-rpc-dispatcher'
import { NEW_CHAT_ROUTE, routeSessionId, sessionRoute } from '@/app/routes'
import { usePromptActions } from '@/app/session/hooks/use-prompt-actions'
import { useSessionActions } from '@/app/session/hooks/use-session-actions'
import { useSessionStateCache } from '@/app/session/hooks/use-session-state-cache'
import {
  announceNewSessionDraftKey,
  clearSessionDraft,
  mainComposerScope,
  rotateFreshDraftKey,
  stashSessionDraft,
  takeSessionDraft
} from '@/store/composer'
import { getQueuedPrompts } from '@/store/composer-queue'
import { requestGatewayForAgent, requestGatewayForProfile } from '@/store/gateway'
import { reconcilePendingSubmissions } from '@/store/pending-submissions'
import * as notificationsModule from '@/store/notifications'
import { $newChatRoute } from '@/store/profile'
import {
  $activeSessionId,
  $selectedStoredSessionId,
  _resetSessionOwnerHintsForTests,
  setActiveSessionId,
  setAwaitingResponse,
  setBusy,
  setMessages,
  setSelectedStoredSessionId,
  setSessions,
  setYoloActive
} from '@/store/session'
import { $sessionStates, _resetSessionOwnerHoldsForTests } from '@/store/session-states'
import { pageStorage } from '@/test/page-storage'

import { composerPlainText } from '../rich-editor'
import type { ChatBarProps } from '../types'

import { useComposerDraft } from './use-composer-draft'
import { useComposerSubmit } from './use-composer-submit'

// Substitute the assistant-ui adapter and transport, not the draft DOM,
// subscription, persistence, creation, submit actions, cache or dispatcher.
// One test injects onSubmit to exercise a direct rejected promise too.
const composer = vi.hoisted(() => {
  let text = ''
  const listeners = new Set<() => void>()

  const runtime = {
    getState: () => ({ text }),
    subscribe: (listener: () => void) => {
      listeners.add(listener)

      return () => {
        listeners.delete(listener)
      }
    }
  }

  const api = {
    setText: (value: string) => {
      text = value
      listeners.forEach(listener => listener())
    }
  }

  return { aui: { composer: () => api }, runtime }
})

vi.mock('@assistant-ui/react', () => ({
  useAui: () => composer.aui,
  useAuiState: (selector: (state: { composer: { text: string } }) => unknown) =>
    selector({ composer: composer.runtime.getState() }),
  useComposerRuntime: () => composer.runtime
}))
vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  requestGatewayForAgent: vi.fn(),
  requestGatewayForProfile: vi.fn(),
  retainGatewayForAgent: vi.fn(async () => () => {}),
  retainGatewayForSessionTurn: vi.fn(async () => () => {})
}))
vi.mock('@/store/notifications', async original => ({
  ...(await original<Record<string, unknown>>())
}))
const notifyMock = vi.spyOn(notificationsModule, 'notify')
vi.mock('@/store/profile', async original => ({
  ...(await original<Record<string, unknown>>()),
  ensureGatewayAgent: vi.fn(async () => undefined),
  ensureGatewayProfile: vi.fn(async () => undefined)
}))

let handles: {
  cache: ReturnType<typeof useSessionStateCache>
  draft: ReturnType<typeof useComposerDraft>
  submit: ReturnType<typeof useComposerSubmit>
}

let route: string | null = 'stored-B'
const busyRef = { current: false }
const getRouteToken = () => `${route ? sessionRoute(route) : NEW_CHAT_ROUTE}::`

interface HarnessProps {
  pendingScope?: string
  resumeStoredSession?: () => Promise<void>
  suspend?: Promise<void>
  onSubmit?: ChatBarProps['onSubmit']
}

function PendingNavigation({ suspend }: Pick<HarnessProps, 'suspend'>) {
  if (suspend) {
    throw suspend
  }

  return null
}

function Harness({ pendingScope, resumeStoredSession, suspend, onSubmit }: HarnessProps) {
  const active = useStore($activeSessionId)
  const selected = useStore($selectedStoredSessionId)
  const attachments = useStore(mainComposerScope.$attachments)
  const queueEditRef = useRef(null)
  const creatingSessionRef = useRef(false)

  const cache = useSessionStateCache({
    activeSessionId: active,
    selectedStoredSessionId: selected,
    busyRef,
    setBusy,
    setAwaitingResponse,
    setMessages
  })

  const request = createSessionRpcDispatcher({
    ambientRequest: async () => {
      throw new Error('unexpected ambient request')
    },
    runtimeIdByStoredSessionIdRef: cache.runtimeIdByStoredSessionIdRef,
    selectedStoredSessionIdRef: cache.selectedStoredSessionIdRef,
    sessionStateByRuntimeIdRef: cache.sessionStateByRuntimeIdRef
  })

  const sessionActions = useSessionActions({
    activeSessionId: active,
    selectedStoredSessionId: selected,
    ...cache,
    busyRef,
    creatingSessionRef,
    getRoutedStoredSessionId: () => route,
    routedSessionId: route,
    getRouteToken,
    navigate: to => {
      route = routeSessionId(String(to))
    },
    requestGateway: request
  })

  const actions = usePromptActions({
    activeSessionId: active,
    ...cache,
    busyRef,
    branchCurrentSession: async () => false,
    createBackendSessionForSend: sessionActions.createBackendSessionForSend,
    getRoutedStoredSessionId: () => route,
    getRouteToken,
    handleSkinCommand: () => '',
    openMemoryGraph: () => {},
    openPickedSession: () => {},
    refreshSessions: async () => {},
    requestGateway: request,
    resumeStoredSession: resumeStoredSession ?? (async () => {
      throw new Error('unexpected resume')
    }),
    startFreshSessionDraft: () => {},
    sttEnabled: false
  })

  const activeQueueSessionKey = pendingScope ?? selected

  const draft = useComposerDraft({
    activeQueueSessionKey,
    focusKey: active,
    inputDisabled: false,
    queueEditRef,
    sessionId: active
  })

  const submit = useComposerSubmit({
    ...draft,
    activeQueueSessionKey,
    attachments,
    busy: false,
    disabled: false,
    inputDisabled: false,
    drainNextQueued: async () => false,
    exitQueuedEdit: () => false,
    onCancel: () => {},
    onSteer: actions.redirectPrompt,
    onSteerHidden: actions.injectHiddenPrompt,
    onSubmit: onSubmit ?? actions.submitText,
    queueCurrentDraft: () => false,
    queueEdit: null,
    queuedPrompts: [],
    sessionId: active
  })

  // Keep the test's actions bound to the committed tree during a transition.
  useLayoutEffect(() => {
    handles = { cache, draft, submit }
  })

  return (
    <>
      <div contentEditable data-testid="editor" ref={draft.editorRef} />
      <PendingNavigation suspend={suspend} />
    </>
  )
}

function view(props: HarnessProps = {}) {
  return (
    <Suspense fallback={<div>Pending navigation</div>}>
      <Harness {...props} />
    </Suspense>
  )
}

function navigate(session: 'A' | 'B' | null) {
  route = session ? `stored-${session}` : null
  setSelectedStoredSessionId(route)
  setActiveSessionId(session ? `rt-${session}` : null)
  busyRef.current = false
  setBusy(false)
}

function seed(props: HarnessProps = {}, initial: 'B' | null = 'B') {
  setSessions(
    (initial ? ['A', 'B'] : ['A']).map(id => ({
      id: `stored-${id}`,
      profile: 'default',
      source: 'desktop',
      message_count: 1,
      ended_at: null,
      input_tokens: 0,
      output_tokens: 0,
      is_active: true,
      last_active: 1,
      started_at: 1,
      model: null,
      preview: null,
      title: null,
      tool_call_count: 0
    }))
  )
  navigate(initial)
  const rendered = render(view(props))
  act(() => {
    handles.cache.ensureSessionState('rt-A', 'stored-A')

    if (initial) {
      handles.cache.ensureSessionState('rt-B', 'stored-B')
    }
  })

  return rendered
}

const editorText = () => composerPlainText(handles.draft.editorRef.current!).trim()
const flushDraft = () => act(() => window.dispatchEvent(new Event('pagehide')))

afterEach(() => {
  cleanup()
  composer.aui.composer().setText('')
  busyRef.current = false
  route = 'stored-B'
  mainComposerScope.clear()
  clearSessionDraft('stored-A')
  clearSessionDraft('stored-B')
  clearSessionDraft(null)
  _resetSessionOwnerHintsForTests({ storage: true })
  _resetSessionOwnerHoldsForTests()
  $sessionStates.set({})
  setYoloActive(false)
  announceNewSessionDraftKey(null)
  $newChatRoute.set(null)
  window.localStorage.clear()
  window.sessionStorage.clear()
  vi.clearAllMocks()
  vi.mocked(requestGatewayForAgent).mockReset()
  vi.mocked(requestGatewayForProfile).mockReset()
  setActiveSessionId(null)
  setSelectedStoredSessionId(null)
  setSessions([])
  setBusy(false)
  setAwaitingResponse(false)
  setMessages([])
})

it('keeps a late rejected B submit out of A’s draft and next ordinary Send (#66661)', async () => {
  let rejectSubmit!: (error: Error) => void
  vi.mocked(requestGatewayForProfile).mockImplementation(async (_profile, method) => {
    if (method !== 'prompt.submit') {
      throw new Error(`unexpected ${method}`)
    }

    return await new Promise((_resolve, reject) => {
      rejectSubmit = reject
    })
  })
  stashSessionDraft('stored-A', 'A’s own next question', [])
  stashSessionDraft('stored-B', 'B’s research report', [])
  seed()
  act(() => handles.submit.submitDraft())
  await waitFor(() =>
    expect(requestGatewayForProfile).toHaveBeenCalledWith(
      'default',
      'prompt.submit',
      expect.objectContaining({ session_id: 'rt-B', text: 'B’s research report' }),
      expect.anything(),
      undefined
    )
  )

  act(() => navigate('A'))
  expect(editorText()).toBe('A’s own next question')
  // The real action converts a transport rejection into accepted === false.
  await act(async () => {
    rejectSubmit(new Error('fixture transport rejected B submit'))
  })
  expect(editorText()).toBe('A’s own next question')
  flushDraft()
  expect(takeSessionDraft('stored-A').text.trim()).toBe('A’s own next question')
  expect(takeSessionDraft('stored-B').text.trim()).toBe('B’s research report')

  vi.mocked(requestGatewayForProfile).mockResolvedValue({ status: 'streaming' })
  act(() => handles.submit.submitDraft())
  await waitFor(() => expect(requestGatewayForProfile).toHaveBeenCalledTimes(2))
  expect(
    vi.mocked(requestGatewayForProfile).mock.calls.map(([, method, params]) => ({
      method,
      session: params?.session_id,
      text: params?.text
    }))
  ).toEqual([
    { method: 'prompt.submit', session: 'rt-B', text: 'B’s research report' },
    { method: 'prompt.submit', session: 'rt-A', text: 'A’s own next question' }
  ])
  act(() => navigate('B'))
  expect(editorText()).toBe('B’s research report')
})

it('restores text and attachments by the loaded draft owner, not an uncommitted navigation render', async () => {
  let rejectSubmit!: (error: Error) => void

  const onSubmit = vi.fn<ChatBarProps['onSubmit']>(
    () =>
      new Promise<boolean>((_resolve, reject) => {
        rejectSubmit = reject
      })
  )

  const attachmentA = { id: 'url-a', kind: 'url' as const, label: 'A reference' }
  const attachmentB = { id: 'url-b', kind: 'url' as const, label: 'B reference' }
  stashSessionDraft('stored-A', 'draft A', [attachmentA])
  stashSessionDraft('stored-B', 'draft B', [attachmentB])
  const rendered = seed({ onSubmit })
  act(() => handles.submit.submitDraft())
  expect(onSubmit).toHaveBeenCalledWith(expect.stringContaining('draft B'), {
    submission_id: expect.any(String),
    attachments: [attachmentB],
    composerScope: 'stored-B'
  })
  act(() => navigate('A'))

  // React starts rendering B again but cannot commit it. The render-time
  // queue ref now says B; the actual editor and draft-swap owner remain A.
  const suspended = new Promise<void>(() => {})
  await act(async () => {
    startTransition(() => rendered.rerender(view({ onSubmit, pendingScope: 'stored-B', suspend: suspended })))
  })
  expect(handles.draft.activeQueueSessionKeyRef.current).toBe('stored-B')
  expect(editorText()).toBe('draft A')
  await act(async () => {
    rejectSubmit(new Error('fixture rejected onSubmit promise'))
  })
  expect(editorText()).toBe('draft A')
  expect(mainComposerScope.$attachments.get()).toEqual([attachmentA])
  flushDraft()
  expect(takeSessionDraft('stored-A').text.trim()).toBe('draft A')
  expect(takeSessionDraft('stored-A').attachments).toEqual([attachmentA])
  expect(takeSessionDraft('stored-B').text.trim()).toBe('draft B')
  expect(takeSessionDraft('stored-B').attachments).toEqual([attachmentB])

  // Abandon the pending render, then really switch. Ordinary draft restore
  // recovers B; a rejection while B stays loaded must still repaint it.
  rendered.rerender(view({ onSubmit }))
  act(() => navigate('B'))
  expect(editorText()).toBe('draft B')
  expect(mainComposerScope.$attachments.get()).toEqual([attachmentB])
  await act(async () => {
    startTransition(() => rendered.rerender(view({ onSubmit, pendingScope: 'stored-A', suspend: suspended })))
  })
  expect(handles.draft.activeQueueSessionKeyRef.current).toBe('stored-A')
  onSubmit.mockResolvedValueOnce(false)
  await act(async () => handles.submit.submitDraft())
  expect(onSubmit).toHaveBeenLastCalledWith(expect.stringContaining('draft B'), {
    submission_id: expect.any(String),
    attachments: [attachmentB],
    composerScope: 'stored-B'
  })
  expect(editorText()).toBe('draft B')
  expect(mainComposerScope.$attachments.get()).toEqual([attachmentB])
  expect(takeSessionDraft('stored-B').text.trim()).toBe('draft B')
})

it.each([
  { destination: 'B', beforeCreateReturns: false },
  { destination: 'A', beforeCreateReturns: false },
  { destination: null, beforeCreateReturns: false },
  { destination: 'A', beforeCreateReturns: true }
] as const)(
  'restores a rejected real first send to its created scope ($destination, before create returns: $beforeCreateReturns)',
  async ({ destination, beforeCreateReturns }) => {
    const attachment = { id: 'url-first', kind: 'url' as const, label: 'first reference' }
    stashSessionDraft(null, 'my first question', [attachment])
    stashSessionDraft('stored-A', 'A’s own draft', [])
    $newChatRoute.set({ connectionId: 'connection-first-send', profile: 'default' })
    setYoloActive(beforeCreateReturns)

    let rejectRequest!: (error: Error) => void
    vi.mocked(requestGatewayForAgent).mockImplementation(async (_connection, _profile, method) => {
      if (method === 'session.create') {
        return { session_id: 'rt-B', stored_session_id: 'stored-B', info: {} }
      }

      if (method === (beforeCreateReturns ? 'config.set' : 'prompt.submit')) {
        return new Promise((_resolve, reject) => {
          rejectRequest = reject
        })
      }

      throw new Error(`unexpected ${method}`)
    })

    seed({}, null)
    act(() => handles.submit.submitDraft())
    await waitFor(() => expect(rejectRequest).toBeTypeOf('function'))
    expect(route).toBe('stored-B')
    expect(handles.draft.draftScopeRef.current).toBe('stored-B')
    expect(editorText()).toBe('')
    expect(mainComposerScope.$attachments.get()).toEqual([])
    expect(vi.mocked(requestGatewayForAgent).mock.calls.map(([, , method]) => method)).toEqual([
      'session.create',
      beforeCreateReturns ? 'config.set' : 'prompt.submit'
    ])

    if (destination !== 'B') {
      // A different stored chat OR a new pre-session draft is not the owner
      // of this submit, even though this submit originally captured null.
      stashSessionDraft(null, 'another fresh draft', [])
      act(() => navigate(destination))
    }

    // Creation can await an armed-YOLO config write after it assigns the
    // stored key. Its eventual drift abort must still restore to that key.
    await act(async () => rejectRequest(new Error('fixture transport rejected first send')))
    expect(editorText()).toBe(
      destination === 'B' ? 'my first question' : destination === 'A' ? 'A’s own draft' : 'another fresh draft'
    )
    expect(mainComposerScope.$attachments.get()).toEqual(destination === 'B' ? [attachment] : [])
    flushDraft()
    expect(takeSessionDraft('stored-B').text.trim()).toBe('my first question')
    expect(takeSessionDraft('stored-B').attachments).toEqual([attachment])
    expect(takeSessionDraft('stored-A').text.trim()).toBe('A’s own draft')
    expect(takeSessionDraft(null).text.trim()).toBe(destination === 'B' ? '' : 'another fresh draft')
    act(() => navigate('B'))
    expect(editorText()).toBe('my first question')
    expect(mainComposerScope.$attachments.get()).toEqual([attachment])
  }
)

it('does not treat arbitrary navigation during a real create as assignment of the rejected draft', async () => {
  stashSessionDraft(null, 'unsent first question', [])
  stashSessionDraft('stored-A', 'A’s own draft', [])
  $newChatRoute.set({ connectionId: 'connection-aborted-create', profile: 'default' })
  let completeCreate!: (value: unknown) => void
  vi.mocked(requestGatewayForAgent).mockImplementation(async (_connection, _profile, method) => {
    if (method === 'session.create') {
      return new Promise(resolve => {
        completeCreate = resolve
      })
    }

    if (method === 'session.close') {
      return {}
    }

    throw new Error(`unexpected ${method}`)
  })

  seed({}, null)
  act(() => handles.submit.submitDraft())
  await waitFor(() => expect(completeCreate).toBeTypeOf('function'))
  act(() => navigate('A'))
  await act(async () => completeCreate({ session_id: 'rt-B', stored_session_id: 'stored-B', info: {} }))
  expect(vi.mocked(requestGatewayForAgent).mock.calls.map(([, , method]) => method)).toEqual([
    'session.create',
    'session.close'
  ])
  expect(route).toBe('stored-A')
  expect(editorText()).toBe('A’s own draft')
  flushDraft()
  expect(takeSessionDraft('stored-A').text.trim()).toBe('A’s own draft')
  expect(takeSessionDraft('stored-B').text.trim()).toBe('')
  expect(takeSessionDraft(null).text.trim()).toBe('unsent first question')
  act(() => navigate(null))
  expect(editorText()).toBe('unsent first question')
})

it('sends the first prompt of a chat keyed by its per-lifecycle fresh-draft scope', async () => {
  // The composer keys an unsaved chat by `__new__:<uuid>` (composer/index.tsx
  // activeQueueSessionKey), not null. That scope must still read as
  // "pre-session" so the created session is not taken for composer drift.
  const freshKey = rotateFreshDraftKey()
  stashSessionDraft(freshKey, 'hello from a fresh chat', [])
  $newChatRoute.set({ connectionId: 'connection-fresh-key', profile: 'default' })
  vi.mocked(requestGatewayForAgent).mockImplementation(async (_connection, _profile, method) => {
    if (method === 'session.create') {
      return { session_id: 'rt-B', stored_session_id: 'stored-B', info: {} }
    }

    if (method === 'prompt.submit') {
      return { status: 'streaming' }
    }

    throw new Error(`unexpected ${method}`)
  })

  seed({ pendingScope: freshKey }, null)
  expect(editorText()).toBe('hello from a fresh chat')
  act(() => handles.submit.submitDraft())
  await waitFor(() => expect(requestGatewayForAgent).toHaveBeenCalledTimes(2))
  expect(
    vi.mocked(requestGatewayForAgent).mock.calls.map(([, , method, params]) => ({
      method,
      text: (params as { text?: string } | undefined)?.text
    }))
  ).toEqual([
    { method: 'session.create', text: undefined },
    { method: 'prompt.submit', text: 'hello from a fresh chat' }
  ])
  expect(route).toBe('stored-B')
})

// N7: the owner deduplicates by submission identity (`admit_session_input` replays the
// terminal row). Only an explicit retry of the restored draft may reuse an uncertain send's
// identity; a new message with the same text is a new turn, and a reload keeps the retry.
it('a new identical message never adopts an unconfirmed send; the restored draft retries it exactly', async () => {
  const admitted = new Set<string>()
  let loseAck = true
  vi.mocked(requestGatewayForProfile).mockImplementation(async (_profile, method, params) => {
    if (method !== 'prompt.submit') { throw new Error(`unexpected ${method}`) }
    const id = String((params as Record<string, unknown>).submission_id)
    const replay = admitted.has(id)
    admitted.add(id)

    if (loseAck) {
      loseAck = false
      throw new Error('connection closed')
    }

    return { admission_id: id, status: replay ? 'terminal' : 'started' }
  })
  const ids = () => vi.mocked(requestGatewayForProfile).mock.calls.map(([, , params]) => String((params as Record<string, unknown>).submission_id))
  stashSessionDraft('stored-B', 'continue', [])
  seed()

  // The ACK is lost (the turn may have run): the draft comes back for the user to decide.
  act(() => handles.submit.submitDraft())
  await waitFor(() => expect(editorText()).toBe('continue'))
  expect(ids()).toHaveLength(1)

  // Typing the same words anew is a new message: a fresh identity, so a turn really runs.
  act(() => {
    composer.aui.composer().setText('')
    composer.aui.composer().setText('continue')
  })
  await act(async () => handles.submit.submitDraft())
  await waitFor(() => expect(ids()).toHaveLength(2))
  expect(ids()[1]).not.toBe(ids()[0])

  // A restored draft, unchanged across a renderer reload, is the explicit retry: the same
  // identity, so the owner replays instead of running it twice. (Session A: B is now busy.)
  cleanup()
  loseAck = true
  stashSessionDraft('stored-A', 'retry me', [])
  seed({}, null)
  act(() => navigate('A'))
  act(() => handles.submit.submitDraft())
  await waitFor(() => expect(ids()).toHaveLength(3))
  await waitFor(() => expect(editorText()).toBe('retry me'))
  flushDraft()
  cleanup()
  seed({}, null)
  act(() => navigate('A'))
  await waitFor(() => expect(editorText()).toBe('retry me'))
  await act(async () => handles.submit.submitDraft())
  await waitFor(() => expect(ids()).toHaveLength(4))
  expect(ids()[3]).toBe(ids()[2])
})

it('keeps one execution per unchanged draft and never revives a verified hold under storage faults', async () => {
  let state = 1035
  const random = () => (state = (Math.imul(state, 1664525) + 1013904223) >>> 0) / 2 ** 32
  const executions = new Set<string>()
  let loseAck = true
  vi.mocked(requestGatewayForProfile).mockImplementation(async (_profile, method, params) => {
    if (method !== 'prompt.submit') { throw new Error(`unexpected ${method}`) }
    const id = String((params as Record<string, unknown>).submission_id)
    executions.add(id)
    if (loseAck) { throw new Error('connection closed') }
    return { admission_id: id, status: 'terminal' }
  })
  stashSessionDraft('stored-B', 'continue', [])
  seed()
  const storage = window.localStorage
  const read = storage.getItem.bind(storage)
  const write = storage.setItem.bind(storage)
  const enumerate = storage.key.bind(storage)
  const keyAt = vi.spyOn(pageStorage(), 'key').mockImplementation(index => {
    if (random() < 0.2) { throw new DOMException('blocked', 'SecurityError') }
    return enumerate(index)
  })
  const denied = new DOMException('blocked', 'SecurityError')
  const full = new DOMException('full', 'QuotaExceededError')
  const get = vi.spyOn(pageStorage(), 'getItem').mockImplementation(key => {
    if (/Submissions|draft-retry|composer-outbox/.test(key) && random() < 0.5) { throw denied }
    return read(key)
  })
  const set = vi.spyOn(pageStorage(), 'setItem').mockImplementation((key, value) => {
    if (key.includes('draft-retry') || random() < 0.5) { throw full }
    write(key, value)
  })
  try {
    for (let turn = 0; turn < 8; turn++) {
      loseAck = turn !== 7
      await act(async () => handles.submit.submitDraft())
      await waitFor(() => expect(requestGatewayForProfile).toHaveBeenCalledTimes(turn + 1))
      expect(executions.size).toBe(1)
      if (!loseAck) { break }
      await waitFor(() => expect(editorText()).toBe('continue'))
      for (let hops = 1 + Math.floor(random() * 3); hops > 0; hops--) {
        await act(async () => { navigate('A') })
        await act(async () => { navigate('B') })
      }
      const chat = `receipt-${turn}`
      const held = { admission_id: 'u', user: 'message', status: 'unknown',
        detached_hold: { first_detected_at: 100, check_deadline_at: 130, remaining_s: 0 } }
      const fence = (sequence: number) => ({ epoch: 'e', sequence })
      reconcilePendingSubmissions(chat, [held], fence(3))
      expect(getQueuedPrompts(chat)).toHaveLength(1)
      reconcilePendingSubmissions(chat, [{ admission_id: 'u', status: 'started' }], fence(4))
      for (let replay = 1 + Math.floor(random() * 4); replay > 0; replay--) {
        reconcilePendingSubmissions(chat, [held], fence(3))
        expect(getQueuedPrompts(chat)).toEqual([])
      }
    }
  } finally {
    get.mockRestore()
    set.mockRestore()
    keyAt.mockRestore()
  }
})

it('surfaces a visible failure when a first send cannot resume its session (#138047)', async () => {
  // The reported vanish: a first prompt clears the composer, no session row
  // appears, no turn runs, and nothing tells the user it failed — so they walk
  // away assuming it was sent. The live defect is a resume that THROWS inside
  // the submit pipeline: abortForSessionSwitch drops the optimistic bubble and
  // returns false, the composer restores the draft, but no failure is shown.
  stashSessionDraft('stored-A', 'my first question', [])
  $newChatRoute.set({ connectionId: 'connection-resume-throws', profile: 'default' })

  // Route names a durable conversation whose binding is incomplete, so the
  // pipeline runs the full resume path — exactly the reporter's window
  // (local backend ECONNREFUSED, remote gateway ticket refresh timed out).
  route = 'stored-A'
  setSelectedStoredSessionId('stored-A')
  setActiveSessionId(null)

  const resumeStoredSession = vi.fn(async () => {
    throw new Error('connect ECONNREFUSED 127.0.0.1:64921')
  })

  setSessions([
    {
      id: 'stored-A',
      profile: 'default',
      source: 'desktop',
      message_count: 1,
      ended_at: null,
      input_tokens: 0,
      output_tokens: 0,
      is_active: true,
      last_active: 1,
      started_at: 1,
      model: null,
      preview: null,
      title: null,
      tool_call_count: 0
    }
  ])

  const rendered = render(
    <Suspense fallback={<div>Pending navigation</div>}>
      <Harness resumeStoredSession={resumeStoredSession} />
    </Suspense>
  )

  act(() => {
    handles.cache.ensureSessionState('rt-A', 'stored-A')
  })

  await act(async () => {
    handles.submit.submitDraft()
  })

  // The words must survive.
  expect(editorText()).toBe('my first question')

  // The reporter's expected contract: "show a visible failure or retry state."
  // On main the draft comes back with zero feedback — the prompt just sits in
  // the composer looking like an ordinary edit. A failure MUST be announced.
  expect(notifyMock).toHaveBeenCalled()
  const failure = notifyMock.mock.calls.some(([input]) => input?.kind === 'error')
  expect(failure).toBe(true)

  rendered.unmount()
})
