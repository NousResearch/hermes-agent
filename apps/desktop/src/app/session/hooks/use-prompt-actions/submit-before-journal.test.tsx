import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $sessions } from '@/store/session'
import { $sessionStates } from '@/store/session-states'
import { onScrollToBottomRequest } from '@/store/thread-scroll'
import { pageStorage } from '@/test/page-storage'

import { useSubmitPrompt } from './submit'
import type { GatewayRequest } from './utils'

vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  retainGatewayForSessionTurn: vi.fn(async () => () => undefined)
}))

type ClientSessionState = ReturnType<typeof createClientSessionState>

const bridge = window as unknown as { hermesDesktop?: unknown }

beforeEach(() => {
  window.localStorage.clear()
  $sessions.set([])
  $sessionStates.set({})
  $connection.set(null)
  $activeGatewayProfile.set('default')
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  delete bridge.hermesDesktop
})

// Enter in an existing chat: the prompt goes on the wire synchronously, in the Enter task, before
// the crash-recovery journal write is acknowledged by the Electron main process. Any await first
// (that IPC, an empty attachment sync) let the optimistic render React had just queued (80-120 ms on
// a loaded host) run ahead of the socket send on every turn.
it('sends prompt.submit in the Enter task, before the journal write lands, and retires it after', async () => {
  let state: ClientSessionState = createClientSessionState()
  const writes: Array<[string, null | string]> = []
  let landJournalWrite: () => void = () => undefined

  bridge.hermesDesktop = {
    preparedSubmissions: {
      read: vi.fn(async () => '{}'),
      update: vi.fn((key: string, value: null | string) => {
        writes.push([key, value])

        return value === null ? Promise.resolve() : new Promise<void>(resolve => (landJournalWrite = resolve))
      })
    }
  }

  const requestGateway = vi.fn(async (_method: string, params?: Record<string, unknown>) => ({
    session_id: 'runtime-a',
    status: 'started',
    submission_id: params?.submission_id
  })) as unknown as GatewayRequest & ReturnType<typeof vi.fn>

  const deps = {
    activeSessionIdRef: { current: 'runtime-a' as string | null },
    selectedStoredSessionIdRef: { current: 'stored-a' as string | null },
    busyRef: { current: false },
    copy: en.desktop,
    createBackendSessionForSend: vi.fn(async () => null),
    getRoutedStoredSessionId: () => null,
    getRuntimeIdForStoredSession: () => 'runtime-a',
    getRouteToken: () => 'same-route',
    requestGateway,
    runtimeIdByStoredSessionIdRef: { current: new Map([['stored-a', 'runtime-a']]) },
    resumeStoredSession: vi.fn(),
    syncAttachmentsForSubmit: vi.fn(async (sessionId: string) => ({ sessionId, attachments: [] })),
    updateSessionState: vi.fn((_sid: string, updater: (s: ClientSessionState) => ClientSessionState) => {
      state = updater(state)

      return state
    })
  }

  const { result } = renderHook(() => useSubmitPrompt(deps as never))

  // Same task as the Enter: any await before the send hands React's queued render the floor first.
  // A typed composer send: its outbox entry holds the whole payload (see sendSurvivesUnjournaled).
  const sent = result.current('hello there', { composerScope: 'stored-a' })

  const submitted = () => requestGateway.mock.calls.filter(([method]) => method === 'prompt.submit')

  expect(submitted()).toHaveLength(1)

  await act(async () => {
    for (let i = 0; i < 20; i += 1) {
      await Promise.resolve()
    }
  })
  // The write is under way but unacknowledged; the send did not wait for it.
  expect(writes.map(([, value]) => value === null)).toEqual([false])

  await act(async () => {
    landJournalWrite()
    expect(await sent).toBe(true)
  })

  // Written first, retired after: a retirement racing ahead of its write would leave a stale entry.
  expect(writes.map(([, value]) => value === null)).toEqual([false, true])
  expect(writes[0][0]).toBe(writes[1][0])
  expect(state.messages.filter(message => message.role === 'user')).toHaveLength(1)
})

// An existing chat whose journal native update is `update`.
function existingChat(update: (key: string, value: null | string) => Promise<void>, resuming = false) {
  bridge.hermesDesktop = { preparedSubmissions: { read: vi.fn(async () => '{}'), update: vi.fn(update) } }

  const requestGateway = vi.fn(async (_method: string, params?: Record<string, unknown>) => ({
    session_id: 'runtime-a',
    status: 'started',
    submission_id: params?.submission_id
  })) as unknown as GatewayRequest & ReturnType<typeof vi.fn>

  let state: ClientSessionState = createClientSessionState()

  const deps = {
    activeSessionIdRef: { current: 'runtime-a' as string | null },
    selectedStoredSessionIdRef: { current: 'stored-a' as string | null },
    busyRef: { current: false },
    copy: en.desktop,
    createBackendSessionForSend: vi.fn(async () => null),
    getRoutedStoredSessionId: () => null,
    getRuntimeIdForStoredSession: () => 'runtime-a',
    getRouteToken: () => 'same-route',
    requestGateway,
    runtimeIdByStoredSessionIdRef: { current: new Map([['stored-a', 'runtime-a']]) },
    resumeStoredSession: vi.fn(),
    syncAttachmentsForSubmit: vi.fn(async (sessionId: string) => ({ sessionId, attachments: [] })),
    updateSessionState: vi.fn((_sid: string, updater: (s: ClientSessionState) => ClientSessionState) => {
      state = updater(state)

      return state
    })
  }

  if (resuming) {
    deps.activeSessionIdRef.current = null
    deps.resumeStoredSession.mockImplementation(async () => {
      deps.activeSessionIdRef.current = 'runtime-a'
    })
  }
  const { result } = renderHook(() =>
    useSubmitPrompt({
      ...deps,
      getRoutedStoredSessionId: () => (resuming ? 'stored-a' : null)
    } as never)
  )

  return {
    requestGateway,
    send: result.current,
    messages: () => state.messages.length,
    submits: () => requestGateway.mock.calls.filter(([method]) => method === 'prompt.submit')
  }
}

it.each(['visible', 'queued by user', 'resume', 'drain', 'hidden', 'background'])(
  'requests follow only before local insertion: %s',
  async kind => {
    const chat = existingChat(async () => {}, kind === 'resume')
    const seen: unknown[] = []
    const off = ['runtime-a', 'runtime-b', 'surface-a'].map(id =>
      onScrollToBottomRequest(source => seen.push([id, source, chat.messages()]), id)
    )

    try {
      if (kind === 'queued by user') {
        $connection.set({ wsUrl: 'ws://localhost/?native_dial=1' } as never)
        $sessionStates.set({ 'runtime-a': { ...createClientSessionState('runtime-a'), busy: true } })
      }

      await act(async () => {
        await chat.send('follow-up', {
          ...(kind === 'resume' && { composerScrollSurface: 'surface-a' }),
          ...(kind === 'drain' && { fromQueue: true }),
          ...(kind === 'hidden' && { displayKind: 'hidden' as const }),
          ...(kind === 'background' && { sessionId: 'runtime-b', storedSessionId: 'stored-b' })
        })
      })
      expect(chat.submits()).toHaveLength(1)
      if (kind === 'queued by user') {
        expect(chat.submits()[0][1]).toMatchObject({ queued: true })
      }
      const target = kind === 'resume' ? 'surface-a' : 'runtime-a'
      const userSend = ['visible', 'queued by user', 'resume'].includes(kind)
      expect(seen).toEqual(userSend ? [[target, 'submit', 0]] : [])
    } finally {
      off.forEach(unsubscribe => unsubscribe())
    }
  }
)

const settle = () =>
  act(async () => {
    for (let i = 0; i < 30; i += 1) {
      await Promise.resolve()
    }
  })

// A send the composer's outbox cannot rebuild (here an agent note the transcript never shows) has
// no other copy: its prepared entry is written before the send, as it always was, and a disk that
// refuses that write refuses the send instead of letting it out unrecoverable.
it('journals a payload the outbox cannot rebuild before sending it', async () => {
  let land: () => void = () => undefined
  const held = existingChat((_key, value) =>
    value === null ? Promise.resolve() : new Promise(resolve => (land = resolve))
  )

  const sent = held.send('with a note', { submission_id: 'note-send', composerScope: 'stored-a', agentNote: 'ctx' })
  await settle()

  expect(held.submits()).toHaveLength(0)

  await act(async () => {
    land()
    expect(await sent).toBe(true)
  })

  expect(held.submits()).toHaveLength(1)

  const refused = existingChat(async () => {
    throw new Error('ENOSPC')
  })

  await act(async () => {
    expect(await refused.send('with a note', { composerScope: 'stored-a', agentNote: 'ctx' })).toBe(false)
  })

  expect(refused.submits()).toHaveLength(0)
})

// The plain send went out first and the owner accepted it; the disk failing afterwards loses only
// the retry offer (the outbox still holds the words until the outcome). Reporting it as failed
// would invite a second send of an admitted turn.
it('keeps an accepted plain send accepted when the journal write fails after it', async () => {
  const plain = existingChat(async () => {
    throw new Error('ENOSPC')
  })

  let sent: Promise<boolean> = Promise.resolve(false)

  await act(async () => {
    sent = plain.send('plain words', { composerScope: 'stored-a' })
    expect(await sent).toBe(true)
  })

  expect(plain.submits()).toHaveLength(1)
})

it('sends even when browser storage is full and retains the exact payload for an explicit retry', async () => {
  const chat = existingChat(vi.fn())
  delete bridge.hermesDesktop
  vi.spyOn(pageStorage(), 'setItem').mockImplementation(() => {
    throw new DOMException('Storage full', 'QuotaExceededError')
  })

  chat.requestGateway.mockRejectedValueOnce(new Error('connection closed'))
  const options = { submission_id: 'one', composerScope: 'stored-a', agentNote: 'ctx' }
  await act(async () => {
    expect(await chat.send('with a note', options)).toBe(false)
  })
  expect(chat.submits()).toHaveLength(1)

  await act(async () => {
    expect(await chat.send('with a note', { ...options, agentNote: 'changed' })).toBe(true)
  })
  expect(chat.submits()).toHaveLength(2)
  expect(chat.submits()[1]?.[1]).toEqual(chat.submits()[0]?.[1])
})

it('submits a keyed message even when all browser journal reads are denied', async () => {
  const chat = existingChat(vi.fn())
  delete bridge.hermesDesktop
  vi.spyOn(pageStorage(), 'getItem').mockImplementation(() => {
    throw new DOMException('blocked', 'SecurityError')
  })
  await act(async () => {
    await chat.send('message', { submission_id: 'unique', composerScope: 'stored-a' })
  })
  expect(chat.submits()).toHaveLength(1)
})
