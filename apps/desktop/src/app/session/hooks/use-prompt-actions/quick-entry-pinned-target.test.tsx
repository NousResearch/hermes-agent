import { cleanup } from '@testing-library/react'
import { act, createElement } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { quickEntryCurrentRecipient, useQuickEntryBridge } from '@/app/contrib/hooks/use-quick-entry-bridge'
import { $newChatRoute } from '@/store/profile'
import type * as QuickEntryModule from '@/store/quick-entry'
import { $activeSessionId, $connection, $selectedStoredSessionId, $sessions } from '@/store/session'

import { actRender, Harness, type HarnessHandle } from './index-test-utils'
import { clearStoredJournal } from './prepared-submissions-test-utils'
import { clearSingleFlightSessionResumeState } from './single-flight-resume'

// Quick Entry's files ride the REAL prompt pipeline here: the bridge's recipient check reads the
// selection, while Send lets the durable route replace a stale selection after a reconnect.
const handler = vi.hoisted(() => ({
  current: null as
    | ((payload: QuickEntryModule.QuickEntrySubmitPayload & { correlationId: string }) => Promise<void>)
    | null
}))

vi.mock('@/store/quick-entry', async importOriginal => {
  const actual = await importOriginal<typeof QuickEntryModule>()

  return {
    ...actual,
    setQuickEntrySubmitHandler(fn: Parameters<typeof actual.setQuickEntrySubmitHandler>[0]) {
      handler.current = fn as never
      actual.setQuickEntrySubmitHandler(fn)
    }
  }
})

vi.mock('@/hermes', () => ({
  getLatestSessionMessages: vi.fn(async () => ({ messages: [], session_id: 'session' })),
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  getSession: vi.fn(),
  PROMPT_SUBMIT_REQUEST_TIMEOUT_MS: 1_800_000,
  setApiRequestProfile: vi.fn(),
  transcribeAudio: vi.fn()
}))

// The chats' owner rows route Send through the owner gateway; record it like the ambient one.
const ownerGateway = vi.hoisted(() => ({
  current: null as null | ((method: string, params?: Record<string, unknown>) => unknown)
}))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  requestGatewayForAgent: vi.fn(
    async (_connection: unknown, _profile: unknown, method: string, params?: Record<string, unknown>) =>
      ownerGateway.current?.(method, params)
  )
}))

const FILES = [{ label: 'report.pdf', path: '/home/u/report.pdf' }]
const row = (id: string) => ({ connection_id: 'local', id, profile: 'default' }) as never

function Bridge({ submitText }: { submitText: HarnessHandle['submitTextRaw'] }) {
  useQuickEntryBridge({ submitText, submitTextToNewSession: async () => ({ runtimeSessionId: 'x', sessionId: 'x' }) })

  return null
}

async function renderQuickEntry(props: {
  active: null | string
  routed: null | string
  selected: null | string
  createBackendSessionForSend?: () => Promise<null | string>
}) {
  const calls: { method: string; params?: Record<string, unknown> }[] = []

  const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
    calls.push({ method, params })

    if (method === 'file.attach') {
      return { attached: true, path: params?.path, ref_text: '@file:report.pdf' } as never
    }

    return (method === 'prompt.submit' ? { admission_id: params?.submission_id, status: 'started' } : {}) as never
  })

  ownerGateway.current = requestGateway

  const runtimes = new Map([
    ['stored-a', 'rt-a'],
    ['stored-b', 'rt-b']
  ])
  let handle: HarnessHandle | null = null
  const activeSessionIdRef = { current: props.active }
  const selectedStoredSessionIdRef = { current: props.selected }

  // A working resume, so a re-homed send really would deliver into the routed chat.
  const resumeStoredSession = vi.fn(async (id: string) => {
    selectedStoredSessionIdRef.current = id
    activeSessionIdRef.current = runtimes.get(id) ?? null
  })
  const create = props.createBackendSessionForSend

  await actRender(
    <Harness
      activeSessionId={props.active}
      activeSessionIdRef={activeSessionIdRef}
      // Like the real create: the minted runtime becomes the active one before it returns.
      createBackendSessionForSend={
        create &&
        (async () => {
          activeSessionIdRef.current = await create()

          return activeSessionIdRef.current
        })
      }
      getRoutedStoredSessionId={() => props.routed}
      getRuntimeIdForStoredSession={id => runtimes.get(id) ?? null}
      onReady={h => (handle = h)}
      refreshSessions={async () => undefined}
      requestGateway={requestGateway}
      resumeStoredSession={resumeStoredSession}
      runtimeIdByStoredSessionIdRef={{ current: runtimes }}
      selectedStoredSessionIdRef={selectedStoredSessionIdRef}
      storedSessionId={props.selected}
    />
  )
  await actRender(createElement(Bridge, { submitText: handle!.submitTextRaw }))

  const ackSubmit = vi.fn()
  window.hermesDesktop = { quickEntry: { ackSubmit, pushState: vi.fn() } } as unknown as typeof window.hermesDesktop

  const send = async () => {
    const recipient = quickEntryCurrentRecipient()
    expect(recipient).not.toBeNull()
    await act(async () => {
      await handler.current!({
        correlationId: 'qe',
        files: FILES,
        recipient: recipient!,
        target: 'current',
        text: 'summarize'
      })
    })

    return ackSubmit.mock.calls.at(-1)?.[1]
  }

  return { calls, resumeStoredSession, send }
}

describe('Quick Entry files through the real submit path', () => {
  beforeEach(() => {
    clearSingleFlightSessionResumeState()
    clearStoredJournal()
    window.localStorage.removeItem('hermes.desktop.composerQueue.v1')
    $connection.set({ mode: 'local' } as never)
    $sessions.set([row('stored-a'), row('stored-b')])
  })

  afterEach(() => {
    cleanup()
    $selectedStoredSessionId.set(null)
    $activeSessionId.set(null)
    $newChatRoute.set(null)
    $sessions.set([])
    $connection.set(null)
    Reflect.deleteProperty(window, 'hermesDesktop')
    vi.restoreAllMocks()
  })

  it('refuses files pinned to a stale chat the durable route would replace, before anything leaves', async () => {
    // Reconnect left the selection on A while the durable route already names B.
    $selectedStoredSessionId.set('stored-a')
    const { calls, resumeStoredSession, send } = await renderQuickEntry({
      active: 'rt-a',
      routed: 'stored-b',
      selected: 'stored-a'
    })

    expect(await send()).toMatchObject({ code: 'target-changed', ok: false, retryable: true })
    expect(resumeStoredSession).not.toHaveBeenCalled()
    expect(calls).toEqual([])
  })

  it('sends pinned files when the route and the selection agree, and from a fresh draft', async () => {
    $selectedStoredSessionId.set('stored-a')
    const same = await renderQuickEntry({ active: 'rt-a', routed: 'stored-a', selected: 'stored-a' })

    expect(await same.send()).toMatchObject({ ok: true, runtimeSessionId: 'rt-a' })
    expect(same.calls.find(call => call.method === 'prompt.submit')?.params?.session_id).toBe('rt-a')
    cleanup()

    $selectedStoredSessionId.set(null)
    $newChatRoute.set({ connectionId: 'local', profile: 'default' })
    const createBackendSessionForSend = vi.fn(async () => 'rt-new')
    const draft = await renderQuickEntry({ active: null, createBackendSessionForSend, routed: null, selected: null })

    expect(await draft.send()).toMatchObject({ ok: true })
    expect(createBackendSessionForSend).toHaveBeenCalledTimes(1)
    expect(draft.calls.find(call => call.method === 'prompt.submit')?.params?.session_id).toBe('rt-new')
  })
})
