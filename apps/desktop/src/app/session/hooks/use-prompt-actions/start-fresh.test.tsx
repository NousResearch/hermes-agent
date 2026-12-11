import { act, cleanup } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'

import { textPart } from '@/lib/chat-messages'
import { resolveDesktopCommand } from '@/lib/desktop-slash-commands'
import { $connection } from '@/store/session'
import { dropSessionState } from '@/store/session-states'

import { actRender, Harness, type HarnessHandle, RUNTIME_SESSION_ID } from './index-test-utils'

vi.mock('@/hermes', () => ({
  getLatestSessionMessages: vi.fn(async () => ({ messages: [], session_id: 'session' })),
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  getSession: vi.fn(),
  PROMPT_SUBMIT_REQUEST_TIMEOUT_MS: 1_800_000,
  setApiRequestProfile: vi.fn(),
  transcribeAudio: vi.fn()
}))
vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  requestGatewayForAgent: vi.fn()
}))

const receipt = {
  session_id: RUNTIME_SESSION_ID,
  operation: 'reset',
  preserve_place: true,
  revision: 8,
  execution_generation: 4,
  target_session_id: 'new-physical',
  previous_target_session_id: 'old-physical'
}
const marker = { id: 'old', role: 'user' as const, parts: [textPart('OLD_MARKER')], createdAt: 1 }
const rendered = (h: HarnessHandle) =>
  h
    .state()
    .messages.flatMap(m => m.parts.map(p => ('text' in p ? p.text : '')))
    .join('\n')

afterEach(() => {
  cleanup()
  $connection.set(null)
  dropSessionState(RUNTIME_SESSION_ID)
  vi.restoreAllMocks()
})

test('clear-session submits directly, preserves the runtime slot and new stays new', async () => {
  expect(resolveDesktopCommand('/clear-session')?.surface).toEqual({ kind: 'action', action: 'startFresh' })
  expect(resolveDesktopCommand('/new')?.surface).toEqual({ kind: 'action', action: 'new' })
  const request = vi.fn(async (method: string) => (method === 'session.start_fresh' ? receipt : {}))
  let h!: HarnessHandle
  await actRender(
    <Harness
      onReady={v => {
        h = v
      }}
      refreshSessions={async () => undefined}
      requestGateway={request as never}
      seedMessages={[marker]}
    />
  )
  await h.submitText('/clear-session')
  expect(request).toHaveBeenCalledWith('session.start_fresh', { session_id: RUNTIME_SESSION_ID })
  expect(h.activeSessionIdRef.current).toBe(RUNTIME_SESSION_ID)
  expect(rendered(h)).not.toContain('OLD_MARKER')
  expect(rendered(h)).toBe('Started a fresh conversation here.')
})

test('event before RPC receipt cannot wipe a newer turn', async () => {
  let resolve!: (v: unknown) => void
  const request = vi.fn(async (method: string) =>
    method === 'session.start_fresh'
      ? new Promise(r => {
          resolve = r
        })
      : {}
  )
  let h!: HarnessHandle
  await actRender(
    <Harness
      onReady={v => {
        h = v
      }}
      refreshSessions={async () => undefined}
      requestGateway={request as never}
      seedMessages={[marker]}
    />
  )
  let pending!: Promise<boolean>
  await act(async () => {
    pending = h.submitTextRaw('/clear-session')
  })
  await act(async () => {
    h.handleEvent({ type: 'session.updated', session_id: RUNTIME_SESSION_ID, payload: receipt } as never)
  })
  expect(rendered(h)).not.toContain('OLD_MARKER')
  await act(async () => {
    h.handleEvent({
      type: 'message.start',
      session_id: RUNTIME_SESSION_ID,
      payload: { role: 'assistant', message_id: 'new-turn' }
    } as never)
  })
  const state = h.state()
  await act(async () => {
    resolve(receipt)
    await pending
  })
  expect(h.state().messages).toEqual(state.messages)
})

test.each(['session_busy', 'unknown_method', 'invalid_params'])(
  'refusal %s preserves the transcript and slot',
  async reason => {
    const request = vi.fn(async (method: string) => {
      if (method === 'session.start_fresh') {
        throw new Error(reason)
      }
      return {}
    })
    let h!: HarnessHandle
    await actRender(
      <Harness
        onReady={v => {
          h = v
        }}
        refreshSessions={async () => undefined}
        requestGateway={request as never}
        seedMessages={[marker]}
      />
    )
    await h.submitText('/clear-session')
    expect(rendered(h)).toBe('OLD_MARKER')
    expect(h.activeSessionIdRef.current).toBe(RUNTIME_SESSION_ID)
  }
)
test.each([{ target_session_id: '' }, { revision: -1 }])(
  'malformed reset receipt does not clear the view: %j',
  async invalid => {
    const request = vi.fn(async () => ({ ...receipt, ...invalid }))
    let h!: HarnessHandle
    await actRender(
      <Harness
        onReady={v => {
          h = v
        }}
        refreshSessions={async () => undefined}
        requestGateway={request as never}
        seedMessages={[marker]}
      />
    )
    await h.submitText('/clear-session')
    expect(rendered(h)).toBe('OLD_MARKER')
  }
)
