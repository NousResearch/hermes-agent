import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $queuedPromptsBySession } from '@/store/composer-queue'
import { $busy, $connection } from '@/store/session'

import { actRender, Harness, type HarnessHandle, RUNTIME_SESSION_ID } from './index-test-utils'

vi.mock('@/hermes', () => ({
  attachRequestTimeoutMs: (chars: number) => Math.min(300_000, Math.max(30_000, Math.ceil(chars / 30_000) * 1_000 + 15_000)),
  getLatestSessionMessages: vi.fn(async () => ({ messages: [], session_id: 'session' })),
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  getSession: vi.fn(),
  PROMPT_SUBMIT_REQUEST_TIMEOUT_MS: 1_800_000,
  setApiRequestProfile: vi.fn(),
  transcribeAudio: vi.fn()
}))

beforeEach(() => {
  window.localStorage.removeItem('hermes.desktop.composerQueue.v1')
})

afterEach(() => {
  $queuedPromptsBySession.set({})
  $connection.set(null)
})

// reconnect-turn-state.spec.ts (gateway SIGKILL): the owner FIFO paused on a lost turn holds a
// follow-up until Discard, so arming it as a turn start left Stop on screen with no turn running.
it('a send behind a lost turn is a queue admission and never arms busy', async () => {
  $busy.set(false)
  $connection.set({ wsUrl: 'ws://localhost/api/ws?native_dial=unminted', mode: 'local' } as never)
  $queuedPromptsBySession.set({
    [RUNTIME_SESSION_ID]: [{ attachments: [], id: 'lost-admission', queuedAt: 1, serverStatus: 'unknown', text: 'doomed' }]
  })
  const requestGateway = vi.fn(async () => ({}) as never)

  let handle: HarnessHandle | null = null
  await actRender(
    <Harness
      onReady={h => (handle = h)}
      refreshSessions={async () => undefined}
      requestGateway={requestGateway}
      selectedStoredSessionIdRef={{ current: null }}
    />
  )

  await handle!.submitText('follow-up behind the lost turn')

  expect(requestGateway).toHaveBeenCalledWith(
    'prompt.submit',
    expect.objectContaining({ queued: true, text: 'follow-up behind the lost turn' }),
    1_800_000
  )
  expect($busy.get()).toBe(false)
})
