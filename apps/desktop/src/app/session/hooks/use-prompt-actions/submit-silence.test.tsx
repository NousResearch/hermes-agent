import { afterEach, expect, it, vi } from 'vitest'

import { rehydrateLiveSessionStatuses, resetLiveRuntimeTracking } from '@/app/contrib/hooks/use-background-sync'
import type { ClientSessionState } from '@/app/types'
import {
  $workingSessionIds,
  clearAllSessionStates,
  LIVE_TURN_EVENT_SILENCE_MS,
  noteSessionEvent,
  publishSessionState,
  setLiveTurnBackend
} from '@/store/session-states'
import { retainVoiceStreamPaint } from '@/store/voice-stream-paint'

import { actRender, Harness, type HarnessHandle, RUNTIME_SESSION_ID } from './index-test-utils'

const sid = RUNTIME_SESSION_ID
const key = 'existing-chat'
const setActiveWork = vi.fn()
const desktop = window as unknown as { hermesDesktop: Window['hermesDesktop'] }
const original = desktop.hermesDesktop

afterEach(() => {
  clearAllSessionStates()
  resetLiveRuntimeTracking()
  vi.useRealTimers()
  desktop.hermesDesktop = original
})

it.each([
  { surface: 'voice-live', heartbeat: false },
  { surface: 'text', heartbeat: false },
  { surface: 'voice-live', heartbeat: true }
])('recovers a $surface submission missing its turn frames (heartbeat $heartbeat)', async ({ surface, heartbeat }) => {
  vi.useFakeTimers()
  desktop.hermesDesktop = { ...original, setActiveWork, notify: vi.fn(async () => true) }
  await import('@/store/active-work')
  const release = surface === 'voice-live' ? retainVoiceStreamPaint() : () => {}
  const snapshot = (status: 'working' | 'idle') => ({ sessions: [{ id: sid, session_key: key, status }] })
  let status: 'working' | 'idle' = 'working'
  let receipt = surface === 'voice-live' ? 'queued' : 'started'
  const request = vi.fn(async (method: string) =>
    method === 'prompt.receipt' ? { admission_id: 'accepted', status: receipt } : snapshot(status)
  )
  const unregister = setLiveTurnBackend({ request: request as never })
  const requestGateway = vi.fn(
    async (_method: string, params?: Record<string, unknown>) =>
      ({ admission_id: 'accepted', submission_id: params?.submission_id, session_id: sid, status: receipt }) as never
  )
  let handle: HarnessHandle | null = null

  try {
    await actRender(
      <Harness
        onReady={h => (handle = h)}
        onUpdateState={(id, _, state) =>
          publishSessionState(id, { ...state, storedSessionId: key } as ClientSessionState)
        }
        rawAdmissionReceipts
        refreshSessions={async () => undefined}
        requestGateway={requestGateway}
        seedMessages={[{ id: 'earlier', role: 'assistant', parts: [{ type: 'text', text: 'previous reply' }] }]}
        storedSessionId={key}
      />
    )

    expect(
      await handle!.submitText('check progress', surface === 'voice-live' ? { surface, voiceContext: 'spoken' } : {})
    ).toBe(true)
    expect($workingSessionIds.get()).toContain(key)
    release()
    expect(setActiveWork).toHaveBeenLastCalledWith({ count: 1, titles: [] })

    // The window is hidden. No list poll and no stream frame arrives.
    await vi.advanceTimersByTimeAsync(LIVE_TURN_EVENT_SILENCE_MS)
    expect($workingSessionIds.get()).toContain(key)
    status = 'idle'
    rehydrateLiveSessionStatuses(snapshot(status))
    if (heartbeat) {
      noteSessionEvent(sid) // A heartbeat does not prove that the queued request started.
    }

    await vi.advanceTimersByTimeAsync(LIVE_TURN_EVENT_SILENCE_MS)
    expect($workingSessionIds.get()).toContain(key)
    receipt = 'terminal'
    await vi.advanceTimersByTimeAsync(LIVE_TURN_EVENT_SILENCE_MS)
    expect($workingSessionIds.get()).not.toContain(key)
    expect(setActiveWork).toHaveBeenLastCalledWith({ count: 0, titles: [] })
    expect(request).toHaveBeenCalledWith(
      'prompt.receipt',
      { session_id: sid, admission_id: 'accepted' },
      expect.any(Number)
    )
  } finally {
    unregister()
  }
})
