// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { transcriptRestScope } from '@/app/session/hooks/use-session-actions/provisional-transcript'
import type { SessionInfo } from '@/hermes'
import { $changeEventsAvailable, $sessionsChangeTick, notifySessionsChanged, resetLiveSync } from '@/store/live-sync'
import { $activeGatewayProfile, setShowAllProfiles } from '@/store/profile'
import { $selectedStoredSessionId, $sessions, setSessions } from '@/store/session'
import { $sessionTiles } from '@/store/session-states'
import { $shellChoice } from '@/store/shell-variant'
import { clearTranscriptTails, loadTranscriptTail } from '@/store/transcript-tail-cache'

const mockState = vi.hoisted(() => ({
  getLatestSessionMessages: vi.fn(),
  getSession: vi.fn()
}))

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getLatestSessionMessages: (...args: unknown[]) => mockState.getLatestSessionMessages(...args),
  getSession: (...args: unknown[]) => mockState.getSession(...args)
}))

vi.mock('@/store/gateway-shared-route', () => ({ sharedPrimaryRoute: () => Promise.resolve(false) }))

vi.mock('@/store/projects', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  refreshProjects: () => Promise.resolve(),
  refreshProjectTree: () => Promise.resolve()
}))

import { resetLiveRuntimeTracking, useBackgroundSync } from './use-background-sync'

const noop = () => undefined
const nowSeconds = () => Date.now() / 1000

function session(id: string, overrides: Partial<SessionInfo> = {}): SessionInfo {
  return {
    ended_at: null,
    id,
    input_tokens: 0,
    is_active: false,
    last_active: 1000,
    message_count: 2,
    model: 'm',
    output_tokens: 0,
    preview: '',
    profile: 'default',
    source: 'desktop',
    started_at: 1000,
    title: id,
    tool_call_count: 0,
    ...overrides
  }
}

function cachedText(id: string): string | undefined {
  const row = $sessions.get().find(entry => entry.id === id)
  const part = loadTranscriptTail(id, transcriptRestScope(undefined, row, ''))?.at(-1)?.parts[0]

  return part && 'text' in part ? part.text : undefined
}

async function settle(): Promise<void> {
  await act(async () => {
    for (let index = 0; index < 30; index += 1) {
      await Promise.resolve()
    }
  })
}

function mountSync(refreshSessions = vi.fn().mockResolvedValue(undefined)) {
  return renderHook(() =>
    useBackgroundSync({
      activeConnectionId: 'local',
      activeGatewayProfile: 'default',
      activeIsMessaging: false,
      activeSessionId: 'rt-open',
      activeStoredSessionId: 'open',
      freshDraftReady: false,
      gatewayState: 'open',
      refreshActiveTranscript: noop,
      refreshCronJobs: noop,
      refreshCurrentModel: noop,
      refreshHermesConfig: noop,
      refreshMessagingSessions: noop,
      refreshSessions,
      requestGateway: vi.fn().mockResolvedValue({ sessions: [] }),
      updateSessionState: vi.fn()
    })
  )
}

const passiveReadIds = () =>
  mockState.getLatestSessionMessages.mock.calls
    .filter(([, , options]) => (options as { passive?: boolean } | undefined)?.passive)
    .map(([id]) => id)

describe('background transcript-tail warm driven by sessions.changed (#165760)', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    localStorage.clear()
    clearTranscriptTails()
    resetLiveSync()
    resetLiveRuntimeTracking()
    $sessionsChangeTick.set(0)
    $changeEventsAvailable.set(true)
    $activeGatewayProfile.set('default')
    setShowAllProfiles(false)
    $shellChoice.set(false)
    $sessionTiles.set([])
    $selectedStoredSessionId.set('open')
    setSessions([session('open'), session('changed'), session('quiet')])
    mockState.getSession.mockReset()
    mockState.getLatestSessionMessages.mockReset()
    mockState.getLatestSessionMessages.mockImplementation(async (id: string) => ({
      messages: [{ content: `latest of ${id}`, role: 'assistant' }],
      session_id: id
    }))
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
  })

  it('warms the recent rows, never the open chat, once the gateway is open', async () => {
    const { unmount } = mountSync()
    await settle()

    expect(cachedText('changed')).toBe('latest of changed')
    expect(cachedText('quiet')).toBe('latest of quiet')
    expect(passiveReadIds()).not.toContain('open')

    unmount()
  })

  it('re-reads only the row a scoped notice names, after its row is patched', async () => {
    const { unmount } = mountSync()
    await settle()
    mockState.getLatestSessionMessages.mockClear()
    mockState.getSession.mockResolvedValue(session('changed', { last_active: nowSeconds() + 60 }))

    act(() => {
      vi.advanceTimersByTime(10_100)
      notifySessionsChanged(
        {
          broadcast_id: 'delta-1',
          changes: [{ profile: 'default', seq: 1, session_ids: ['changed'], tree_changed: false }],
          profiles: ['default']
        },
        { connectionId: 'local', replayEpoch: 'ep-1' }
      )
    })
    await settle()

    expect(passiveReadIds()).toEqual(['changed'])

    unmount()
  })

  it('re-warms the recent rows after a legacy empty notice refreshes the list', async () => {
    const refreshSessions = vi.fn(async () => {
      setSessions($sessions.get().map(row => ({ ...row, last_active: nowSeconds() + 60 })))
    })
    const { unmount } = mountSync(refreshSessions)
    await settle()
    mockState.getLatestSessionMessages.mockClear()

    act(() => {
      vi.advanceTimersByTime(10_100)
      notifySessionsChanged({})
    })
    await settle()

    expect(passiveReadIds().sort()).toEqual(['changed', 'quiet'])

    unmount()
  })
})
