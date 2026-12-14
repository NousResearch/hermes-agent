import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'
import { clearSessionDraft, stashSessionDraft, takeSessionDraft } from '@/store/composer'
import {
  $sessionResumeRequest,
  _resetSessionOwnerHintsForTests,
  setSessionOwnerHint,
  setSessions
} from '@/store/session'
import {
  $sessionTiles,
  sessionTileDelegate,
  setSessionTileDelegate
} from '@/store/session-states'
import { $tileHistoryGaps, TILE_SNAPSHOT_RETRY_DELAYS_MS, visibleTileHistoryGap } from '@/store/tile-history-gap'

import { renderMessageStream } from './test-harness'

const replayGap = (
  sessionId: string,
  owner: { connectionId?: string; profile?: string }
): GatewayEvent => ({
  ...owner,
  payload: { latest_seq: 41, replay_epoch: 'epoch-next' },
  session_id: sessionId,
  type: 'session.replay_gap'
}) as GatewayEvent

const inertDelegate = () => ({
  archiveSession: vi.fn(async () => undefined),
  branchSession: vi.fn(async () => undefined),
  deleteSession: vi.fn(async () => undefined),
  executeSlash: vi.fn(async () => undefined),
  interruptSession: vi.fn(async () => undefined),
  resumeTile: vi.fn(async () => 'runtime-unused'),
  submitToSession: vi.fn(async () => undefined),
  updateSession: vi.fn(state => state)
})

describe('session.replay_gap recovery', () => {
  beforeEach(() => {
    $sessionResumeRequest.set(null)
    $sessionTiles.set([])
    $tileHistoryGaps.set(new Map())
    setSessions([])
    _resetSessionOwnerHintsForTests()
    setSessionTileDelegate(inertDelegate() as never)
  })

  afterEach(() => {
    cleanup()
    clearSessionDraft('stored-active')
    clearSessionDraft('stored-tile')
    $sessionResumeRequest.set(null)
    $sessionTiles.set([])
    setSessions([])
    _resetSessionOwnerHintsForTests()
  })

  it('requests an authoritative resume for the affected active route without losing owner scope or its draft', () => {
    const ownerRoute = {
      connectionId: 'remote-a',
      mode: 'remote' as const,
      profile: 'desktop-profile',
      targetProfile: 'backend-profile'
    }

    const state = createClientSessionState('stored-active')

    setSessionOwnerHint('stored-active', ownerRoute)
    stashSessionDraft('stored-active', 'keep typing', [])

    const stream = renderMessageStream('runtime-active', {
      states: new Map([['runtime-active', state]])
    })

    act(() => stream.handleEvent(replayGap('runtime-active', ownerRoute)))

    expect($sessionResumeRequest.get()).toMatchObject({
      authoritativeSnapshot: true,
      ownerRoute,
      sessionId: 'stored-active'
    })
    expect(takeSessionDraft('stored-active').text).toBe('keep typing')
  })

  it('re-resumes the affected mounted tile for a gateway snapshot while retaining its owner and draft', async () => {
    const ownerRoute = {
      connectionId: 'remote-b',
      mode: 'remote' as const,
      profile: 'tile-profile',
      targetProfile: 'backend-tile-profile'
    }

    const resumeTile = vi.fn(async () => 'runtime-tile')
    const delegate = { ...inertDelegate(), resumeTile }
    const state = createClientSessionState('stored-tile')

    state.messages = [{
      id: 'pending-user',
      parts: [{ type: 'text', text: 'local pending prompt' }],
      pending: true,
      role: 'user'
    }]
    $sessionTiles.set([{ ownerRoute, runtimeId: 'runtime-tile', storedSessionId: 'stored-tile' }] as never)
    setSessionTileDelegate(delegate as never)
    stashSessionDraft('stored-tile', 'unsent tile draft', [])

    const stream = renderMessageStream('runtime-other', {
      states: new Map([['runtime-tile', state]])
    })

    act(() => stream.handleEvent(replayGap('runtime-tile', ownerRoute)))

    await waitFor(() =>
      expect(resumeTile).toHaveBeenCalledWith('stored-tile', { authoritativeSnapshot: true })
    )
    expect($sessionTiles.get()[0]?.ownerRoute).toEqual(ownerRoute)
    expect(takeSessionDraft('stored-tile').text).toBe('unsent tile draft')
    expect(sessionTileDelegate()).toBe(delegate)
  })

  it('marks only the tile whose snapshot failed, never resubmits, and clears once a snapshot retry lands', async () => {
    vi.useFakeTimers()

    try {
      const machineA = { connectionId: 'machine-a', mode: 'remote' as const, profile: 'p', targetProfile: 'p' }
      const machineB = { connectionId: 'machine-b', mode: 'remote' as const, profile: 'p', targetProfile: 'p' }
      let snapshotReads = 0

      const resumeTile = vi.fn(async () => {
        snapshotReads += 1

        if (snapshotReads === 1) {
          throw new Error('snapshot unavailable')
        }

        return 'runtime-tile'
      })

      const delegate = { ...inertDelegate(), resumeTile }
      const brokenTile = { ownerRoute: machineA, runtimeId: 'runtime-tile', storedSessionId: 'stored-tile' }
      const healthyTile = { ownerRoute: machineA, runtimeId: 'runtime-calm', storedSessionId: 'stored-calm' }

      $sessionTiles.set([brokenTile, healthyTile] as never)
      setSessionTileDelegate(delegate as never)

      const stream = renderMessageStream('runtime-other', {
        states: new Map([
          ['runtime-tile', createClientSessionState('stored-tile')],
          ['runtime-calm', createClientSessionState('stored-calm')]
        ])
      })

      await act(async () => {
        stream.handleEvent(replayGap('runtime-tile', machineA))
        await vi.advanceTimersByTimeAsync(0)
      })

      const gaps = $tileHistoryGaps.get()

      expect(visibleTileHistoryGap(brokenTile, gaps)).toMatchObject({ retrying: false, runtimeId: 'runtime-tile' })
      expect(visibleTileHistoryGap(healthyTile, gaps)).toBeNull()
      // The same stored + runtime ids on another machine are a different tile generation.
      expect(visibleTileHistoryGap({ ...brokenTile, ownerRoute: machineB }, gaps)).toBeNull()

      await act(async () => {
        await vi.advanceTimersByTimeAsync(TILE_SNAPSHOT_RETRY_DELAYS_MS[0]!)
      })

      expect(visibleTileHistoryGap(brokenTile, $tileHistoryGaps.get())).toBeNull()
      expect(resumeTile).toHaveBeenCalledTimes(2)
      expect(resumeTile).toHaveBeenNthCalledWith(2, 'stored-tile', { authoritativeSnapshot: true })
      expect(delegate.submitToSession).not.toHaveBeenCalled()
    } finally {
      vi.useRealTimers()
    }
  })

  it('drops the marker when the tile moves to another machine with matching ids', async () => {
    const machineA = { connectionId: 'machine-a', mode: 'remote' as const, profile: 'p', targetProfile: 'p' }
    const machineB = { connectionId: 'machine-b', mode: 'remote' as const, profile: 'p', targetProfile: 'p' }
    const resumeTile = vi.fn(async () => {
      throw new Error('snapshot unavailable')
    })

    $sessionTiles.set([{ ownerRoute: machineA, runtimeId: 'runtime-tile', storedSessionId: 'stored-tile' }] as never)
    setSessionTileDelegate({ ...inertDelegate(), resumeTile } as never)

    const stream = renderMessageStream('runtime-other', {
      states: new Map([['runtime-tile', createClientSessionState('stored-tile')]])
    })

    act(() => stream.handleEvent(replayGap('runtime-tile', machineA)))
    await waitFor(() => expect($tileHistoryGaps.get().has('stored-tile')).toBe(true))

    $sessionTiles.set([{ ownerRoute: machineB, runtimeId: 'runtime-tile', storedSessionId: 'stored-tile' }] as never)

    expect($tileHistoryGaps.get().has('stored-tile')).toBe(false)
  })
})
