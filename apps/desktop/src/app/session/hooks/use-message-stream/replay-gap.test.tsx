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
import {
  $tileHistoryGaps,
  recoverTileSnapshot,
  TILE_SNAPSHOT_RETRY_DELAYS_MS,
  visibleTileHistoryGap
} from '@/store/tile-history-gap'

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

  it('lets a manual reload replace the pending automatic retry instead of starting a second schedule', async () => {
    vi.useFakeTimers()

    try {
      const owner = { connectionId: 'machine-a', mode: 'remote' as const, profile: 'p', targetProfile: 'p' }
      const readTimes: number[] = []
      const start = Date.now()

      const resumeTile = vi.fn(async () => {
        readTimes.push(Date.now() - start)

        throw new Error('snapshot unavailable')
      })

      const tile = { ownerRoute: owner, runtimeId: 'runtime-tile', storedSessionId: 'stored-tile' }

      $sessionTiles.set([tile] as never)
      setSessionTileDelegate({ ...inertDelegate(), resumeTile } as never)

      const stream = renderMessageStream('runtime-other', {
        states: new Map([['runtime-tile', createClientSessionState('stored-tile')]])
      })

      await act(async () => {
        stream.handleEvent(replayGap('runtime-tile', owner))
        await vi.advanceTimersByTimeAsync(1_000)
        // The notice's Reload history button.
        await recoverTileSnapshot($sessionTiles.get()[0]!)
        await vi.advanceTimersByTimeAsync(30_000)
      })

      // One schedule, restarted by the manual read: 0, 1 (manual), 1+2, 3+10.
      expect(readTimes).toEqual([0, 1_000, 3_000, 13_000])
    } finally {
      vi.useRealTimers()
    }
  })

  it('gives a matching-id tile on another machine its own recovery while the old machine read is still pending', async () => {
    const machineA = { connectionId: 'machine-a', mode: 'remote' as const, profile: 'p', targetProfile: 'p' }
    const machineB = { connectionId: 'machine-b', mode: 'remote' as const, profile: 'p', targetProfile: 'p' }
    let rejectA: (error: Error) => void = () => undefined
    let readsB = 0
    const outcomesB = [false, true]

    const resumeTile = vi.fn(() => {
      const owner = $sessionTiles.get()[0]?.ownerRoute as { connectionId: string } | undefined

      if (owner?.connectionId === 'machine-a') {
        return new Promise<string>((_resolve, reject) => {
          rejectA = reject
        })
      }

      const ok = outcomesB[readsB++]

      return ok ? Promise.resolve('runtime-tile') : Promise.reject(new Error('snapshot unavailable'))
    })

    const delegate = { ...inertDelegate(), resumeTile }
    const tileB = { ownerRoute: machineB, runtimeId: 'runtime-tile', storedSessionId: 'stored-tile' }

    $sessionTiles.set([{ ownerRoute: machineA, runtimeId: 'runtime-tile', storedSessionId: 'stored-tile' }] as never)
    setSessionTileDelegate(delegate as never)

    const stream = renderMessageStream('runtime-other', {
      states: new Map([['runtime-tile', createClientSessionState('stored-tile')]])
    })

    act(() => stream.handleEvent(replayGap('runtime-tile', machineA)))
    await waitFor(() => expect(resumeTile).toHaveBeenCalledTimes(1))

    $sessionTiles.set([tileB] as never)
    act(() => stream.handleEvent(replayGap('runtime-tile', machineB)))

    await waitFor(() => expect(readsB).toBe(1))
    await waitFor(() => expect(visibleTileHistoryGap(tileB, $tileHistoryGaps.get())).not.toBeNull())

    // Machine A's stale read finally fails: it must not touch B's record.
    await act(async () => {
      rejectA(new Error('late failure'))
      await Promise.resolve()
    })
    expect(visibleTileHistoryGap(tileB, $tileHistoryGaps.get())).toMatchObject({ retrying: false })

    await act(async () => {
      await recoverTileSnapshot(tileB as never)
    })

    expect(readsB).toBe(2)
    expect(visibleTileHistoryGap(tileB, $tileHistoryGaps.get())).toBeNull()
    expect(delegate.submitToSession).not.toHaveBeenCalled()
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
