// @vitest-environment jsdom
import { renderHook } from '@testing-library/react'
import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { USER_STOP } from '@/api/pending-stops'
import type { ClientSessionState } from '@/app/types'
import { textPart } from '@/lib/chat-messages'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $backgroundStatusBySession, reconcileBackgroundProcesses } from '@/store/composer-status'
import { $gateway } from '@/store/gateway'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $sessionTiles, setSessionTileDelegate } from '@/store/session-states'
import { $subagentsBySession, upsertSubagent } from '@/store/subagents'

import { retireStop } from '../session/hooks/use-prompt-actions/stop-turn'

import { MAIN_COMPOSER_SCOPE } from './composer/scope'
import { useSessionTileActions } from './session-tile-actions'

const RUNTIME = 'rt-tile-stop'
const STORED = 'stored-tile-stop'

// A split-pane tile's Stop is the main chat's Stop (stop-turn.ts): the turn ends, its background
// processes and subagents do not, and a Stop the gateway refused leaves the tile reading running.
describe('session tile Stop', () => {
  const requestGateway = vi.fn()
  const gatewayCalls: string[] = []
  let state: ClientSessionState
  let procSeq = 0
  let procId = ''

  beforeEach(() => {
    procId = `proc_tile_${++procSeq}`
    state = {
      ...createClientSessionState(STORED),
      busy: true,
      streamId: 'a1',
      messages: [
        { id: 'u1', parts: [textPart('run the dev server then keep going')], role: 'user', timestamp: 0 },
        { id: 'a1', parts: [textPart('working')], pending: true, role: 'assistant', timestamp: 1 }
      ]
    } as ClientSessionState
    $sessionTiles.set([{ runtimeId: RUNTIME, storedSessionId: STORED }])
    $gateway.set({
      request: async (method: string) => {
        gatewayCalls.push(method)

        return {} as never
      }
    } as never)
    setSessionTileDelegate({
      updateSession: vi.fn((_runtimeId, updater) => {
        state = updater(state)

        return state
      })
    } as never)
    reconcileBackgroundProcesses(RUNTIME, [{ command: 'npm run dev', session_id: procId, status: 'running' }] as never)
    upsertSubagent(RUNTIME, { goal: 'review', status: 'running', subagent_id: 'bg-review', task_index: 0 })
  })

  afterEach(() => {
    $sessionTiles.set([])
    $backgroundStatusBySession.set({})
    $subagentsBySession.set({})
    $gateway.set(null)
    clearNotifications()
    requestGateway.mockReset()
    gatewayCalls.length = 0
  })

  function renderTile() {
    return renderHook(() =>
      useSessionTileActions({ requestGateway, runtimeId: RUNTIME, scope: MAIN_COMPOSER_SCOPE, storedSessionId: STORED })
    )
  }

  it('ends the turn but leaves its background processes and running subagents alone', async () => {
    requestGateway.mockResolvedValue({})
    const { result } = renderTile()

    await act(async () => {
      await result.current.cancelRun()
    })

    expect(requestGateway).toHaveBeenCalledWith('session.interrupt', { session_id: RUNTIME, [USER_STOP]: true })
    expect(state).toMatchObject({ busy: false, interrupted: true })
    expect(gatewayCalls).not.toContain('process.kill')
    expect(($backgroundStatusBySession.get()[RUNTIME] ?? []).map(row => [row.id, row.state])).toEqual([
      [procId, 'running']
    ])
    expect(($subagentsBySession.get()[RUNTIME] ?? []).map(row => row.id)).toEqual(['bg-review'])
  })

  it("sends Send now's interrupt unmarked, so a reconnect never replays it as the person's Stop", async () => {
    requestGateway.mockResolvedValue({})
    const { result } = renderTile()

    await act(async () => {
      await result.current.cancelRun('advance')
    })

    const params = requestGateway.mock.calls.find(([method]) => method === 'session.interrupt')?.[1] as object

    expect(params).toEqual({ session_id: RUNTIME })
    expect(USER_STOP in params).toBe(false)
  })

  it('reads running again with a Retry when the gateway refuses the Stop', async () => {
    requestGateway.mockRejectedValueOnce(new Error('gateway unreachable'))
    const { result } = renderTile()

    await act(async () => {
      await result.current.cancelRun()
    })

    expect(state).toMatchObject({ busy: true, interrupted: false, streamId: 'a1' })
    expect(state.messages.at(-1)).toMatchObject({ id: 'a1', pending: true })

    const toast = $notifications.get().at(-1)

    expect(toast?.kind).toBe('error')
    expect(toast?.action?.label).toBe('Retry')

    requestGateway.mockResolvedValue({})
    await act(async () => {
      toast?.action?.onClick()
      await Promise.resolve()
    })

    expect(requestGateway).toHaveBeenCalledTimes(2)
    expect(state).toMatchObject({ busy: false, interrupted: true })
  })

  // The tile's Retry, like the main chat's, names the turn it was offered for: once that turn settled
  // (by its completion or a settling snapshot) and the owner started the next one, it stops nothing.
  it.each(['message.complete', 'settling snapshot'])(
    'a Retry offered for a turn that settled (%s) leaves the next turn running',
    async edge => {
      state = { ...state, turnStartedAt: 7 }
      requestGateway.mockRejectedValueOnce(new Error('gateway unreachable'))
      const { result } = renderTile()

      await act(async () => {
        await result.current.cancelRun()
      })

      const toast = $notifications.get().at(-1)

      expect(toast?.action?.label).toBe('Retry')

      if (edge === 'message.complete') {
        retireStop(RUNTIME)
      }

      // Turn 7 settled (its start cleared) and the owner's drain started turn 8.
      state = { ...state, busy: true, streamId: 'a2', turnStartedAt: 8 }
      requestGateway.mockResolvedValue({})
      await act(async () => {
        toast?.action?.onClick()
        await Promise.resolve()
      })

      expect(requestGateway).toHaveBeenCalledTimes(1)
      expect(state).toMatchObject({ busy: true, streamId: 'a2' })
    }
  )
})
