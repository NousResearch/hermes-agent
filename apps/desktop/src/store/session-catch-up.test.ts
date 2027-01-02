// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'

import { gatewayState } from './gateway-registry-state'
import { readQuietLiveTurns } from './session-catch-up'
import { $sessionStates } from './session-states'

const live = (stored: string) => ({ ...createClientSessionState(stored), busy: true })

describe('quiet live turns', () => {
  afterEach(() => {
    gatewayState().primaryGateway = null
    $sessionStates.set({})
  })

  it('reads a turn that stopped moving, ever more rarely, and no other chat', () => {
    const catchUpSession = vi.fn(async () => undefined)
    const seqs: Record<string, number> = { idle: 4, quiet: 7, streaming: 1 }

    gatewayState().primaryGateway = {
      catchUpSession,
      connectionState: 'open',
      getSeqWatermarks: () => seqs
    } as never

    $sessionStates.set({
      idle: createClientSessionState('s-idle'),
      quiet: live('s-quiet'),
      streaming: live('s-streaming')
    })

    const readAt: number[] = []

    for (let second = 0; second <= 150; second += 3) {
      seqs.streaming! += 1
      const before = catchUpSession.mock.calls.length

      readQuietLiveTurns(second * 1000)

      if (catchUpSession.mock.calls.length > before) {
        readAt.push(second)
      }
    }

    expect(readAt).toEqual([12, 36, 84, 144])
    expect(new Set(catchUpSession.mock.calls.flat())).toEqual(new Set(['quiet']))
  })
})
