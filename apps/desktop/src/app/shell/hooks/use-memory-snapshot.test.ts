// @vitest-environment jsdom
import type { SessionMemorySnapshotResult } from '@hermes/shared'
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $focusedAgentOwner } from '@/store/focused-agent'
import { $freshSessionRequest } from '@/store/profile'
import { setActiveSessionId } from '@/store/session'

import { deferred } from '../../../test/deferred'

import { startFreshChatForMemory, useMemorySnapshot } from './use-memory-snapshot'

type GatewayRequester = <T = unknown>(method: string, params?: Record<string, unknown>) => Promise<T>

const side = (entries: number, fingerprint: string) => ({ chars: entries * 40, entries, fingerprint, loaded: 'loaded' as const })

const SNAPSHOT_A: SessionMemorySnapshotResult = {
  fresh_chat_recommended: true,
  scopes: [
    { chat: side(2, 'sha256:a'), current: side(3, 'sha256:b'), scope: 'memory', status: 'changed' },
    { chat: side(1, 'sha256:c'), current: side(1, 'sha256:c'), scope: 'user', status: 'same' }
  ],
  stale: true,
  state: 'known'
}

const SNAPSHOT_B: SessionMemorySnapshotResult = { ...SNAPSHOT_A, fresh_chat_recommended: false, stale: false }

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('useMemorySnapshot', () => {
  it('never paints one chat’s memory receipt under another chat after a switch', async () => {
    const forA = deferred<SessionMemorySnapshotResult>()
    const forB = deferred<SessionMemorySnapshotResult>()

    const requestGateway = vi.fn((_method: string, params?: Record<string, unknown>) =>
      params?.session_id === 'a' ? forA.promise : forB.promise
    ) as unknown as GatewayRequester

    const { rerender, result } = renderHook(
      ({ sessionId }: { sessionId: string }) => useMemorySnapshot({ busy: false, enabled: true, requestGateway, sessionId }),
      { initialProps: { sessionId: 'a' } }
    )

    expect(requestGateway).toHaveBeenCalledWith('session.memory_snapshot', { session_id: 'a' })

    rerender({ sessionId: 'b' })
    // A's answer arrives after the user already switched to B: it must not show for B.
    await act(async () => forA.resolve(SNAPSHOT_A))
    expect(result.current.snapshot).toBeNull()

    await act(async () => forB.resolve(SNAPSHOT_B))
    expect(result.current.snapshot).toEqual(SNAPSHOT_B)
    expect(result.current.sessionId).toBe('b')
  })

  it('an older gateway without the method reads as unsupported, not as empty memory', async () => {
    const requestGateway = vi.fn(() =>
      Promise.reject(Object.assign(new Error('Method not found'), { code: -32601 }))
    ) as unknown as GatewayRequester

    const { result } = renderHook(() =>
      useMemorySnapshot({ busy: false, enabled: true, requestGateway, sessionId: 'a' })
    )

    await act(async () => {})
    expect(result.current.status).toBe('unsupported')
    expect(result.current.snapshot).toBeNull()
  })

  it('starts a fresh chat only while the receipt’s chat and owner are still the focused ones', () => {
    setActiveSessionId('a')
    const owner = $focusedAgentOwner.get()
    const before = $freshSessionRequest.get()

    expect(startFreshChatForMemory('b', owner)).toBe(false)
    expect(startFreshChatForMemory('a', { connectionId: 'elsewhere', profile: 'other' })).toBe(false)
    expect(startFreshChatForMemory('a', null)).toBe(false)
    expect($freshSessionRequest.get()).toBe(before)

    expect(startFreshChatForMemory('a', owner)).toBe(true)
    expect($freshSessionRequest.get()).toBe(before + 1)
    setActiveSessionId(null)
  })
})
