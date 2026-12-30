import { act } from '@testing-library/react'
import { expect, it, vi } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'
import { setSessionsWaitingOnCard } from '@/store/session-card-wait'
import { $attentionSessionIds, dropSessionState, publishSessionState, recordSessionEventScope } from '@/store/session-states'

import { FakeWebSocket } from './fake-gateway-socket'

export function primaryEditCases(
  fakeDesktop: () => object,
  primary: { connectionId: string; wsUrl: string },
  boot: () => Promise<void>
) {
  it.each(['idle', 'busy', 'unknown'])('redials an edited primary past an unrelated approval (%s)', async mode => {
    const { connectionId } = primary
    let target = { ...primary, mode: 'remote', registryScoped: true }
    let changed!: (event: { connectionId: string; reason: 'updated' }) => void
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = {
      ...fakeDesktop(),
      connections: { onChanged: (cb: typeof changed) => void (changed = cb) },
      getConnection: async () => target,
      getConnectionFor: async () => target,
      getGatewayWsUrlFor: async () => target.wsUrl
    }
    await boot()
    const original = FakeWebSocket.instances[0]!
    recordSessionEventScope({ connectionId: 'other', profile: 'default', session_id: 'approval' })
    publishSessionState('approval', createClientSessionState('stored-approval'))
    setSessionsWaitingOnCard(['approval'])
    try {
      if (mode === 'busy') {
        recordSessionEventScope({ connectionId, profile: 'work', session_id: 'turn' })
      }
      if (mode !== 'idle') {
        publishSessionState('turn', { ...createClientSessionState('stored-turn'), busy: true })
      }
      target = { ...target, wsUrl: 'wss://edited.example.com/api/ws' }
      act(() => changed({ connectionId, reason: 'updated' }))
      await vi.advanceTimersByTimeAsync(50)
      if (mode !== 'idle') {
        expect(original.readyState).toBe(1)
        expect(FakeWebSocket.instances).toHaveLength(1)
        publishSessionState('turn', createClientSessionState('stored-turn'))
        await vi.advanceTimersByTimeAsync(50)
      }
      expect(FakeWebSocket.instances.at(-1)?.url).toBe(target.wsUrl)
      expect($attentionSessionIds.get()).toContain('stored-approval')
    } finally {
      setSessionsWaitingOnCard([])
      dropSessionState('approval')
      dropSessionState('turn')
    }
  })

  it('leaves an edited SSH primary to its own recovery: windows share its tunnel', async () => {
    const { connectionId } = primary
    let changed!: (event: { connectionId: string; reason: 'updated' }) => void
    const revalidateConnection = vi.fn(async () => ({ ok: true, rebuilt: true }))
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = {
      ...fakeDesktop(),
      connections: { onChanged: (cb: typeof changed) => void (changed = cb) },
      getConnection: async () => ({ ...primary, mode: 'remote', remoteKind: 'ssh', source: 'registry' }),
      revalidateConnection
    }
    await boot()
    const original = FakeWebSocket.instances[0]!
    act(() => changed({ connectionId, reason: 'updated' }))
    await vi.advanceTimersByTimeAsync(50)

    expect(revalidateConnection).not.toHaveBeenCalled()
    expect(original.readyState).toBe(1)
    expect(FakeWebSocket.instances).toHaveLength(1)
  })
}
