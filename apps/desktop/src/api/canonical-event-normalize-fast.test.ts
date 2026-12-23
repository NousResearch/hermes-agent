// @vitest-environment node
import type { GatewayEvent } from '@hermes/shared'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { canonicalSessionKey } from './canonical-protocol'
import { HermesGateway } from './client'

function makeCanonicalClient() {
  const client = new HermesGateway()
  const internals = client as unknown as {
    canonical: boolean
    deliverNormalized: (event: GatewayEvent, handler: (event: GatewayEvent) => void) => void
    displayProfiles: Map<string, string>
    protocol: { event: (event: unknown) => void; generations: Map<string, number>; revisions: Map<string, number> }
    replayProfiles: Map<string, { profile: string; sessionId: string }>
    runningAtAttach: Map<string, number>
  }

  internals.canonical = true
  internals.replayProfiles.set('ep-1', { profile: 'default', sessionId: 'sid-1' })

  return { client, internals }
}

describe('canonical event normalization fast path', () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('normalizes each event once across multiple listeners with zero steady-state JSON.stringify', () => {
    const { internals } = makeCanonicalClient()
    const protocolSpy = vi.spyOn(internals.protocol, 'event')
    const seen: GatewayEvent[] = []
    const h1 = (e: GatewayEvent) => seen.push(e)
    const h2 = (e: GatewayEvent) => seen.push(e)
    const h3 = (e: GatewayEvent) => seen.push(e)

    // Warm the 1-slot canonicalSessionKey cache with the first delta.
    const first = {
      execution_generation: 2,
      payload: { text: 'hi' },
      replay_epoch: 'ep-1',
      seq: 1,
      session_id: 'sid-1',
      type: 'message.delta'
    } as GatewayEvent
    internals.deliverNormalized(first, h1)
    internals.deliverNormalized(first, h2)
    internals.deliverNormalized(first, h3)

    expect(protocolSpy).toHaveBeenCalledTimes(1)
    expect(seen).toHaveLength(3)
    expect(first.profile).toBe('default')

    const stringifySpy = vi.spyOn(JSON, 'stringify')
    protocolSpy.mockClear()

    for (let i = 2; i <= 21; i += 1) {
      const ev = {
        execution_generation: 2,
        payload: { text: ' a' },
        replay_epoch: 'ep-1',
        seq: i,
        session_id: 'sid-1',
        type: 'message.delta'
      } as GatewayEvent
      internals.deliverNormalized(ev, h1)
      internals.deliverNormalized(ev, h2)
      internals.deliverNormalized(ev, h3)
    }

    expect(stringifySpy).not.toHaveBeenCalled()
    expect(protocolSpy).toHaveBeenCalledTimes(20)
    // Passed the original event object directly when displayProfile === profile (no shallow clone).
    expect(protocolSpy.mock.calls[0]?.[0]).toBe(seen[3])
  })

  it('keeps canonical protocol profile separate from display profile override', () => {
    const { internals } = makeCanonicalClient()
    internals.displayProfiles.set(canonicalSessionKey('sid-1', 'default'), 'alias-profile')
    const protocolSpy = vi.spyOn(internals.protocol, 'event')

    const ev = {
      execution_generation: 1,
      payload: { text: 'x' },
      replay_epoch: 'ep-1',
      seq: 1,
      session_id: 'sid-1',
      type: 'message.delta'
    } as GatewayEvent

    internals.deliverNormalized(ev, () => {})
    internals.deliverNormalized(ev, () => {})

    expect(ev.profile).toBe('alias-profile')
    expect(protocolSpy).toHaveBeenCalledTimes(1)
    expect((protocolSpy.mock.calls[0]?.[0] as { profile?: string } | undefined)?.profile).toBe('default')
    expect(protocolSpy.mock.calls[0]?.[0]).not.toBe(ev)
  })

  it('still adopts revision and retires runningAtAttach on settled session.info', () => {
    const { internals } = makeCanonicalClient()
    const key = canonicalSessionKey('sid-1', 'default')
    internals.runningAtAttach.set(key, 4)

    const info = {
      execution_generation: 4,
      payload: { revision: 9, running: false },
      replay_epoch: 'ep-1',
      seq: 50,
      session_id: 'sid-1',
      type: 'session.info'
    } as GatewayEvent

    internals.deliverNormalized(info, () => {})

    expect(internals.runningAtAttach.has(key)).toBe(false)
    expect(internals.protocol.revisions.get(key)).toBe(9)
    expect(internals.protocol.generations.get(key)).toBe(4)
  })

  it('canonicalSessionKey matches JSON.stringify across changing sessions, profiles, and non-strings', () => {
    expect(canonicalSessionKey('a', 'p1')).toBe('["p1","a"]')
    expect(canonicalSessionKey('a', 'p1')).toBe('["p1","a"]')
    expect(canonicalSessionKey('a', 'p2')).toBe('["p2","a"]')
    expect(canonicalSessionKey('b', undefined)).toBe('["default","b"]')
    expect(canonicalSessionKey(null, 'p1')).toBe('["p1",null]')
  })
})
