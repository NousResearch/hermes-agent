import { describe, expect, it } from 'vitest'

import { mutateCanonical, mutateCanonicalSession, retireCanonicalControls } from '../app/slash/canonicalSessionControls.js'

// A lost-reply control may be retried only as the session's very next control: after another verb,
// re-issuing it must mint a fresh request_id instead of replaying the stale receipt.
function gateway() {
  const mutations: Array<Record<string, unknown>> = []
  let lose = true

  return {
    mutations,
    deliver: () => (lose = false),
    request: async (method: string, params?: Record<string, unknown>) => {
      if (method === 'session.resume') {
        return { revision: 7, execution_generation: 3 }
      }

      mutations.push(params!)

      if (lose) {
        throw new Error('transport closed') // a lost reply: not a structured refusal
      }

      return { revision: 8, execution_generation: 3 }
    }
  }
}

describe('retained canonical controls', () => {
  it('a confirmed global pick retries its exact scoped payload and frozen identity after a lost reply', async () => {
    const gw = gateway()
    const arg = 'A --provider custom --reasoning max --global'
    await expect(mutateCanonicalSession(gw, 's', 'model', arg, undefined, 'owner-token')).rejects.toThrow('transport closed')
    gw.deliver()
    await mutateCanonicalSession(gw, 's', 'model', arg, undefined, 'owner-token')
    expect(gw.mutations).toHaveLength(2)
    expect(gw.mutations[1]).toEqual(gw.mutations[0])
    expect(gw.mutations[1].payload).toEqual({
      model: 'A', provider: 'custom', reasoning: 'max', scope: 'global', confirm: 'owner-token'
    })
  })

  it('changing from a lost-reply global pick to a session pick mints a new request', async () => {
    const gw = gateway()
    await expect(mutateCanonicalSession(gw, 's', 'model', 'A --global')).rejects.toThrow('transport closed')
    gw.deliver()
    await mutateCanonicalSession(gw, 's', 'model', 'A')
    expect(gw.mutations[1].request_id).not.toBe(gw.mutations[0].request_id)
    expect(gw.mutations[0].payload).toEqual({ model: 'A', scope: 'global' })
    expect(gw.mutations[1].payload).toEqual({ model: 'A' })
  })

  it('another control retires a lost-reply control', async () => {
    const gw = gateway()
    await expect(mutateCanonical(gw, 's', 'model', { model: 'A' })).rejects.toThrow()
    gw.deliver()
    await mutateCanonical(gw, 's', 'model', { model: 'B' })
    await mutateCanonical(gw, 's', 'model', { model: 'A' })
    expect(gw.mutations[2].request_id).not.toBe(gw.mutations[0].request_id)
  })

  it('a prompt submit retires the session lost-reply controls', async () => {
    const gw = gateway()
    await expect(mutateCanonical(gw, 's', 'model', { model: 'A' })).rejects.toThrow()
    gw.deliver()
    retireCanonicalControls(gw, 's')
    await mutateCanonical(gw, 's', 'model', { model: 'A' })
    expect(gw.mutations[1].request_id).not.toBe(gw.mutations[0].request_id)
  })

  it('the immediate retry of the same control keeps its identity', async () => {
    const gw = gateway()
    await expect(mutateCanonical(gw, 's', 'model', { model: 'A' })).rejects.toThrow()
    gw.deliver()
    await mutateCanonical(gw, 's', 'model', { model: 'A' })
    expect(gw.mutations[1].request_id).toBe(gw.mutations[0].request_id)
  })
})
