import { describe, expect, it } from 'vitest'

import {
  createSessionMutationClient,
  isPinOnlySessionMutationPayload,
  isSessionMutationStalePrecondition,
  isSessionMutationSuperseded,
  type SessionMutationIdentity,
  type SessionMutationSnapshot,
  STALE_PRECONDITION_RETRIES
} from './session-http-mutations'

const snapshot = (runtime_revision: number): SessionMutationSnapshot => ({
  session_id: 'sess-1',
  exists: true,
  runtime_revision,
  runtime_generation: 3
})

/** read() and send() logs for one mutate() call, with a scripted snapshot/send sequence. */
function script(revisions: number[], sendResults: Array<'conflict' | Error | 'ok'>) {
  const reads: number[] = []
  const sends: SessionMutationIdentity[] = []
  let readIndex = 0
  let sendIndex = 0

  const mutate = createSessionMutationClient()
  const run = () => mutate(
    '["scope","sess-1","PATCH",{"pinned":false}]',
    async () => {
      const revision = revisions[Math.min(readIndex, revisions.length - 1)]
      reads.push(revision)
      readIndex += 1
      return snapshot(revision)
    },
    async identity => {
      sends.push(identity)
      const outcome = sendResults[Math.min(sendIndex, sendResults.length - 1)]
      sendIndex += 1
      if (outcome === 'conflict') { throw new Error('409: {"detail":"revision_conflict"}') }
      if (outcome instanceof Error) { throw outcome }
      return { ok: true }
    },
    { stalePreconditionRetries: STALE_PRECONDITION_RETRIES }
  )

  return { reads, sends, run }
}

describe('stale-precondition retries', () => {
  it('re-reads the snapshot and re-fences after a revision conflict', async () => {
    const { reads, sends, run } = script([12, 13], ['conflict', 'ok'])

    await expect(run()).resolves.toEqual({ ok: true })
    expect(reads).toEqual([12, 13])
    expect(sends).toHaveLength(2)
    expect(sends[0].expected_revision).toBe(12)
    expect(sends[1].expected_revision).toBe(13)
    // A fresh identity per attempt: the superseded fence must not be replayed.
    expect(sends[1].request_id).not.toBe(sends[0].request_id)
  })

  it('spends the budget and then surfaces the refusal', async () => {
    const { reads, sends, run } = script([7], ['conflict'])

    await expect(run()).rejects.toThrow('revision_conflict')
    expect(reads).toHaveLength(1 + STALE_PRECONDITION_RETRIES)
    expect(sends).toHaveLength(1 + STALE_PRECONDITION_RETRIES)
    expect(sends.every(send => send.expected_revision === 7)).toBe(true)
  })

  it('treats a moved generation the same way', async () => {
    const mutate = createSessionMutationClient()
    let reads = 0
    let conflictOnce = true

    const result = await mutate(
      '["scope","sess-2","PATCH",{"pinned":true}]',
      async () => {
        reads += 1
        return { session_id: 'sess-2', exists: true, runtime_revision: 4, runtime_generation: reads }
      },
      async identity => {
        if (conflictOnce) {
          conflictOnce = false
          expect(identity.expected_generation).toBe(1)
          throw new Error('409: {"detail":"stale_generation"}')
        }
        expect(identity.expected_generation).toBe(2)
        return { ok: true }
      },
      { stalePreconditionRetries: STALE_PRECONDITION_RETRIES }
    )

    expect(result).toEqual({ ok: true })
    expect(reads).toBe(2)
  })

  it('never retries a definitive refusal that is not a moved fence', async () => {
    const { reads, sends, run } = script([9], [new Error('403: {"detail":"permission_denied"}')])

    await expect(run()).rejects.toThrow('permission_denied')
    expect(reads).toHaveLength(1)
    expect(sends).toHaveLength(1)
  })

  it('never retries an ambiguous failure: the write may have committed', async () => {
    const { reads, sends, run } = script([5], [new TypeError('Failed to fetch')])

    await expect(run()).rejects.toThrow('Failed to fetch')
    expect(reads).toHaveLength(1)
    expect(sends).toHaveLength(1)
  })

  it('without an explicit budget the original contract holds: one attempt, then the conflict', async () => {
    const reads: number[] = []
    let writes = 0
    const mutate = createSessionMutationClient()

    await expect(mutate(
      '["scope","sess-3","PATCH",{"title":"x"}]',
      async () => { reads.push(21); return snapshot(21) },
      async () => { writes += 1; throw new Error('409: {"detail":"revision_conflict"}') }
    )).rejects.toThrow('revision_conflict')
    expect(reads).toHaveLength(1)
    expect(writes).toBe(1)
  })

  it('only a bare pin payload may spend the retry budget', () => {
    expect(isPinOnlySessionMutationPayload({ pinned: false })).toBe(true)
    expect(isPinOnlySessionMutationPayload({ pinned: true })).toBe(true)
    expect(isPinOnlySessionMutationPayload({ archived: true, pinned: false })).toBe(false)
    expect(isPinOnlySessionMutationPayload({ title: 'x' })).toBe(false)
    expect(isPinOnlySessionMutationPayload({})).toBe(false)
    // Only a real boolean flag is a pin edit; `{ pinned: 'false' }` is a malformed payload.
    expect(isPinOnlySessionMutationPayload({ pinned: 'false' })).toBe(false)
    expect(isPinOnlySessionMutationPayload({ pinned: undefined })).toBe(false)
  })

  it('classifies only precondition refusals as retryable', () => {
    expect(isSessionMutationStalePrecondition(new Error('revision_conflict'))).toBe(true)
    expect(isSessionMutationStalePrecondition(new Error('stale_generation'))).toBe(true)
    expect(isSessionMutationStalePrecondition(new Error('permission_denied'))).toBe(false)
    expect(isSessionMutationStalePrecondition(new TypeError('Failed to fetch'))).toBe(false)
  })
})

describe('superseded intents', () => {
  const PIN_KEY = '["scope","sess-1","PATCH",{"pinned":true}]'

  it('rechecks intent when a retry snapshot returns after a newer unpin', async () => {
    const mutate = createSessionMutationClient()
    const committed: boolean[] = []
    let current = true
    let reads = 0
    const result = await mutate(
      PIN_KEY,
      async () => {
        reads += 1

        if (reads === 1) {
          return snapshot(12)
        }

        // The retry is already reading when the user unpins. It sees that write's revision.
        current = false
        await mutate(
          '["scope","sess-1","PATCH",{"pinned":false}]',
          async () => snapshot(13),
          async () => {
            committed.push(false)
          }
        )
        return snapshot(14)
      },
      async identity => {
        if (identity.expected_revision === 12) {
          throw new Error('revision_conflict')
        }

        committed.push(true)
      },
      { stalePreconditionRetries: STALE_PRECONDITION_RETRIES, shouldRetry: () => current }
    ).catch((error: unknown) => error)

    expect(committed).toEqual([false])
    expect(isSessionMutationSuperseded(result)).toBe(true)
  })

  it('stops before re-reading and replaying a pin a newer unpin superseded', async () => {
    let reads = 0
    let writes = 0
    const mutate = createSessionMutationClient()

    // The older pin's first write loses the revision to the newer unpin that committed first.
    const run = mutate(
      PIN_KEY,
      async () => {
        reads += 1
        return snapshot(12)
      },
      async () => {
        writes += 1
        throw new Error('409: {"detail":"revision_conflict"}')
      },
      { stalePreconditionRetries: STALE_PRECONDITION_RETRIES, shouldRetry: () => false }
    )

    const error = await run.catch((cause: unknown) => cause)

    expect(isSessionMutationSuperseded(error)).toBe(true)
    // One snapshot, one write: no fresh fence was read for a payload the user replaced.
    expect(reads).toBe(1)
    expect(writes).toBe(1)
  })

  it('still re-fences while the caller says this intent is the latest word', async () => {
    let reads = 0
    let writes = 0
    const mutate = createSessionMutationClient()

    await expect(mutate(
      PIN_KEY,
      async () => {
        reads += 1
        return snapshot(reads)
      },
      async () => {
        writes += 1

        if (writes === 1) {
          throw new Error('409: {"detail":"revision_conflict"}')
        }

        return { ok: true }
      },
      { stalePreconditionRetries: STALE_PRECONDITION_RETRIES, shouldRetry: () => true }
    )).resolves.toEqual({ ok: true })
    expect(reads).toBe(2)
    expect(writes).toBe(2)
  })

  it('asks the caller only about retryable refusals', async () => {
    const asked: string[] = []
    const mutate = createSessionMutationClient()

    await expect(mutate(
      PIN_KEY,
      async () => snapshot(3),
      async () => { throw new Error('403: {"detail":"permission_denied"}') },
      { stalePreconditionRetries: STALE_PRECONDITION_RETRIES, shouldRetry: () => { asked.push('called'); return true } }
    )).rejects.toThrow('permission_denied')
    expect(asked).toEqual([])
  })
})

describe('retained identities', () => {
  const KEY = '["scope","sess-1","PATCH",{"pinned":false}]'
  const settle = async () => { for (let i = 0; i < 10; i += 1) { await Promise.resolve() } }

  /** Two concurrent same-key writes share one identity; releasing them out of order must not let
   *  the older one evict the identity a newer call is already holding. */
  it('a late failure never evicts a fresher same-key identity', async () => {
    const mutate = createSessionMutationClient()
    const gate = () => {
      let resolve!: () => void
      const promise = new Promise<void>((r) => {
        resolve = r
      })
      return { promise, resolve }
    }
    const gates = Array.from({ length: 6 }, gate)
    const identities: string[] = []
    let reads = 0
    const read = async () => { reads += 1; return snapshot(10) }
    const send = async (identity: SessionMutationIdentity) => {
      const index = identities.length
      identities.push(identity.request_id)
      await gates[index].promise
      if (index < 2) { throw new Error('403: {"detail":"permission_denied"}') }
      return { ok: true }
    }

    const first = mutate(KEY, read, send)
    const second = mutate(KEY, read, send)
    await settle()
    expect(identities).toHaveLength(2)

    gates[0].resolve()
    await expect(first).rejects.toThrow('permission_denied')
    // A retry of the same intent takes a fresh fence.
    const third = mutate(KEY, read, send)
    await settle()
    expect(reads).toBe(2)

    gates[1].resolve()
    await expect(second).rejects.toThrow('permission_denied')

    // The superseded failure must leave the live fence alone: a fourth call joins it, no new read.
    const fourth = mutate(KEY, read, send)
    await settle()
    expect(reads).toBe(2)
    expect(identities).toHaveLength(4)
    expect(identities[3]).toBe(identities[2])

    gates[2].resolve()
    gates[3].resolve()
    await expect(third).resolves.toEqual({ ok: true })
    await expect(fourth).resolves.toEqual({ ok: true })
  })
})
