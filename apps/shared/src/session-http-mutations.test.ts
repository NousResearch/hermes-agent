import { describe, expect, it } from 'vitest'

import {
  createSessionMutationClient,
  isStalePreconditionRejection,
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
    false,
    STALE_PRECONDITION_RETRIES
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
      false,
      STALE_PRECONDITION_RETRIES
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

  it('classifies only precondition refusals as retryable', () => {
    expect(isStalePreconditionRejection(new Error('revision_conflict'))).toBe(true)
    expect(isStalePreconditionRejection(new Error('stale_generation'))).toBe(true)
    expect(isStalePreconditionRejection(new Error('permission_denied'))).toBe(false)
    expect(isStalePreconditionRejection(new TypeError('Failed to fetch'))).toBe(false)
  })
})
