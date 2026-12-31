import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { hermesApiAs } from '@/api/client'

import { assertOwnerSttEnabled } from './stt-gate'

vi.mock('@/api/client', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  hermesApiAs: vi.fn()
}))

const copy = { sttCheckFailed: 'could not check', sttDisabled: 'off' }
const sshAgent = { connectionId: 'linux-box', profile: 'default' }

/** The switch as a healthy agent answers it, `ms` after the read started. */
const answerAfter = (ms: number, enabled: boolean) =>
  vi
    .mocked(hermesApiAs)
    .mockImplementationOnce(() => new Promise(resolve => setTimeout(resolve, ms, { stt: { enabled } })) as never)

beforeEach(() => vi.useFakeTimers())

afterEach(() => {
  vi.useRealTimers()
  vi.clearAllMocks()
})

// Over SSH the read first checks the tunnel and fetches tickets: 5 s was measured on a slow, healthy link.
it('a slow connection that answers decides the take: on goes through, off refuses', async () => {
  answerAfter(5_000, true)
  const on = expect(assertOwnerSttEnabled(sshAgent, copy)).resolves.toBeUndefined()
  await vi.advanceTimersByTimeAsync(5_000)
  await on

  answerAfter(5_000, false)
  const off = expect(assertOwnerSttEnabled(sshAgent, copy)).rejects.toThrow(copy.sttDisabled)
  await vi.advanceTimersByTimeAsync(5_000)
  await off
})
