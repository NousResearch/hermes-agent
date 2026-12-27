// @vitest-environment jsdom
import { Session } from 'node:inspector/promises'
import { setImmediate } from 'node:timers/promises'

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { clearTranscriptTailPaging } from '@/store/transcript-tail'
import { deferred } from '@/test/deferred'
import type { SessionMessagesResponse } from '@/types/hermes'

vi.mock('@/lib/gateway-rpc', () => ({ isMissingRestEndpoint: () => false }))
vi.mock('./client', () => ({
  ambientOwnerConnectionId: vi.fn(() => 'local'),
  capabilityScoped: vi.fn((scope: unknown) => (scope && typeof scope === 'object' ? scope : {})),
  connectionScoped: vi.fn(() => ({ connectionId: 'local' })),
  getApiRequestConnection: vi.fn(() => 'local'),
  getApiRequestProfile: vi.fn(() => 'default'),
  hermesApi: vi.fn(),
  profileScoped: vi.fn(() => ({})),
  sessionMutationOwnerPin: vi.fn(() => ({})),
  sessionReadOwnerPin: vi.fn(() => ({}))
}))

const client = await import('./client')
const { clearLatestSessionMessagesPrefetch, getLatestSessionMessages } = await import('./sessions')

const hermesApi = vi.mocked(client.hermesApi)

const response = (sessionId = 'sess-cache') =>
  ({
    messages: [{ content: 'hello', id: 1, role: 'user', timestamp: 1_000 }],
    pagination: { has_more: false, limit: 120, next_cursor: null, offset: 0, order: 'latest', returned: 1 },
    session_id: sessionId
  }) as never

beforeEach(() => {
  vi.useFakeTimers({ now: 1_000, toFake: ['Date', 'setTimeout', 'clearTimeout'] })
  clearLatestSessionMessagesPrefetch()
  hermesApi.mockReset()
})

afterEach(() => {
  clearLatestSessionMessagesPrefetch()
  clearTranscriptTailPaging()
  vi.useRealTimers()
})

describe('getLatestSessionMessages coalescing (HADESK-427)', () => {
  it('joins the same in-flight read instead of dispatching a duplicate GET', async () => {
    const pending = deferred<never>()
    hermesApi.mockReturnValueOnce(pending.promise)
    const first = getLatestSessionMessages('sess-cache', undefined, { handoff: 'seed' })
    const second = getLatestSessionMessages('sess-cache', undefined, { handoff: 'consume', passive: false })

    expect(hermesApi).toHaveBeenCalledTimes(1)
    pending.resolve(response())
    const [a, b] = await Promise.all([first, second])
    expect(a).toBe(b)
  })

  it('never serves a settled normal read to the next sequential caller', async () => {
    hermesApi.mockResolvedValue(response())
    await getLatestSessionMessages('sess-cache')
    await getLatestSessionMessages('sess-cache')
    expect(hermesApi).toHaveBeenCalledTimes(2)
  })

  it('hands a settled click prefetch to exactly one resume', async () => {
    hermesApi.mockResolvedValue(response())
    await getLatestSessionMessages('sess-cache', undefined, { handoff: 'seed' })
    await vi.advanceTimersByTimeAsync(1_999)
    await getLatestSessionMessages('sess-cache', undefined, { handoff: 'consume' })
    expect(hermesApi).toHaveBeenCalledTimes(1)

    await getLatestSessionMessages('sess-cache', undefined, { handoff: 'consume' })
    expect(hermesApi).toHaveBeenCalledTimes(2)
  })

  it('releases unclaimed transcript rows after the handoff window while idle', async () => {
    // Click through three cold sessions before their route resumes claim the
    // reads, then land in a fourth session. Each abandoned page has 24 turns.
    async function seed(id: string): Promise<WeakRef<SessionMessagesResponse['messages'][number]>[]> {
      const messages = Array.from({ length: 48 }, (_, index) => ({
        content:
          index % 2 ? `Response ${id}/${index}:\n${'A line of report output.\n'.repeat(160)}` : `Prompt ${index}`,
        id: index + 1,
        role: index % 2 ? 'assistant' : 'user',
        timestamp: index + 1
      }))

      hermesApi.mockResolvedValueOnce({
        messages,
        pagination: {
          has_more: false,
          limit: 120,
          next_cursor: null,
          offset: 0,
          order: 'latest',
          returned: messages.length
        },
        session_id: id
      })
      const page = await getLatestSessionMessages(id, 'default', { handoff: 'seed' })
      return page.messages.map(row => new WeakRef(row))
    }

    const rows = (await Promise.all(['first', 'second', 'third'].map(seed))).flat()
    hermesApi.mockResolvedValueOnce(response('landed'))
    await getLatestSessionMessages('landed', 'default', { handoff: 'consume' })
    // The test transport must not keep the response promises alive itself.
    hermesApi.mockClear()

    const inspector = new Session()
    inspector.connect()
    try {
      const retainedRows = async () => {
        // WeakRef targets are kept alive until the end of the current JS job.
        await setImmediate()
        await inspector.post('HeapProfiler.collectGarbage')
        return rows.filter(row => row.deref() !== undefined).length
      }

      expect(await retainedRows()).toBe(144)
      await vi.advanceTimersByTimeAsync(60_000)
      expect(await retainedRows()).toBe(0)
    } finally {
      inspector.disconnect()
    }
  })

  it('consumes an in-flight seed so a third read goes to the network', async () => {
    const pending = deferred<never>()
    hermesApi.mockReturnValueOnce(pending.promise)
    const seed = getLatestSessionMessages('sess-cache', undefined, { handoff: 'seed' })
    const consume = getLatestSessionMessages('sess-cache', undefined, { handoff: 'consume' })

    pending.resolve(response())
    await Promise.all([seed, consume])

    hermesApi.mockResolvedValueOnce(response())
    await getLatestSessionMessages('sess-cache', undefined, { handoff: 'consume' })
    expect(hermesApi).toHaveBeenCalledTimes(2)
  })

  it('leaves no settled entry behind for a consumer-only read', async () => {
    hermesApi.mockResolvedValue(response())
    await getLatestSessionMessages('sess-cache', undefined, { handoff: 'consume' })
    await getLatestSessionMessages('sess-cache', undefined, { handoff: 'consume' })
    expect(hermesApi).toHaveBeenCalledTimes(2)
  })

  it('does not let a normal read consume a settled handoff', async () => {
    hermesApi.mockResolvedValue(response())
    await getLatestSessionMessages('sess-cache', undefined, { handoff: 'seed' })
    await getLatestSessionMessages('sess-cache')
    expect(hermesApi).toHaveBeenCalledTimes(2)
  })

  it('isolates different routes with the same stored id', async () => {
    hermesApi.mockResolvedValue(response())
    await getLatestSessionMessages('same-id', { connectionId: 'alpha', profile: 'work' })
    await getLatestSessionMessages('same-id', { connectionId: 'beta', profile: 'work' })
    expect(hermesApi).toHaveBeenCalledTimes(2)
  })

  it('never merges a passive read with a foreground read', async () => {
    hermesApi.mockResolvedValue(response())
    await getLatestSessionMessages('sess-cache', undefined, { passive: true })
    await getLatestSessionMessages('sess-cache')
    expect(hermesApi).toHaveBeenCalledTimes(2)
  })

  it('bypasses the cache for tail-capture reads', async () => {
    const capture = { capture: vi.fn() }
    hermesApi.mockResolvedValue(response())
    await getLatestSessionMessages('sess-cache', undefined, { tailCapture: capture })
    await getLatestSessionMessages('sess-cache', undefined, { tailCapture: capture })
    expect(hermesApi).toHaveBeenCalledTimes(2)
    expect(capture.capture).toHaveBeenCalledTimes(2)
  })

  it('drops a failed read so the next call retries', async () => {
    hermesApi.mockRejectedValueOnce(new Error('network down'))
    await expect(getLatestSessionMessages('sess-cache')).rejects.toThrow('network down')

    hermesApi.mockResolvedValueOnce(response())
    await expect(getLatestSessionMessages('sess-cache')).resolves.toMatchObject({ session_id: 'sess-cache' })
    expect(hermesApi).toHaveBeenCalledTimes(2)
  })

  it('clears settled handoffs on reset', async () => {
    hermesApi.mockResolvedValue(response())
    await getLatestSessionMessages('sess-cache', undefined, { handoff: 'seed' })
    await vi.advanceTimersByTimeAsync(1_000)
    clearLatestSessionMessagesPrefetch()
    await getLatestSessionMessages('sess-cache', undefined, { handoff: 'consume' })
    expect(hermesApi).toHaveBeenCalledTimes(2)

    const newSeed = await getLatestSessionMessages('sess-cache', undefined, { handoff: 'seed' })
    await vi.advanceTimersByTimeAsync(1_000)
    expect(await getLatestSessionMessages('sess-cache', undefined, { handoff: 'consume' })).toBe(newSeed)
    expect(hermesApi).toHaveBeenCalledTimes(3)
  })
})
