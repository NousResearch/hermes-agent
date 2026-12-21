import { afterEach, describe, expect, it, vi } from 'vitest'

import type * as SessionsApi from '@/api/sessions'

type SessionMessageResponse = Awaited<ReturnType<typeof SessionsApi.getSessionMessage>>

const getSessionMessage = vi.fn<(id: string, rowId: number) => Promise<SessionMessageResponse>>()

vi.mock('@/api/sessions', async importOriginal => ({
  ...(await importOriginal<typeof SessionsApi>()),
  getSessionMessage: (id: string, rowId: number) => getSessionMessage(id, rowId)
}))

const { $toolOutputExpansion, clearToolOutputExpansions, loadFullToolOutput, toolOutputExpansionKey } =
  await import('./tool-output-expansion')

function deferred() {
  let resolve!: (value: SessionMessageResponse) => void
  let reject!: (error: Error) => void

  const promise = new Promise<SessionMessageResponse>((res, rej) => {
    resolve = res
    reject = rej
  })

  return { promise, reject, resolve }
}

const response = (output: string) =>
  ({
    message: { content: JSON.stringify({ exit_code: 0, output }), id: 7, role: 'tool' },
    profile: 'work',
    session_id: 'sess'
  }) as unknown as SessionMessageResponse

describe('tool output expansion cache resets', () => {
  const key = toolOutputExpansionKey('sess', 7)
  const entry = () => $toolOutputExpansion(key).get()

  afterEach(() => {
    clearToolOutputExpansions()
    getSessionMessage.mockReset()
  })

  it('drops a Show all response that started before the cache was cleared', async () => {
    const stale = deferred()
    getSessionMessage.mockReturnValueOnce(stale.promise)
    const pending = loadFullToolOutput('sess', 7)

    clearToolOutputExpansions()
    stale.resolve(response('STALE_FULL'))
    await pending

    expect(entry()).toBeUndefined()
  })

  it('lets neither the result nor the cleanup of a pre-reset request touch the request started after it', async () => {
    const stale = deferred()
    const fresh = deferred()
    getSessionMessage.mockReturnValueOnce(stale.promise).mockReturnValueOnce(fresh.promise)

    const before = loadFullToolOutput('sess', 7).catch(() => undefined)
    clearToolOutputExpansions()
    const after = loadFullToolOutput('sess', 7)

    stale.reject(new Error('old gateway closed'))
    await before

    expect(entry()).toEqual({ status: 'loading' })
    const joined = loadFullToolOutput('sess', 7)

    fresh.resolve(response('FRESH_FULL'))
    await expect(after).resolves.toEqual({ exit_code: 0, output: 'FRESH_FULL' })
    await expect(joined).resolves.toEqual({ exit_code: 0, output: 'FRESH_FULL' })

    expect(entry()).toEqual({ result: { exit_code: 0, output: 'FRESH_FULL' }, status: 'loaded' })
    expect(getSessionMessage).toHaveBeenCalledTimes(2)
  })
})
