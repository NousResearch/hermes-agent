// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { LiveHistoryMessage } from './voice-live'
import { clearLiveGrants, GRANT_TTL_MS, noteLiveGrantConfig, prewarmLiveGrant, takeLiveGrant } from './voice-live-grant'

// Prewarming mints the next call's grant ahead of the press; the call takes it
// instead of waiting on a mint. A grant is single-use, history-bound and expires.

function installApi() {
  let n = 0
  const api = vi.fn(async (_request: Record<string, unknown>) => ({ ok: true, token: `tok-${n++}` }))
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })

  return api
}

const turn = (text: string): LiveHistoryMessage => ({
  content: [{ text, type: 'input_text' }],
  role: 'user',
  type: 'message'
})

beforeEach(clearLiveGrants)

afterEach(() => {
  vi.useRealTimers()
  Reflect.deleteProperty(window, 'hermesDesktop')
})

describe('live session grants', () => {
  it('lets the call take the prewarmed grant without a second mint, once', async () => {
    const api = installApi()
    prewarmLiveGrant('grok-live', null, [])
    prewarmLiveGrant('grok-live', null, [])

    expect(await takeLiveGrant('grok-live', null, [])).toEqual({ ok: true, token: 'tok-0' })
    expect(api).toHaveBeenCalledTimes(1)
    expect(api.mock.calls[0][0]).toMatchObject({ body: { engine: 'grok-live' }, method: 'POST' })

    expect(await takeLiveGrant('grok-live', null, [])).toEqual({ ok: true, token: 'tok-1' })
    expect(api).toHaveBeenCalledTimes(2)
  })

  it('mints fresh when the chat moved on or the grant aged out', async () => {
    const api = installApi()
    prewarmLiveGrant('gemini-live', null, [turn('hi')])
    expect((await takeLiveGrant('gemini-live', null, [turn('hi'), turn('and another')])).token).toBe('tok-1')

    vi.useFakeTimers()
    prewarmLiveGrant('gemini-live', null, [])
    vi.advanceTimersByTime((GRANT_TTL_MS['gemini-live'] ?? 0) + 1)
    expect((await takeLiveGrant('gemini-live', null, [])).token).toBe('tok-3')
    expect(api).toHaveBeenCalledTimes(4)
  })

  it("never hands one chat's grant to another chat whose history has the same shape", async () => {
    const api = installApi()
    const chatA = [turn('a'.repeat(1200)), turn('b'.repeat(1200))]
    const chatB = [turn('c'.repeat(1200)), turn('d'.repeat(1200))]
    prewarmLiveGrant('gemini-live', null, chatA)

    expect((await takeLiveGrant('gemini-live', null, chatB)).token).toBe('tok-1')
    expect(api.mock.calls[1][0]).toMatchObject({ body: { history: chatB } })
  })

  it('a voice config change drops grants minted under the old one', async () => {
    const api = installApi()
    noteLiveGrantConfig('{"voice":"Aoede"}')
    prewarmLiveGrant('grok-live', null, [])
    noteLiveGrantConfig('{"voice":"Aoede"}')
    expect((await takeLiveGrant('grok-live', null, [])).token).toBe('tok-0')

    prewarmLiveGrant('grok-live', null, [])
    noteLiveGrantConfig('{"voice":"Puck"}')
    expect((await takeLiveGrant('grok-live', null, [])).token).toBe('tok-2')
    expect(api).toHaveBeenCalledTimes(3)
  })

  it('mints a Fish token only when the user starts a call', async () => {
    const api = installApi()
    prewarmLiveGrant('fish-live', null, [])
    expect(api).not.toHaveBeenCalled()

    await takeLiveGrant('fish-live', null, [])
    expect(api).toHaveBeenCalledTimes(1)
    expect(api.mock.calls[0][0]).toMatchObject({ body: { engine: 'fish-live' } })
  })

  it('never prewarms GPT-Live: its session is the call itself', () => {
    const api = installApi()
    prewarmLiveGrant('gpt-live', null, [])
    expect(api).not.toHaveBeenCalled()
  })
})
