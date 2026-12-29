// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('@/hermes', () => ({ getLatestSessionMessages: vi.fn() }))

const { getLatestSessionMessages } = await import('@/hermes')
const { coldTranscriptPrefetch, startHoistedTranscriptPrefetch } = await import('./resume-prefetch')

const scope = { connectionId: 'remote-a', profile: 'work' }
const gate = { watchWindow: false, warmAtEntry: false }

beforeEach(() => {
  vi.mocked(getLatestSessionMessages).mockReset()
})

describe('hoisted cold transcript prefetch', () => {
  it('does not hoist an undefined scope across the gateway swap', () => {
    expect(startHoistedTranscriptPrefetch('s', undefined, gate)).toBeNull()
    expect(getLatestSessionMessages).not.toHaveBeenCalled()
  })

  it('retries fresh on the resolved scope when the pre-dial read failed', async () => {
    vi.mocked(getLatestSessionMessages)
      .mockResolvedValueOnce(null as never)
      .mockResolvedValueOnce({ messages: [{ id: 1 }], session_id: 's' } as never)

    const hoisted = startHoistedTranscriptPrefetch('s', scope, gate)
    const page = await coldTranscriptPrefetch('s', hoisted, scope, { watchWindow: false })

    expect(page).toMatchObject({ session_id: 's' })
    expect(getLatestSessionMessages).toHaveBeenCalledTimes(2)
    expect(vi.mocked(getLatestSessionMessages).mock.calls[1]).toEqual(['s', scope])
  })

  it('does not repeat the read when the hoisted read already failed with gateway reauth (#178429)', async () => {
    const reauth = Object.assign(new Error('Sign in required'), {
      name: 'GatewayReauthRequiredError',
      needsOauthLogin: true
    })
    vi.mocked(getLatestSessionMessages).mockRejectedValueOnce(reauth)

    const hoisted = startHoistedTranscriptPrefetch('s', scope, gate)
    await expect(coldTranscriptPrefetch('s', hoisted, scope, { watchWindow: false })).rejects.toBe(reauth)
    expect(getLatestSessionMessages).toHaveBeenCalledTimes(1)
  })
})
