// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { FreeTierStatus } from '@/types/hermes'

import { $freeTierStatus, type FreeTierRequester, refreshFreeTierStatus } from './free-tier'
import {
  $freeTierNoticeConnectionId,
  $freeTierNotices,
  type FreeTierNotice,
  setFreeTierNotices
} from './free-tier-notices'

const { evaluate } = vi.hoisted(() => ({
  evaluate: vi.fn<(experiments: readonly string[]) => Promise<Record<string, string>>>()
}))

vi.mock('@/lib/experiments', () => ({
  evaluateExperiments: (experiments: readonly string[]) => evaluate(experiments)
}))

function status(overrides: Record<string, unknown> = {}): FreeTierStatus {
  return {
    available: true,
    enabled: true,
    has_guest: true,
    label: 'Nous · free tier',
    model: 'nous/welcome',
    notice_pending: false,
    ...overrides
  } as FreeTierStatus
}

function notice(overrides: Partial<FreeTierNotice> = {}): FreeTierNotice {
  return { id: 'notice-1', placement: 'tray', title: 'A free-tier note', ...overrides }
}

function gateway(payload: unknown): FreeTierRequester {
  return (async <T,>() => payload as T) satisfies FreeTierRequester
}

beforeEach(() => {
  evaluate.mockReset()
  setFreeTierNotices([])
  $freeTierStatus.set(null)
})

describe('refreshFreeTierStatus notices', () => {
  it.each([
    ['absent', {}],
    ['empty', { notices: [] }],
    ['not an array', { notices: 'nope' }]
  ])('never evaluates experiments when notices is %s', async (_label, payload) => {
    setFreeTierNotices([notice({ id: 'stale' })], 'conn-old')

    await refreshFreeTierStatus(gateway(status(payload)), undefined, 'conn-1')

    expect(evaluate).not.toHaveBeenCalled()
    expect($freeTierNotices.get()).toEqual([])
    expect($freeTierNoticeConnectionId.get()).toBeNull()
  })

  it('stores plain notices without evaluating experiments', async () => {
    const plain = notice({ id: 'plain' })

    await refreshFreeTierStatus(gateway(status({ notices: [plain] })), undefined, 'conn-1')

    expect(evaluate).not.toHaveBeenCalled()
    expect($freeTierNotices.get()).toEqual([plain])
    expect($freeTierNoticeConnectionId.get()).toBe('conn-1')
  })

  it('makes one batched evaluation for the cohort keys that arrived', async () => {
    evaluate.mockResolvedValueOnce({ 'key-a': 'treatment', 'key-b': 'variant' })

    await refreshFreeTierStatus(
      gateway(
        status({
          notices: [
            notice({ id: 'gated', experiment: 'key-a' }),
            notice({ id: 'variant', placement: 'limit_card', experiment: 'key-b', experimentVariant: 'variant' }),
            notice({ id: 'gated-again', experiment: 'key-a' }),
            notice({ id: 'plain' })
          ]
        })
      ),
      undefined,
      'conn-1'
    )

    expect(evaluate).toHaveBeenCalledTimes(1)
    expect(evaluate).toHaveBeenCalledWith(['key-a', 'key-b'])
    expect($freeTierNotices.get().map(entry => entry.id)).toEqual(['gated', 'variant', 'gated-again', 'plain'])
    expect($freeTierNoticeConnectionId.get()).toBe('conn-1')
  })

  it('keeps the ordinary experience when the viewer is control', async () => {
    evaluate.mockResolvedValueOnce({ 'key-a': 'control' })

    await refreshFreeTierStatus(
      gateway(status({ notices: [notice({ id: 'gated', experiment: 'key-a' }), notice({ id: 'plain' })] })),
      undefined,
      'conn-1'
    )

    expect($freeTierNotices.get().map(entry => entry.id)).toEqual(['plain'])
  })

  it('keeps the ordinary experience when evaluation rejects', async () => {
    evaluate.mockRejectedValueOnce(new Error('offline'))

    await refreshFreeTierStatus(
      gateway(status({ notices: [notice({ id: 'gated', experiment: 'key-a' }), notice({ id: 'plain' })] })),
      undefined,
      'conn-1'
    )

    expect(evaluate).toHaveBeenCalledTimes(1)
    expect($freeTierNotices.get().map(entry => entry.id)).toEqual(['plain'])
  })

  it('drops stale notices when the scope moved during evaluation', async () => {
    const seeded = [notice({ id: 'new-scope', placement: 'limit_card' })]

    let current = true

    setFreeTierNotices(seeded, 'conn-new')
    evaluate.mockImplementationOnce(async () => {
      current = false

      return { 'key-a': 'treatment' }
    })

    await refreshFreeTierStatus(
      gateway(status({ notices: [notice({ id: 'old-scope', experiment: 'key-a' })] })),
      () => current,
      'conn-old'
    )

    expect($freeTierNotices.get()).toEqual(seeded)
    expect($freeTierNoticeConnectionId.get()).toBe('conn-new')
  })

  it('lets the newest refresh win when an older evaluation lands later', async () => {
    let finishEvaluation: (variants: Record<string, string>) => void = () => undefined

    evaluate.mockImplementationOnce(
      () => new Promise(resolve => (finishEvaluation = resolve))
    )

    const older = refreshFreeTierStatus(
      gateway(status({ notices: [notice({ id: 'old-scope', experiment: 'key-a' })] })),
      undefined,
      'conn-old'
    )

    await vi.waitFor(() => expect(evaluate).toHaveBeenCalledTimes(1))

    await refreshFreeTierStatus(gateway(status({ notices: [] })), undefined, 'conn-new')

    finishEvaluation({ 'key-a': 'treatment' })
    await older

    expect($freeTierNotices.get()).toEqual([])
    expect($freeTierNoticeConnectionId.get()).toBeNull()
  })

  it('drops stale notices when $freeTierStatus is reset to null during evaluation', async () => {
    let finishEvaluation: (variants: Record<string, string>) => void = () => undefined

    evaluate.mockImplementationOnce(
      () => new Promise(resolve => (finishEvaluation = resolve))
    )

    const inflight = refreshFreeTierStatus(
      gateway(status({ notices: [notice({ id: 'reset-race', experiment: 'key-a' })] })),
      undefined,
      'conn-old'
    )

    await vi.waitFor(() => expect(evaluate).toHaveBeenCalledTimes(1))

    $freeTierStatus.set(null)
    finishEvaluation({ 'key-a': 'treatment' })
    await inflight

    expect($freeTierNotices.get()).toEqual([])
    expect($freeTierNoticeConnectionId.get()).toBeNull()
  })
})
