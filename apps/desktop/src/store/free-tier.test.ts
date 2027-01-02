// @vitest-environment jsdom
import type { FreeTierNotice as WireFreeTierNotice } from '@hermes/shared'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { FreeTierStatus } from '@/types/hermes'

import { $freeTierStatus, type FreeTierRequester, refreshFreeTierStatus, resetFreeTierStatus } from './free-tier'
import {
  $freeTierNoticeConnectionId,
  $freeTierNotices,
  $limitCardFreeTierNotice,
  $trayFreeTierNotice,
  evaluateFreeTierNoticeExperiments,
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

/** A notice as `free_tier.status` sends it (the gateway contract's snake_case shape). */
function notice(overrides: Partial<WireFreeTierNotice> = {}): WireFreeTierNotice {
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

  it('reads the contract snake_case fields into the rendered notice', async () => {
    const expiresAt = Date.now() + 60_000

    await refreshFreeTierStatus(
      gateway(
        status({
          notices: [
            notice({
              id: 'trial-ended',
              placement: 'limit_card',
              compact_title: 'This chat is read-only',
              compact_body: 'Your trial ended.',
              cta_label: 'Choose a plan',
              cta_url: 'https://portal.nousresearch.com/pricing',
              secondary_cta_label: 'Continue locally',
              secondary_cta_url: 'https://evil.example/x',
              dismissible: false,
              expires_at: expiresAt,
              experiment: 'trial-limit',
              experiment_variant: 'treatment',
              tone: 'danger'
            })
          ]
        })
      ),
      undefined,
      'conn-1'
    )

    expect($freeTierNotices.get()).toEqual([
      {
        id: 'trial-ended',
        placement: 'limit_card',
        title: 'A free-tier note',
        compactTitle: 'This chat is read-only',
        compactBody: 'Your trial ended.',
        ctaLabel: 'Choose a plan',
        ctaUrl: 'https://portal.nousresearch.com/pricing',
        secondaryCtaLabel: 'Continue locally',
        dismissible: false,
        expiresAt,
        experiment: 'trial-limit',
        experimentVariant: 'treatment',
        tone: 'danger'
      }
    ])
  })

  it('caches gated notices on status refresh without starting experiments early', async () => {
    await refreshFreeTierStatus(
      gateway(
        status({
          notices: [
            notice({ id: 'gated-tray', placement: 'tray', experiment: 'key-a' }),
            notice({ id: 'gated-card', placement: 'limit_card', experiment: 'key-b', experiment_variant: 'variant' })
          ]
        })
      ),
      undefined,
      'conn-1'
    )

    expect(evaluate).not.toHaveBeenCalled()
    expect($freeTierNotices.get().map(entry => entry.id)).toEqual(['gated-tray', 'gated-card'])
    expect($freeTierNoticeConnectionId.get()).toBe('conn-1')
    expect($trayFreeTierNotice.get()).toBeNull()
    expect($limitCardFreeTierNotice.get()).toBeNull()
  })

  it('drops stale status responses when the caller scope moved before the read resolved', async () => {
    const seeded = [notice({ id: 'new-scope', placement: 'limit_card' })]
    let current = true

    setFreeTierNotices(seeded, 'conn-new')

    await refreshFreeTierStatus(
      async <T,>() => {
        current = false

        return status({ notices: [notice({ id: 'old-scope', experiment: 'key-a' })] }) as T
      },
      () => current,
      'conn-old'
    )

    expect(evaluate).not.toHaveBeenCalled()
    expect($freeTierNotices.get()).toEqual(seeded)
    expect($freeTierNoticeConnectionId.get()).toBe('conn-new')
  })

  it('discards an in-flight surface evaluation when $freeTierStatus resets to null', async () => {
    let finishEvaluation: (variants: Record<string, string>) => void = () => undefined

    evaluate.mockImplementationOnce(
      () => new Promise(resolve => (finishEvaluation = resolve))
    )

    await refreshFreeTierStatus(
      gateway(status({ notices: [notice({ id: 'reset-race', placement: 'limit_card', experiment: 'key-a' })] })),
      undefined,
      'conn-old'
    )

    const inflight = evaluateFreeTierNoticeExperiments('limit_card', 'conn-old')
    await vi.waitFor(() => expect(evaluate).toHaveBeenCalledTimes(1))

    $freeTierStatus.set(null)
    finishEvaluation({ 'key-a': 'treatment' })
    await inflight

    expect($freeTierNotices.get()).toEqual([])
    expect($limitCardFreeTierNotice.get()).toBeNull()
    expect($freeTierNoticeConnectionId.get()).toBeNull()
  })

  it('ignores an older overlapping status reply so stale notices cannot overwrite a newer read', async () => {
    let resolveOld: (value: FreeTierStatus) => void = () => undefined
    const oldGateway: FreeTierRequester = async <T,>() =>
      new Promise<T>(resolve => {
        resolveOld = value => resolve(value as T)
      })

    const older = refreshFreeTierStatus(oldGateway, undefined, 'conn-1')

    await refreshFreeTierStatus(gateway(status({ notices: [] })), undefined, 'conn-1')

    resolveOld(status({ notices: [notice({ id: 'stale-card', placement: 'limit_card' })] }))
    await older

    expect($freeTierNotices.get()).toEqual([])
    expect($limitCardFreeTierNotice.get()).toBeNull()
  })

  it('invalidates an in-flight refresh on resetFreeTierStatus even when status was already null', async () => {
    let resolveOld: (value: FreeTierStatus) => void = () => undefined
    const oldGateway: FreeTierRequester = async <T,>() =>
      new Promise<T>(resolve => {
        resolveOld = value => resolve(value as T)
      })

    expect($freeTierStatus.get()).toBeNull()
    const inflight = refreshFreeTierStatus(oldGateway, undefined, 'conn-old')

    resetFreeTierStatus()
    resolveOld(status({ notices: [notice({ id: 'stale-from-null', placement: 'limit_card' })] }))
    await inflight

    expect($freeTierStatus.get()).toBeNull()
    expect($freeTierNotices.get()).toEqual([])
  })
})
