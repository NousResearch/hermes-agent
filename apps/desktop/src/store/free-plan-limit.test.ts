// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { SubscriptionStateResponse } from '@/app/settings/billing/types'

import { attachFreePlanRecovery } from './free-plan-limit'

const subscriptions = (paid: boolean | null, org = 'blocked-org') =>
  ({
    ok: true,
    logged_in: true,
    org_id: org,
    paid_plan: paid
  }) as SubscriptionStateResponse

const host = () => ({
  current: vi.fn(() => true),
  reload: vi.fn(async () => {}),
  subscription: vi.fn(async () => subscriptions(false))
})

const reset = () => Date.now() / 1000 + 5
const attached: (() => void)[] = []

function mount(key: string, view: Parameters<typeof attachFreePlanRecovery>[1], resetsAt?: number) {
  const binding = attachFreePlanRecovery(key, view, resetsAt, 'blocked-org')
  attached.push(binding.detach)

  return binding.flow
}

beforeEach(() => {
  vi.useFakeTimers()
})
afterEach(() => {
  while (attached.length) {
    attached.pop()?.()
  }

  vi.useRealTimers()
})

describe('one recovery decision per blocked turn', () => {
  it('a paid return wins at the deadline; only an explicit retry reloads once, even in two panes', async () => {
    const a = host()
    const b = host()
    const deadline = reset()
    const flow = mount('paid', a, deadline)
    const other = mount('paid', b, deadline)
    flow.queue()
    expect(other.phase.get()).toBe('queued')
    const result = Promise.withResolvers<SubscriptionStateResponse>()
    a.subscription.mockReturnValue(result.promise)
    window.dispatchEvent(new Event('focus'))
    await vi.advanceTimersByTimeAsync(5000)
    result.resolve(subscriptions(true))
    await Promise.resolve()
    expect(other.phase.get()).toBe('offer')
    expect(a.reload).not.toHaveBeenCalled()
    flow.retry()
    other.retry()
    await Promise.resolve()
    other.retry()
    expect(a.reload).toHaveBeenCalledTimes(1)
    expect(b.reload).not.toHaveBeenCalled()
  })

  it('retains the scheduled send on remount, but only a live same-turn adapter can submit', async () => {
    const a = host()
    const replacement = host()
    const deadline = reset() + 0.000451
    mount('remount', a, deadline).queue()
    attached.pop()?.()
    const flow = mount('remount', replacement, deadline)
    expect(flow.phase.get()).toBe('queued')
    await vi.advanceTimersByTimeAsync(5000)
    expect(replacement.reload).not.toHaveBeenCalled()
    await vi.advanceTimersByTimeAsync(1)
    expect(a.reload).not.toHaveBeenCalled()
    expect(replacement.reload).toHaveBeenCalledTimes(1)
    window.dispatchEvent(new Event('focus'))
    await vi.advanceTimersByTimeAsync(30_000)
    expect(replacement.reload).toHaveBeenCalledTimes(1)
  })

  it('cancel revokes the queued send even while the deadline lookup is in flight', async () => {
    const view = host()
    const flow = mount('cancel', view, reset())
    flow.queue()
    const result = Promise.withResolvers<SubscriptionStateResponse>()
    view.subscription.mockReturnValue(result.promise)
    await vi.advanceTimersByTimeAsync(5000)
    flow.cancel()
    result.resolve(subscriptions(false))
    await Promise.resolve()
    expect(flow.phase.get()).toBe('offer')
    expect(view.reload).not.toHaveBeenCalled()
  })

  it('never schedules an unknown reset; ignores superseded responses and an unrelated paid org', async () => {
    const view = host()
    const slow = Promise.withResolvers<SubscriptionStateResponse>()
    view.subscription.mockReturnValueOnce(slow.promise)
    const flow = mount('unknown-reset', view)
    flow.queue()
    expect(flow.phase.get()).toBe('blocked')
    view.subscription.mockResolvedValue(subscriptions(true, 'other-org'))
    document.dispatchEvent(new Event('visibilitychange'))
    await Promise.resolve()
    slow.resolve(subscriptions(true))
    await Promise.resolve()
    expect(flow.phase.get()).toBe('blocked')
    await vi.advanceTimersByTimeAsync(100_000)
    expect(view.reload).not.toHaveBeenCalled()
    view.subscription.mockResolvedValue(subscriptions(true))
    window.dispatchEvent(new Event('focus'))
    await Promise.resolve()
    expect(flow.phase.get()).toBe('offer')
    view.current.mockReturnValue(false)
    flow.retry()
    expect(view.reload).not.toHaveBeenCalled()
  })

  it('does not infer a paid or free account from the tier catalog without an authoritative verdict', async () => {
    const view = host()
    const data = { ...subscriptions(null), tiers: [{ tier_id: 'plus', tier_order: 2, is_current: true }] }
    view.subscription.mockResolvedValue(data as SubscriptionStateResponse)
    const flow = mount('unconfirmed-plan', view, reset())
    await Promise.resolve()
    expect(flow.phase.get()).toBe('blocked')
    flow.queue()
    await vi.advanceTimersByTimeAsync(5000)
    expect(flow.phase.get()).toBe('offer')
    expect(view.reload).not.toHaveBeenCalled()
  })

  it('cannot spend on a paid or unknown account when the thread was closed through the deadline', async () => {
    const a = host()
    const deadline = reset()
    mount('parked', a, deadline).queue()
    attached.pop()?.()
    await vi.advanceTimersByTimeAsync(6000)
    expect(a.reload).not.toHaveBeenCalled()
    const b = host()
    const flow = mount('parked', b, deadline)
    await Promise.resolve()
    expect(flow.phase.get()).toBe('offer')
    expect(b.reload).not.toHaveBeenCalled()
  })
})
