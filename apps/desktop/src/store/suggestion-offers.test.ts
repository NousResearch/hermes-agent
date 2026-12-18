import { beforeEach, describe, expect, it } from 'vitest'

import { visibleOffers } from '@/lib/suggestion-offers'
import type { CronSuggestion, CronSuggestionList, CronSuggestionPolicy } from '@/types/cron'

import {
  $offerTombstones,
  $suggestionOffers,
  acceptSuggestionOffer,
  dismissSuggestionOffer,
  type OfferApi,
  offerOwnerKey,
  refreshSuggestionOffers
} from './suggestion-offers'

const offer = (id: string, extra: Partial<CronSuggestion> = {}): CronSuggestion => ({
  id,
  kind: 'step',
  source: 'catalog',
  status: 'pending',
  title: `Offer ${id}`,
  draft: `Draft ${id}`,
  dedup_key: `k:${id}`,
  ...extra
})

/** A backend per profile: its list, a revision bumped on every write, and every call it answered. */
function fakeBackend(lists: Record<string, CronSuggestion[]>, policies: Record<string, CronSuggestionPolicy> = {}) {
  const revisions: Record<string, number> = {}
  const calls: string[] = []
  const gates: Array<() => void> = []
  let gated = false

  const snapshot = (profile: string): CronSuggestionList => ({
    policy: policies[profile] ?? 'on',
    profile,
    revision: `2026-12-15T09:00:${String(revisions[profile] ?? 0).padStart(2, '0')}`,
    suggestions: (lists[profile] ?? []).filter(item => item.status === 'pending').map(item => ({ ...item }))
  })

  const write = (profile: string, id: string, status: string) => {
    const item = (lists[profile] ?? []).find(row => row.id === id)

    if (!item) {
      throw new Error('404')
    }

    const was = item.status
    item.status = status
    revisions[profile] = (revisions[profile] ?? 0) + 1

    return was
  }

  const api: OfferApi = {
    accept: async (owner, id) => {
      calls.push(`accept ${owner.profile} ${id}`)
      await Promise.resolve()
      const was = write(owner.profile!, id, 'accepted')

      return { draft: `Draft ${id}`, id, kind: 'step', opened: was === 'pending' }
    },
    dismiss: async (owner, id) => {
      calls.push(`dismiss ${owner.profile} ${id}`)
      write(owner.profile!, id, 'dismissed')

      return { ok: true }
    },
    list: async owner => {
      const answer = snapshot(owner.profile!)

      if (gated) {
        await new Promise<void>(resolve => gates.push(resolve))
      }

      return answer
    }
  }

  return {
    api,
    calls,
    gate: (on: boolean) => (gated = on),
    release: () => gates.splice(0).forEach(open => open())
  }
}

const A = { connectionId: 'local', profile: 'alpha' }
const B = { connectionId: 'local', profile: 'beta' }

const shown = () =>
  visibleOffers($suggestionOffers.get().items, $offerTombstones.get(), $suggestionOffers.get().owner ?? '').shown.map(
    item => item.id
  )

describe('suggestion offers', () => {
  beforeEach(() => {
    $suggestionOffers.set({ items: [], owner: null, revision: '', status: 'idle' })
    $offerTombstones.set(new Set())
  })

  it('shows a profile nothing unless its own setting reads on, even when a delayed allow lands after the switch', async () => {
    const policies: Record<string, CronSuggestionPolicy> = { beta: 'off' }
    const backend = fakeBackend({ alpha: [offer('1')], beta: [offer('2')] }, policies)

    backend.gate(true)
    const late = refreshSuggestionOffers(A, backend.api) // alpha's "on" list, answered after the switch
    backend.gate(false)
    await refreshSuggestionOffers(B, backend.api)
    expect($suggestionOffers.get()).toMatchObject({ items: [], owner: offerOwnerKey(B), status: 'off' })
    backend.release()
    await late
    expect($suggestionOffers.get()).toMatchObject({ items: [], owner: offerOwnerKey(B), status: 'off' })

    // A shown list goes away when its profile turns off; a value that is neither on nor off shows nothing.
    await refreshSuggestionOffers(A, backend.api)
    expect(shown()).toEqual(['1'])
    policies.alpha = 'unavailable'
    await refreshSuggestionOffers(A, backend.api)
    expect($suggestionOffers.get()).toMatchObject({ items: [], status: 'unavailable' })
  })

  it('shows three of five, one per starter, and a dismissal reveals the next without deleting the rest', async () => {
    const backend = fakeBackend({
      alpha: [offer('1'), offer('2', { dedup_key: 'k:1' }), offer('3'), offer('4'), offer('5'), offer('6')]
    })

    await refreshSuggestionOffers(A, backend.api)
    expect(shown()).toEqual(['1', '3', '4'])

    expect(await dismissSuggestionOffer(A, '3', backend.api)).toBe(true)
    expect(shown()).toEqual(['1', '4', '5'])

    const all = visibleOffers($suggestionOffers.get().items, $offerTombstones.get(), offerOwnerKey(A), Infinity)
    expect(all.shown.map(item => item.id)).toEqual(['1', '4', '5', '6'])
  })

  it('keeps a comma id dismissed across a stale reload, only in its own profile, and drops a late list', async () => {
    const backend = fakeBackend({ alpha: [offer('trip,lisbon,1'), offer('x')], beta: [offer('trip,lisbon,1')] })

    await refreshSuggestionOffers(A, backend.api)
    backend.gate(true)
    const stale = refreshSuggestionOffers(A, backend.api) // read before the dismissal lands
    backend.gate(false)
    await dismissSuggestionOffer(A, 'trip,lisbon,1', backend.api)
    expect(shown()).toEqual(['x'])
    backend.release()
    await stale
    expect(shown()).toEqual(['x'])

    // Another profile's copy of the same id is untouched, and a list still in flight for the
    // previous profile never lands after the switch (no flash of alpha's offers on beta).
    backend.gate(true)
    const late = refreshSuggestionOffers(A, backend.api)
    backend.gate(false)
    await refreshSuggestionOffers(B, backend.api)
    backend.release()
    await late
    expect($suggestionOffers.get().owner).toBe(offerOwnerKey(B))
    expect(shown()).toEqual(['trip,lisbon,1'])
    expect(backend.calls.filter(call => call.startsWith('dismiss'))).toEqual(['dismiss alpha trip,lisbon,1'])
  })

  it('opens one draft on a double click and only for the click that accepted it', async () => {
    const backend = fakeBackend({ alpha: [offer('pack')] })

    await refreshSuggestionOffers(A, backend.api)
    const [first, second] = await Promise.all([
      acceptSuggestionOffer(A, 'pack', backend.api),
      acceptSuggestionOffer(A, 'pack', backend.api)
    ])

    expect([first, second].filter(Boolean)).toEqual([{ draft: 'Draft pack', id: 'pack', kind: 'step', opened: true }])
    expect(await acceptSuggestionOffer(A, 'pack', backend.api)).toBeNull()
    expect(shown()).toEqual([])
  })
})
