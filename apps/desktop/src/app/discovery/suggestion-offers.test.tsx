// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { $offerTombstones, $suggestionOffers } from '@/store/suggestion-offers'

const api = vi.hoisted(() => ({
  accept: vi.fn(),
  dismiss: vi.fn(),
  list: vi.fn()
}))

const composer = vi.hoisted(() => ({ focus: vi.fn(), insert: vi.fn(), submit: vi.fn() }))

vi.mock('@/api/cron', () => ({
  acceptCronSuggestion: api.accept,
  dismissCronSuggestion: api.dismiss,
  getCronSuggestions: api.list
}))

vi.mock('@/store/focused-agent', async () => {
  const { atom } = await import('nanostores')

  return { $focusedAgentOwner: atom({ connectionId: 'local', profile: 'default' }) }
})

vi.mock('../chat/composer/focus', () => ({
  requestComposerFocus: composer.focus,
  requestComposerInsert: composer.insert,
  requestComposerSubmit: composer.submit
}))

const { SuggestionOffers } = await import('./suggestion-offers')

const pack = {
  draft: 'Make me a packing list for Lisbon, 3-7 June.',
  id: 'pack',
  kind: 'step' as const,
  source: 'catalog',
  status: 'pending',
  title: 'Plan what to pack'
}

describe('SuggestionOffers', () => {
  beforeEach(() => {
    $suggestionOffers.set({ items: [], owner: null, revision: '', status: 'idle' })
    $offerTombstones.set(new Set())
    api.list.mockResolvedValue({ profile: 'default', revision: 'r1', suggestions: [pack] })
  })

  afterEach(() => {
    cleanup()
    vi.clearAllMocks()
  })

  it('never inserts a late draft into another agent or refreshes the old list over it', async () => {
    const { $focusedAgentOwner } = await import('@/store/focused-agent')
    const owner = $focusedAgentOwner as unknown as { set: (owner: { connectionId: string; profile: string }) => void }
    let settle: (value: unknown) => void = () => {}
    api.accept.mockImplementation(() => new Promise(resolve => (settle = resolve)))
    render(<SuggestionOffers target="main" />)
    fireEvent.click(await screen.findByRole('button', { name: en.suggestionOffers.openDraft }))
    api.list.mockResolvedValue({ profile: 'work', revision: 'r1', suggestions: [] })
    try {
      await act(async () => owner.set({ connectionId: 'local', profile: 'work' }))
      await act(async () => settle({ draft: pack.draft, id: 'pack', kind: 'step', opened: true }))
      expect(composer.insert).not.toHaveBeenCalled()
      expect($suggestionOffers.get().owner).toBe('local::work')
    } finally {
      cleanup()
      owner.set({ connectionId: 'local', profile: 'default' })
    }
  })

  it('puts one unsent draft in the composer on a double click and runs nothing', async () => {
    let settle: (value: unknown) => void = () => {}
    api.accept.mockImplementation(() => new Promise(resolve => (settle = resolve)))

    render(<SuggestionOffers target="main" />)
    const open = await screen.findByRole('button', { name: en.suggestionOffers.openDraft })

    fireEvent.click(open)
    fireEvent.click(open)
    api.list.mockResolvedValue({ profile: 'default', revision: 'r2', suggestions: [] })
    await act(async () => settle({ draft: pack.draft, id: 'pack', kind: 'step', opened: true }))

    expect(api.accept).toHaveBeenCalledTimes(1)
    expect(composer.insert).toHaveBeenCalledTimes(1)
    expect(composer.insert).toHaveBeenCalledWith(pack.draft, { target: 'main' })
    expect(composer.submit).not.toHaveBeenCalled()
    expect(await screen.findByRole('status')).toHaveProperty('textContent', en.suggestionOffers.draftReady)
  })
})
