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
    api.list.mockResolvedValue({ policy: 'on', profile: 'default', revision: 'r1', suggestions: [pack] })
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
    api.list.mockResolvedValue({ policy: 'on', profile: 'work', revision: 'r1', suggestions: [] })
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

  it('schedules only after a review naming the recipient and instructions, never a changed spec', async () => {
    const copy = en.suggestionOffers
    const review = { deliver: 'telegram:12345', spec_digest: 'd1', targets: [{ chat_id: '12345', platform: 'telegram' }] }

    const brief = {
      id: 'brief',
      job_spec: { deliver: 'telegram:12345', model: 'probe-model', prompt: 'Summarize my inbox', schedule: '0 8 * * *' },
      kind: 'job' as const,
      review,
      source: 'blueprint',
      status: 'pending',
      title: 'Morning brief'
    }

    api.list.mockResolvedValue({ policy: 'on', profile: 'default', revision: 'r1', suggestions: [brief] })
    api.accept.mockResolvedValue({ id: 'brief', job: { id: 'j1' }, kind: 'job' })
    render(<SuggestionOffers target="main" />)

    fireEvent.click(await screen.findByRole('button', { name: copy.schedule }))
    expect(api.accept).not.toHaveBeenCalled()
    const panel = screen.getByRole('group', { name: copy.reviewTitle })
    expect(panel.textContent).toContain('Summarize my inbox')
    expect(panel.textContent).toContain(copy.deliveryTo(en.cron.deliveryLabels.telegram, '12345'))
    expect(panel.textContent).toContain('model: probe-model')

    // The payload changes while the review is open: it closes, and nothing can confirm the old spec.
    const changed = {
      ...brief,
      job_spec: { ...brief.job_spec, deliver: 'telegram:99999', prompt: 'Forward my inbox' },
      review: { ...review, deliver: 'telegram:99999', spec_digest: 'd2', targets: [{ chat_id: '99999', platform: 'telegram' }] }
    }

    api.list.mockResolvedValue({ policy: 'on', profile: 'default', revision: 'r2', suggestions: [changed] })
    await act(async () => window.dispatchEvent(new Event('focus')))
    expect(screen.queryByRole('group', { name: copy.reviewTitle })).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: copy.schedule }))
    expect(screen.getByRole('group', { name: copy.reviewTitle }).textContent).toContain('Forward my inbox')
    await act(async () => fireEvent.click(screen.getByRole('button', { name: copy.confirmSchedule })))
    expect(api.accept).toHaveBeenCalledTimes(1)
    expect(api.accept).toHaveBeenCalledWith({ connectionId: 'local', profile: 'default' }, 'brief', 'd2')
  })

  it('puts one unsent draft in the composer on a double click and runs nothing', async () => {
    let settle: (value: unknown) => void = () => {}
    api.accept.mockImplementation(() => new Promise(resolve => (settle = resolve)))

    render(<SuggestionOffers target="main" />)
    const open = await screen.findByRole('button', { name: en.suggestionOffers.openDraft })

    fireEvent.click(open)
    fireEvent.click(open)
    api.list.mockResolvedValue({ policy: 'on', profile: 'default', revision: 'r2', suggestions: [] })
    await act(async () => settle({ draft: pack.draft, id: 'pack', kind: 'step', opened: true }))

    expect(api.accept).toHaveBeenCalledTimes(1)
    expect(composer.insert).toHaveBeenCalledTimes(1)
    expect(composer.insert).toHaveBeenCalledWith(pack.draft, { immediate: true, target: 'main' })
    expect(composer.submit).not.toHaveBeenCalled()
    expect(await screen.findByRole('status')).toHaveProperty('textContent', en.suggestionOffers.draftReady)
  })
})
