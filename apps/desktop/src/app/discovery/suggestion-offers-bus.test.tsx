// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { $offerTombstones, $suggestionOffers } from '@/store/suggestion-offers'

import { onComposerInsertRequest } from '../chat/composer/focus'

// The real composer bus (no mock of ../chat/composer/focus): only the backend is faked.
const api = vi.hoisted(() => ({ accept: vi.fn(), dismiss: vi.fn(), list: vi.fn() }))

vi.mock('@/api/cron', () => ({
  acceptCronSuggestion: api.accept,
  dismissCronSuggestion: api.dismiss,
  getCronSuggestions: api.list
}))

vi.mock('@/store/focused-agent', async () => {
  const { atom } = await import('nanostores')

  return { $focusedAgentOwner: atom({ connectionId: 'local', profile: 'default' }) }
})

const { SuggestionOffers } = await import('./suggestion-offers')

const pack = { draft: 'Pack for Lisbon', id: 'pack', kind: 'step' as const, source: 'catalog', status: 'pending', title: 'Pack' }

afterEach(() => {
  vi.useRealTimers()
  cleanup()
  vi.clearAllMocks()
})

it('delivers an opened draft to the composer that asked, not one that took the target before the timer', async () => {
  $suggestionOffers.set({ items: [], owner: null, revision: '', status: 'idle' })
  $offerTombstones.set(new Set())
  api.list.mockResolvedValue({ policy: 'on', profile: 'default', revision: 'r1', suggestions: [pack] })
  let settle: (value: unknown) => void = () => {}
  api.accept.mockImplementation(() => new Promise(resolve => (settle = resolve)))
  const received: string[] = []
  const stopA = onComposerInsertRequest(({ target, text }) => target === 'main' && received.push(`A:${text}`))

  render(<SuggestionOffers target="main" />)
  fireEvent.click(await screen.findByRole('button', { name: en.suggestionOffers.openDraft }))
  vi.useFakeTimers({ toFake: ['setTimeout'] })
  api.list.mockResolvedValue({ policy: 'on', profile: 'default', revision: 'r2', suggestions: [] })
  await act(async () => settle({ draft: pack.draft, id: 'pack', kind: 'step', opened: true }))

  // Chat A's composer unmounts and chat B's subscribes to `main` before any deferred delivery runs.
  stopA()
  const stopB = onComposerInsertRequest(({ target, text }) => target === 'main' && received.push(`B:${text}`))
  vi.runAllTimers()
  stopB()

  expect(received).toEqual([`A:${pack.draft}`])
})
