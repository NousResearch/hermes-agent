// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as ApiClient from '@/api/client'
import { $guidanceLedger } from '@/store/guidance-ledger'
import { $shellChoice } from '@/store/shell-variant'

import { LandingGreeting } from './starter-ideas'

const BRIEF = 'Read meeting-notes.md and draft a three-bullet summary of its action items.'

const hermesApi = vi.fn()

vi.mock('@/api/client', async importOriginal => ({
  ...(await importOriginal<typeof ApiClient>()),
  hermesApi: (request: { path: string }) => hermesApi(request)
}))

function renderLanding() {
  return render(
    <MemoryRouter>
      <div data-composer-surface-id="surface-1" data-composer-target="main">
        <LandingGreeting target="main" />
      </div>
    </MemoryRouter>
  )
}

const offer = () => screen.queryByRole('region', { name: 'Want a second pair of eyes?' })

beforeEach(() => {
  window.localStorage.clear()
  $shellChoice.set(true)
  hermesApi.mockReset()
  hermesApi.mockResolvedValue({
    messages: [
      { role: 'user', content: BRIEF },
      { role: 'assistant', content: '- Send the budget\n- Book the room\n- Share the deck' }
    ]
  })
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('an optional specialist after a newcomer’s first result', () => {
  it('stays out of the first task: one assistant, no roles', () => {
    $guidanceLedger.set({ renameSplash: 'not_applicable' })
    renderLanding()

    expect(offer()).toBeNull()
    expect(screen.queryByText(/specialist/i)).toBeNull()
  })

  it('offers to bring one in on the next fresh chat, carrying the first brief into the composer', async () => {
    $guidanceLedger.set({ renameSplash: 'not_applicable', finishedTaskChats: ['chat-a'] })
    const inserted = vi.fn()
    const listener = (event: Event) => inserted((event as CustomEvent<{ text: string }>).detail.text)
    window.addEventListener('hermes:composer-insert', listener)
    renderLanding()

    expect(offer()).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Bring in a specialist' }))

    await waitFor(() => expect(inserted).toHaveBeenCalledTimes(1))
    // Nothing is sent for them: the draft waits in the composer, and it carries their own words.
    expect(inserted.mock.calls[0][0]).toContain(BRIEF)
    expect(hermesApi.mock.calls[0][0].path).toContain('/api/sessions/chat-a/messages')
    expect(offer()).toBeNull()
    window.removeEventListener('hermes:composer-insert', listener)
  })

  it('No thanks retires it for good', () => {
    $guidanceLedger.set({ renameSplash: 'not_applicable', finishedTaskChats: ['chat-a'] })
    renderLanding()

    fireEvent.click(screen.getByRole('button', { name: 'No thanks' }))
    expect(offer()).toBeNull()
    cleanup()

    renderLanding()
    expect(offer()).toBeNull()
  })

  it('is never offered to someone who is not new', () => {
    $guidanceLedger.set({ renameSplash: 'seen', finishedTaskChats: ['chat-a'] })
    renderLanding()

    expect(offer()).toBeNull()
  })
})
