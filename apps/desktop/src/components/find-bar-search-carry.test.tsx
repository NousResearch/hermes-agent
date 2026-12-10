import { act, cleanup, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, useNavigate } from 'react-router'
import { afterEach, describe, expect, it } from 'vitest'

import { FindBar } from '@/components/find-bar'
import { I18nProvider } from '@/i18n'
import { $findInPage, carryFindQuery, closeFindBar } from '@/store/find-in-page'

// A sidebar search hit opens its chat with the searched words highlighted; any
// other way of opening a chat leaves the find bar closed.
function renderShell() {
  let navigateRef: ReturnType<typeof useNavigate> | undefined

  function CaptureNavigate() {
    navigateRef = useNavigate()

    return null
  }

  const view = render(
    <MemoryRouter initialEntries={['/session-a']}>
      <I18nProvider configClient={null} initialLocale="en">
        <CaptureNavigate />
        <div data-chat-surface="" data-testid="surface">
          <p>an older chat about zanzibar</p>
        </div>
        <FindBar />
      </I18nProvider>
    </MemoryRouter>
  )

  const surface = screen.getByTestId('surface')

  // Mirrors the real open: the route flips first, the transcript paints later.
  const open = async (sessionId: string, transcript: string) => {
    act(() => {
      surface.innerHTML = ''
      void navigateRef?.(`/${sessionId}`)
    })
    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 30))
      surface.innerHTML = `<p>${transcript}</p>`
    })
  }

  return { ...view, open, surface }
}

afterEach(() => {
  act(() => closeFindBar())
  cleanup()
})

describe('FindBar search-hit carry', () => {
  it('opens the chat a search hit named with its query highlighted once the transcript renders', async () => {
    const { open, surface } = renderShell()

    carryFindQuery('zanzibar', 'session-b')
    await open('session-b', 'We sailed to Zanzibar last spring.')

    await waitFor(() => expect($findInPage.get()).toMatchObject({ active: true, query: 'zanzibar', matchCount: 1 }))
    expect(screen.getByRole<HTMLInputElement>('searchbox').value).toBe('zanzibar')
    expect(surface.querySelector('mark.find-hit')?.textContent).toBe('Zanzibar')
  })

  it('leaves the find bar closed when a chat opens any other way', async () => {
    const { open, surface } = renderShell()

    // A search-hit click elsewhere followed by an ordinary open replaces the carry.
    carryFindQuery('zanzibar', 'session-c')
    carryFindQuery('', 'session-b')
    await open('session-b', 'We sailed to Zanzibar last spring.')
    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 60))
    })

    expect($findInPage.get().active).toBe(false)
    expect(screen.queryByRole('search')).toBeNull()
    expect(surface.querySelector('mark.find-hit')).toBeNull()
  })
})
