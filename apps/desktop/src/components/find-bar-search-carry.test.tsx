import { act, cleanup, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, useNavigate } from 'react-router'
import { afterEach, describe, expect, it } from 'vitest'

import { FindBar } from '@/components/find-bar'
import { $activeTreeGroup } from '@/components/pane-shell/tree/store'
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
          <header />
          <div data-slot="thread">
            <p>an older chat about zanzibar</p>
          </div>
        </div>
        <div data-tree-group="files">
          <div data-find-scope="preview">a file preview</div>
        </div>
        <FindBar />
      </I18nProvider>
    </MemoryRouter>
  )

  const surface = screen.getByTestId('surface')
  const messages = surface.querySelector('[data-slot="thread"]')!

  // Mirrors the real open: the route flips first, the transcript paints later.
  const open = async (sessionId: string, transcript: string, title = '', question = '') => {
    act(() => {
      messages.innerHTML = ''
      surface.querySelector('header')!.textContent = title
      void navigateRef?.(`/${sessionId}`)
    })
    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 30))
      messages.innerHTML = `<div data-role="user">${question}</div><p>${transcript}</p>`
    })
  }

  return { ...view, open, surface }
}

afterEach(() => {
  act(() => {
    closeFindBar()
    $activeTreeGroup.set(null)
  })
  cleanup()
})

describe('FindBar search-hit carry', () => {
  it('opens the chat a search hit named with its searched words highlighted once the transcript renders', async () => {
    const { open, surface } = renderShell()

    // The user last clicked a file preview; the hit still searches the chat it opens.
    $activeTreeGroup.set('files')
    // The sidebar search matches a quoted phrase or any word; the bar highlights the first the chat shows.
    carryFindQuery('"to zanzibar" ferries', 'session-b')
    await open('session-b', 'We sailed to Zanzibar last spring.')

    await waitFor(() => expect($findInPage.get()).toMatchObject({ active: true, query: 'to zanzibar', matchCount: 1 }))
    expect(screen.getByRole<HTMLInputElement>('searchbox').value).toBe('to zanzibar')
    expect(surface.querySelector('mark.find-hit')?.textContent).toBe('to Zanzibar')
  })

  it('starts at the reply when the chat title and the question have the word too', async () => {
    const { open, surface } = renderShell()

    carryFindQuery('zanzibar', 'session-b')
    await open('session-b', 'We sailed to Zanzibar last spring.', 'Zanzibar trip', 'When were we in Zanzibar?')

    await waitFor(() => expect($findInPage.get()).toMatchObject({ active: true, matchCount: 3 }))
    // Past the find bar's typing debounce, which searches the filled-in words once more.
    await act(async () => await new Promise(resolve => setTimeout(resolve, 600)))
    expect($findInPage.get().matchOrdinal).toBe(3)
    expect(surface.querySelector('mark[data-find-active]')?.closest('p')?.textContent).toMatch(/^We sailed/)
  })

  it('leaves the find bar closed when a chat opens any other way', async () => {
    const { open, surface } = renderShell()
    const settle = () => act(async () => await new Promise(resolve => setTimeout(resolve, 60)))

    // A search-hit click elsewhere followed by an ordinary open replaces the carry.
    carryFindQuery('zanzibar', 'session-c')
    carryFindQuery('', 'session-b')
    await open('session-b', 'Nothing about islands here.')
    // A hit for the chat already open whose words have not rendered, then leaving it some other way.
    carryFindQuery('zanzibar', 'session-b')
    await open('session-d', 'We sailed to Zanzibar last spring.')
    await settle()

    expect($findInPage.get().active).toBe(false)
    expect(screen.queryByRole('search')).toBeNull()
    expect(surface.querySelector('mark.find-hit')).toBeNull()
  })
})
