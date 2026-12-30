// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { useState } from 'react'
import { afterEach, describe, expect, it } from 'vitest'

import { RootTooltipProvider } from '@/components/ui/tooltip'
import { en } from '@/i18n/en'
import { $unreadFinishedSessionIds } from '@/store/session'
import { $unreadFinishedMarkers } from '@/store/session-unread'

import { PortalSidebarHead, PortalSidebarSearchField, usePortalSidebarSearch } from './portal-sidebar-head'

function SearchHarness() {
  const [newest, setNewest] = useState(false)
  const [query, setQuery] = useState('')
  const search = usePortalSidebarSearch(setQuery)

  return (
    <>
      <PortalSidebarHead search={search} />
      {search.open && (
        <PortalSidebarSearchField
          newest={newest}
          onChange={setQuery}
          onNewestChange={setNewest}
          pending={false}
          query={query}
          search={search}
        />
      )}
      <output data-testid="query">{query}</output>
    </>
  )
}

function mountSearch() {
  render(
    <RootTooltipProvider>
      <SearchHarness />
    </RootTooltipProvider>
  )

  const toggle = screen.getByRole('button', { name: en.sidebar.searchAria })
  fireEvent.click(toggle)
  const input = screen.getByRole('textbox', { name: en.sidebar.searchAria })

  return { input, toggle }
}

afterEach(() => {
  cleanup()
  $unreadFinishedSessionIds.set([])
  $unreadFinishedMarkers.set({})
})

it('switches the order without clearing the search', () => {
  const { input } = mountSearch()
  fireEvent.change(input, { target: { value: 'migration' } })
  const button = screen.getByRole('button', { name: en.catalog.newest })
  expect(button.getAttribute('aria-pressed')).toBe('false')
  fireEvent.click(button)
  expect(button.getAttribute('aria-pressed')).toBe('true')
  expect(screen.getByTestId('query').textContent).toBe('migration')
})

describe('the chats header is the window-drag band', () => {
  it('marks the full header as a drag container and carves its action cluster out', () => {
    render(
      <RootTooltipProvider>
        <SearchHarness />
      </RootTooltipProvider>
    )

    const head = globalThis.document.querySelector<HTMLElement>('.portal-sidebar-head')!
    expect(head.getAttribute('data-window-drag')).toBe('')

    const actions = head.querySelector<HTMLElement>('[data-slot="portal-sidebar-head-actions"]')!
    expect(actions.className).toContain('[-webkit-app-region:no-drag]')
    expect(actions.querySelectorAll('button').length).toBeGreaterThan(0)
  })
})

describe('the sidebar search field', () => {
  it('clears and collapses from ×, returning focus to the search button', () => {
    const { input, toggle } = mountSearch()
    fireEvent.change(input, { target: { value: 'needle' } })
    expect(screen.getByTestId('query').textContent).toBe('needle')
    expect(toggle.getAttribute('aria-expanded')).toBe('true')

    fireEvent.click(screen.getByRole('button', { name: en.ui.search.clear }))

    expect(screen.queryByRole('textbox', { name: en.sidebar.searchAria })).toBeNull()
    expect(screen.getByTestId('query').textContent).toBe('')
    expect(toggle.getAttribute('aria-expanded')).toBe('false')
    expect(globalThis.document.activeElement).toBe(toggle)
  })

  it('clears on the first Escape and puts the field away on the second', () => {
    const { input, toggle } = mountSearch()
    fireEvent.change(input, { target: { value: 'needle' } })

    fireEvent.keyDown(input, { key: 'Escape' })
    expect(screen.getByTestId('query').textContent).toBe('')
    expect(screen.getByRole('textbox', { name: en.sidebar.searchAria })).toBe(input)

    fireEvent.keyDown(input, { key: 'Escape' })
    expect(screen.queryByRole('textbox', { name: en.sidebar.searchAria })).toBeNull()
    expect(globalThis.document.activeElement).toBe(toggle)
  })
})

describe('mark all as read for hidden-agent persisted markers', () => {
  it('surfaces and clears persisted hidden-agent markers even when transient unread ids are empty', () => {
    $unreadFinishedSessionIds.set([])
    $unreadFinishedMarkers.set({ 'ops-bot': ['ops-bot-chat-1'] })

    render(
      <RootTooltipProvider>
        <SearchHarness />
      </RootTooltipProvider>
    )

    const markAll = screen.getByRole('button', { name: en.sidebar.markAllRead })
    act(() => {
      fireEvent.click(markAll)
    })

    expect($unreadFinishedMarkers.get()).toEqual({})
    expect($unreadFinishedSessionIds.get()).toEqual([])
    expect(screen.queryByRole('button', { name: en.sidebar.markAllRead })).toBeNull()
  })
})
