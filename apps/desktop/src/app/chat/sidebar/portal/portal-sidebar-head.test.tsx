// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { useState } from 'react'
import { afterEach, beforeEach, expect, it } from 'vitest'

import { RootTooltipProvider } from '@/components/ui/tooltip'
import { en } from '@/i18n/en'
import { setSidebarShowArchived } from '@/store/layout'
import { setPortalSidebarStyle } from '@/store/portal-sidebar-style'
import { resetSidebarMessagingStateForTests } from '@/store/sidebar-messaging'
import { stubMenuDomApis } from '@/test/jsdom'

import { resetPortalSidebarFilters } from './portal-filter-menu'
import { PortalSidebarHead, PortalSidebarSearchField, usePortalSidebarSearch } from './portal-sidebar-head'

function Head() {
  const [query, setQuery] = useState('')
  const search = usePortalSidebarSearch(setQuery)

  return (
    <RootTooltipProvider>
      <PortalSidebarHead search={search} />
      {search.open && <PortalSidebarSearchField onChange={setQuery} pending={false} query={query} search={search} />}
    </RootTooltipProvider>
  )
}

const filterButtons = () => screen.queryAllByRole('button', { name: en.sidebar.filter.filters })
const inSearchField = (button: HTMLElement) => Boolean(button.closest('.portal-sidebar-search-row'))

beforeEach(() => {
  stubMenuDomApis()
  resetSidebarMessagingStateForTests()
  resetPortalSidebarFilters()
})

afterEach(() => {
  cleanup()
  setPortalSidebarStyle('cards')
  resetPortalSidebarFilters()
})

it('folds the filter into search on slim and rows, and keeps a narrowed list filter in the header', () => {
  render(<Head />)
  expect(filterButtons().map(inSearchField)).toEqual([false])

  act(() => setPortalSidebarStyle('slim'))
  expect(filterButtons()).toHaveLength(0)

  fireEvent.click(screen.getByRole('button', { name: en.sidebar.searchAria }))
  expect(filterButtons().map(inSearchField)).toEqual([true])

  fireEvent.click(screen.getByRole('button', { name: en.sidebar.searchAria }))
  act(() => setSidebarShowArchived(true))
  expect(filterButtons().map(inSearchField)).toEqual([false])
})

it('shows a calm inline Connecting status inside header actions while a remote saved launch connects, then hides it on open', async () => {
  const { $remoteLaunchActive, _resetRemoteLaunchForTests } = await import('@/store/remote-launch')
  const { setGatewayState } = await import('@/store/session')
  const { $sidebarSnapshotRefreshing } = await import('@/store/sidebar-snapshot')

  try {
    setGatewayState('connecting')
    $sidebarSnapshotRefreshing.set(false)
    $remoteLaunchActive.set(true)
    const { container } = render(<Head />)
    const badge = container.querySelector('[data-slot="sidebar-snapshot-connecting"]')
    expect(badge).not.toBeNull()
    expect(badge?.textContent).toBe(en.shell.gatewayMenu.connecting)
    expect(badge?.getAttribute('role')).toBe('status')
    // Lives inside the fixed-height horizontal actions row so disappearing causes no vertical row shift.
    expect(badge?.closest('[data-slot="portal-sidebar-head-actions"]')).not.toBeNull()

    act(() => {
      $remoteLaunchActive.set(false)
      setGatewayState('open')
    })
    expect(container.querySelector('[data-slot="sidebar-snapshot-connecting"]')).toBeNull()
  } finally {
    $sidebarSnapshotRefreshing.set(false)
    setGatewayState('idle')
    _resetRemoteLaunchForTests()
  }
})
