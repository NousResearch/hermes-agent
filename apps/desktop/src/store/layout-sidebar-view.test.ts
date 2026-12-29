// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import {
  $sidebarGrouping,
  $sidebarOrdering,
  $sidebarRowMeta,
  $sidebarShowAllSessions,
  $sidebarViewCustomized,
  cycleSidebarGrouping,
  resetSidebarView,
  setSidebarGrouping,
  setSidebarOrdering,
  setSidebarShowAllSessions,
  SIDEBAR_GROUPING_ORDER,
  type SidebarGrouping,
  toggleSidebarRowMeta,
  toggleSidebarStatusFilter
} from './layout'
import { $showAllProfiles } from './profile'

beforeEach(() => {
  $showAllProfiles.set(false)
  resetSidebarView()
})

describe('a view saved before the cost option was removed', () => {
  it.each([
    { saved: ['cost'], shown: ['preview', 'updated'] },
    { saved: ['cost', 'tokens'], shown: ['tokens'] },
    { saved: [], shown: [] }
  ])('orders by recency and shows $shown for $saved', async ({ saved, shown }) => {
    window.localStorage.setItem('hermes.desktop.sidebarSortKey', 'cost')
    window.localStorage.setItem('hermes.desktop.sidebarRowMeta', JSON.stringify(saved))
    vi.resetModules()

    const layout = await import('./layout')

    layout.$sidebarOrdering.listen(() => {})
    expect(layout.$sidebarOrdering.get()).toBe('updated')
    expect(layout.$sidebarRowMeta.get()).toEqual(shown)
  })
})

describe('the sidebar as it ships', () => {
  it('remembers expanded project previews across grouping changes and clears them on reset', () => {
    expect($sidebarShowAllSessions.get()).toBe(false)
    setSidebarGrouping('project')
    setSidebarShowAllSessions(true)
    setSidebarGrouping('date')

    expect($sidebarShowAllSessions.get()).toBe(true)
    expect($sidebarViewCustomized.get()).toBe(true)
    expect(window.localStorage.getItem('hermes.desktop.sidebarShowAllSessions')).toBe('true')

    resetSidebarView()

    expect($sidebarShowAllSessions.get()).toBe(false)
    expect($sidebarViewCustomized.get()).toBe(false)
    expect(window.localStorage.getItem('hermes.desktop.sidebarShowAllSessions')).toBe('false')
  })

  it('offers no reset until something actually moves off the defaults', () => {
    expect($sidebarViewCustomized.get()).toBe(false)

    toggleSidebarRowMeta('tokens')

    expect($sidebarViewCustomized.get()).toBe(true)
  })

  it('is what reset puts back — every knob, not just the filters', () => {
    setSidebarGrouping('project')
    setSidebarOrdering('tokens')
    toggleSidebarRowMeta('updated')
    toggleSidebarRowMeta('tokens')
    toggleSidebarStatusFilter('working')

    resetSidebarView()

    expect($sidebarGrouping.get()).toBe('date')
    expect($sidebarOrdering.get()).toBe('updated')
    expect($sidebarRowMeta.get()).toEqual(['preview', 'updated'])
    expect($sidebarViewCustomized.get()).toBe(false)
  })

  it('ships by date in the all-profiles scope too, and resets back to it', () => {
    $showAllProfiles.set(true)
    setSidebarGrouping('profile')

    resetSidebarView()

    expect($sidebarGrouping.get()).toBe('date')
    expect($sidebarViewCustomized.get()).toBe(false)
  })

  it('resets the scope the user is not looking at, so flipping the rail cannot restore it', () => {
    setSidebarGrouping('status')
    $showAllProfiles.set(true)
    setSidebarGrouping('profile')

    resetSidebarView()
    $showAllProfiles.set(false)

    expect($sidebarGrouping.get()).toBe('date')
  })

  it('turns all-profiles on when the user groups by profile, since that is the ask', () => {
    setSidebarGrouping('profile')

    expect($showAllProfiles.get()).toBe(true)
    expect($sidebarGrouping.get()).toBe('profile')
  })

  it('visits every grouping once per lap and comes back to where it started', () => {
    const start = $sidebarGrouping.get()
    const visited: SidebarGrouping[] = []

    for (let step = 0; step < SIDEBAR_GROUPING_ORDER.length; step++) {
      cycleSidebarGrouping()
      visited.push($sidebarGrouping.get())

      if ($sidebarGrouping.get() === 'profile') {
        expect($showAllProfiles.get()).toBe(true)
      }
    }

    expect(new Set(visited)).toEqual(new Set(SIDEBAR_GROUPING_ORDER))
    expect($sidebarGrouping.get()).toBe(start)
  })
})
