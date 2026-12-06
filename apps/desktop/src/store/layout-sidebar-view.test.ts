// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest'

import {
  $sidebarAgentsGrouped,
  $sidebarGrouping,
  $sidebarOrdering,
  $sidebarRowMeta,
  $sidebarShowAllSessions,
  $sidebarViewCustomized,
  cycleSidebarGrouping,
  resetSidebarView,
  seedSidebarGroupingFromConfig,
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
    setSidebarOrdering('cost')
    toggleSidebarRowMeta('updated')
    toggleSidebarRowMeta('cost')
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

  it('takes the grouping from Hermes config once, then leaves the user alone', () => {
    seedSidebarGroupingFromConfig('project')

    expect($sidebarAgentsGrouped.get()).toBe(true)

    // The value is re-broadcast on every config refresh; a pick made after the
    // first one is the user's, not the config's.
    setSidebarGrouping('status')
    seedSidebarGroupingFromConfig('project')

    expect($sidebarAgentsGrouped.get()).toBe(false)
    expect($sidebarGrouping.get()).toBe('status')

    // Editing config later is a deliberate act, so it lands again.
    seedSidebarGroupingFromConfig('date')

    expect($sidebarGrouping.get()).toBe('date')
  })

  it('seeds the scope that is not on screen too, since config cannot know', () => {
    seedSidebarGroupingFromConfig('status')
    $showAllProfiles.set(true)

    expect($sidebarGrouping.get()).toBe('status')
  })

  it('ignores a config grouping it does not know, without burning the seed', () => {
    seedSidebarGroupingFromConfig('nonsense')

    expect($sidebarGrouping.get()).toBe('date')

    seedSidebarGroupingFromConfig('project')

    expect($sidebarAgentsGrouped.get()).toBe(true)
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
