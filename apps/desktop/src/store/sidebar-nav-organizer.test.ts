import { describe, expect, it } from 'vitest'

import { registry } from '@/contrib/registry'

import {
  applySidebarNavOrganizer,
  applySidebarNavPrefs,
  moveSidebarNavItem,
  resolveSidebarNavOrganizer,
  SIDEBAR_NAV_ORGANIZER_AREA
} from './sidebar-nav'

const rows = [{ id: 'a' }, { id: 'b' }, { id: 'c' }, { id: 'd' }, { id: 'e' }, { id: 'capabilities' }]

describe('sidebar nav organizer', () => {
  const state = { order: ['d', 'b', 'unknown', 'b'], grouped: ['b', 'e', 'unknown'], expanded: false }

  it('applies organizer after flat prefs, ignoring hidden and stale ids without losing new rows', () => {
    const visible = applySidebarNavPrefs(rows, [
      { area: 'sidebarNav.prefs', id: 'flat', data: { hide: ['e'], order: ['c', 'a'] } }
    ])

    const result = applySidebarNavOrganizer(visible, [
      { area: SIDEBAR_NAV_ORGANIZER_AREA, id: 'first', data: { state, onChange: () => {} } },
      { area: SIDEBAR_NAV_ORGANIZER_AREA, id: 'second', data: { state: { order: [], grouped: [], expanded: true } } }
    ])

    expect(result?.main.map(row => row.id)).toEqual(['d', 'c', 'a', 'capabilities'])
    expect(result?.group.map(row => row.id)).toEqual(['b'])
    expect(result?.expanded).toBe(false)
    expect(applySidebarNavOrganizer(visible, [])).toBeNull()
  })

  it('keeps the same owner after a contribution is disposed and registered again', () => {
    const first = { state: { order: ['b'], grouped: [], expanded: true }, onChange: () => {} }
    const second = { state: { order: ['c'], grouped: [], expanded: true }, onChange: () => {} }
    const disposeZ = registry.register({ area: SIDEBAR_NAV_ORGANIZER_AREA, id: 'z:organizer', data: second })
    const disposeA = registry.register({ area: SIDEBAR_NAV_ORGANIZER_AREA, id: 'a:organizer', data: first })

    try {
      const owner = () => resolveSidebarNavOrganizer(registry.getArea(SIDEBAR_NAV_ORGANIZER_AREA))
      expect(owner()?.data).toBe(first)
      expect(applySidebarNavOrganizer(rows, registry.getArea(SIDEBAR_NAV_ORGANIZER_AREA))?.main[0].id).toBe('b')
      disposeA()
      const disposeReplacement = registry.register({ area: SIDEBAR_NAV_ORGANIZER_AREA, id: 'a:organizer', data: first })

      try {
        expect(owner()?.data).toBe(first)
        expect(applySidebarNavOrganizer(rows, registry.getArea(SIDEBAR_NAV_ORGANIZER_AREA))?.main[0].id).toBe('b')
      } finally {
        disposeReplacement()
      }
    } finally {
      disposeA()
      disposeZ()
    }
  })

  it('moves rows before targets and across groups, keeping the complete order', () => {
    const start = { order: ['a', 'b', 'c', 'd'], grouped: ['c'], expanded: true }
    expect(moveSidebarNavItem(start, ['a', 'b', 'c', 'd'], 'b', 'group', 'c')).toEqual({
      order: ['a', 'b', 'c', 'd'],
      grouped: ['b', 'c'],
      expanded: true
    })
    expect(moveSidebarNavItem(start, ['a', 'b', 'c', 'd'], 'c', 'main', 'a')).toEqual({
      order: ['c', 'a', 'b', 'd'],
      grouped: [],
      expanded: true
    })
    expect(moveSidebarNavItem(start, ['a', 'b', 'c', 'd'], 'd', 'group')).toEqual({
      order: ['a', 'b', 'c', 'd'],
      grouped: ['c', 'd'],
      expanded: true
    })
  })
})
