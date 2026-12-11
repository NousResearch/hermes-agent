// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { RootTooltipProvider } from '@/components/ui/tooltip'
import { en } from '@/i18n/en'
import {
  $sidebarOrdering,
  $sidebarShowArchived,
  $sidebarStatusFilter,
  setSidebarOrdering,
  setSidebarShowArchived
} from '@/store/layout'
import {
  $portalSidebarGrouping,
  DEFAULT_PORTAL_SIDEBAR_GROUPING,
  setPortalSidebarGrouping
} from '@/store/portal-sidebar-grouping'
import { $sessions } from '@/store/session'
import type { SessionDotState } from '@/store/session-dot-state'
import { resetSidebarMessagingStateForTests } from '@/store/sidebar-messaging'
import { stubMenuDomApis } from '@/test/jsdom'
import { makeSessionInfo } from '@/test/session-info'

import { PortalActiveFilterBar, PortalFilterMenu, resetPortalSidebarFilters } from './portal-filter-menu'
import { filterPortalSessions, sortPortalSessions } from './portal-session-filter'

beforeEach(() => {
  stubMenuDomApis()
  $sessions.set([])
  resetSidebarMessagingStateForTests()
  resetPortalSidebarFilters()
})

afterEach(() => {
  cleanup()
  resetSidebarMessagingStateForTests()
  resetPortalSidebarFilters()
})

function openMenu() {
  fireEvent.pointerDown(screen.getByRole('button', { name: en.sidebar.filter.filters }), {
    button: 0,
    ctrlKey: false
  })
}

describe('portal-session-filter (HADESK-247)', () => {
  const s1 = makeSessionInfo({
    actual_cost_usd: 0.05,
    id: 's1',
    input_tokens: 100,
    last_active: 300,
    output_tokens: 50,
    started_at: 100
  })
  const s2 = makeSessionInfo({
    actual_cost_usd: 0.5,
    id: 's2',
    input_tokens: 5000,
    last_active: 200,
    output_tokens: 1000,
    started_at: 250
  })
  const s3 = makeSessionInfo({
    actual_cost_usd: 0.01,
    id: 's3',
    input_tokens: 10,
    last_active: 100,
    output_tokens: 5,
    started_at: 50
  })
  const dots: Record<string, SessionDotState> = { s1: 'idle', s2: 'unread', s3: 'working' }

  it('filters sessions by selected status buckets (folding background/stalled into working)', () => {
    expect(filterPortalSessions([s1, s2, s3], [], dots).map(s => s.id)).toEqual(['s1', 's2', 's3'])
    expect(filterPortalSessions([s1, s2, s3], ['unread', 'working'], dots).map(s => s.id)).toEqual(['s2', 's3'])
    expect(
      filterPortalSessions([s1, s2, s3], ['working'], { s1: 'background', s2: 'idle', s3: 'stalled' }).map(s => s.id)
    ).toEqual(['s1', 's3'])
  })

  it('sorts sessions by created, status, tokens, and cost while preserving drag order on updated', () => {
    expect(sortPortalSessions([s1, s2, s3], 'created', dots).map(s => s.id)).toEqual(['s2', 's1', 's3'])
    expect(sortPortalSessions([s1, s2, s3], 'status', dots).map(s => s.id)).toEqual(['s3', 's2', 's1'])
    expect(sortPortalSessions([s1, s2, s3], 'tokens', dots).map(s => s.id)).toEqual(['s2', 's1', 's3'])
    expect(sortPortalSessions([s1, s2, s3], 'cost', dots).map(s => s.id)).toEqual(['s2', 's1', 's3'])
    expect(
      sortPortalSessions([s1, s2, s3], 'updated', dots, { at: 500_000, ids: ['s3', 's1', 's2'] }).map(s => s.id)
    ).toEqual(['s3', 's1', 's2'])
  })
})

describe('PortalFilterMenu & PortalActiveFilterBar (HADESK-247)', () => {
  it('sets sort order, status filters, and archived toggle while updating the active bar and resetting cleanly', async () => {
    render(
      <RootTooltipProvider>
        <PortalFilterMenu />
        <PortalActiveFilterBar />
      </RootTooltipProvider>
    )

    const toggle = screen.getByRole('button', { name: en.sidebar.filter.filters })
    expect(toggle.getAttribute('data-active')).toBeNull()
    expect(screen.queryByRole('status')).toBeNull()

    openMenu()
    fireEvent.click(await screen.findByRole('menuitemradio', { name: en.sidebar.filter.created }))
    expect($sidebarOrdering.get()).toBe('created')

    fireEvent.click(await screen.findByRole('menuitemcheckbox', { name: en.sidebar.filter.unread }))
    expect($sidebarStatusFilter.get()).toEqual(['unread'])

    fireEvent.click(await screen.findByRole('menuitemcheckbox', { name: en.sidebar.filter.archived }))
    fireEvent.keyDown(document.activeElement ?? document.body, { key: 'Escape' })
    expect(toggle.getAttribute('data-active')).toBe('true')
    const bar = screen.getByRole('status')
    expect(bar.textContent).toContain(en.sidebar.filter.archived)
    expect(bar.textContent).toContain(en.sidebar.filter.unread)
    expect(bar.textContent).toContain(en.sidebar.filter.created)
    fireEvent.click(screen.getByRole('button', { name: en.sidebar.filter.resetToDefaults }))
    expect($sidebarOrdering.get()).toBe('updated')
    expect($sidebarStatusFilter.get()).toEqual([])
    expect($sidebarShowArchived.get()).toBe(false)
    expect(toggle.getAttribute('data-active')).toBeNull()
    expect(screen.queryByRole('status')).toBeNull()
  })

  it('hides Cost ordering until at least one loaded session reports spend', async () => {
    render(
      <RootTooltipProvider>
        <PortalFilterMenu />
      </RootTooltipProvider>
    )

    openMenu()
    expect(screen.queryByRole('menuitemradio', { name: en.sidebar.filter.cost })).toBeNull()

    $sessions.set([makeSessionInfo({ actual_cost_usd: 0.25, id: 'paid' })])
    expect(await screen.findByRole('menuitemradio', { name: en.sidebar.filter.cost })).toBeTruthy()
  })

  it('keeps reset reachable from the active bar even when set externally', () => {
    setSidebarOrdering('tokens')
    setSidebarShowArchived(true)

    render(
      <RootTooltipProvider>
        <PortalFilterMenu />
        <PortalActiveFilterBar />
      </RootTooltipProvider>
    )

    expect(screen.getByRole('button', { name: en.sidebar.filter.filters }).getAttribute('data-active')).toBe('true')
    fireEvent.click(screen.getByRole('button', { name: en.sidebar.filter.resetToDefaults }))
    expect($sidebarOrdering.get()).toBe('updated')
    expect($sidebarShowArchived.get()).toBe(false)
  })

  it('switches per-agent grouping in the menu, shows it in the active bar, and resets to project', async () => {
    render(
      <RootTooltipProvider>
        <PortalFilterMenu />
        <PortalActiveFilterBar />
      </RootTooltipProvider>
    )

    const toggle = screen.getByRole('button', { name: en.sidebar.filter.filters })
    expect($portalSidebarGrouping.get()).toBe(DEFAULT_PORTAL_SIDEBAR_GROUPING)
    expect(toggle.getAttribute('data-active')).toBeNull()

    openMenu()
    const noneOption = await screen.findByRole('menuitemradio', { name: en.settings.config.none })
    fireEvent.click(noneOption)
    expect($portalSidebarGrouping.get()).toBe('none')

    fireEvent.keyDown(noneOption, { key: 'Escape' })
    expect(toggle.getAttribute('data-active')).toBe('true')
    const bar = screen.getByRole('status')
    expect(bar.textContent).toContain(`${en.sidebar.filter.grouping}: ${en.settings.config.none}`)

    fireEvent.click(screen.getByRole('button', { name: en.sidebar.filter.resetToDefaults }))
    expect($portalSidebarGrouping.get()).toBe('project')
    expect(toggle.getAttribute('data-active')).toBeNull()
    expect(screen.queryByRole('status')).toBeNull()
  })

  it('treats externally set date or status grouping as customized until reset', () => {
    setPortalSidebarGrouping('status')

    render(
      <RootTooltipProvider>
        <PortalFilterMenu />
        <PortalActiveFilterBar />
      </RootTooltipProvider>
    )

    expect(screen.getByRole('button', { name: en.sidebar.filter.filters }).getAttribute('data-active')).toBe('true')
    expect(screen.getByRole('status').textContent).toContain(
      `${en.sidebar.filter.grouping}: ${en.sidebar.filter.status}`
    )
    fireEvent.click(screen.getByRole('button', { name: en.sidebar.filter.resetToDefaults }))
    expect($portalSidebarGrouping.get()).toBe('project')
  })

  it('treats Classic manual ordering as default updated in Redesign without showing a phantom bar or wiping it on reset', () => {
    setSidebarOrdering('manual')

    render(
      <RootTooltipProvider>
        <PortalFilterMenu />
        <PortalActiveFilterBar />
      </RootTooltipProvider>
    )

    expect(screen.getByRole('button', { name: en.sidebar.filter.filters }).getAttribute('data-active')).toBeNull()
    expect(screen.queryByRole('status')).toBeNull()
    resetPortalSidebarFilters()
    expect($sidebarOrdering.get()).toBe('manual')
  })
})
