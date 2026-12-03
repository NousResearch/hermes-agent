// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { $sidebarStatusFilter } from '@/store/layout'
import { $portalDensity, installPortalDensityAttribute, setPortalDensity } from '@/store/portal-density'
import type { SessionDotState } from '@/store/session-dot-state'
import { makeSessionInfo } from '@/test/session-info'

import {
  activeQuickFilterId,
  applyAttentionQuickFilter,
  computeAttentionFilterCounts,
  PortalDensityFilterStrip
} from './portal-density-filter-strip'
import { filterPortalSessions } from './portal-session-filter'

const SESSIONS = [
  makeSessionInfo({ id: 's-attn' }),
  makeSessionInfo({ id: 's-work' }),
  makeSessionInfo({ id: 's-bg' }),
  makeSessionInfo({ id: 's-delegate' }),
  makeSessionInfo({ id: 's-unread' }),
  makeSessionInfo({ id: 's-idle' })
]

const DOT_STATES: Record<string, SessionDotState> = {
  's-attn': 'needs-input',
  's-work': 'working',
  's-bg': 'background',
  's-delegate': 'delegating',
  's-unread': 'unread',
  's-idle': 'idle'
}

beforeEach(() => {
  $sidebarStatusFilter.set([])
  setPortalDensity('comfortable')
  delete window.document.documentElement.dataset.portalDensity
})

afterEach(() => {
  cleanup()
  $sidebarStatusFilter.set([])
  setPortalDensity('comfortable')
  delete window.document.documentElement.dataset.portalDensity
})

describe('PortalDensityFilterStrip (Pro density attention filters)', () => {
  it('computes accurate bucket counts, folding background/delegating/stalled into active', () => {
    expect(computeAttentionFilterCounts(SESSIONS, DOT_STATES)).toEqual({
      all: 6,
      needsInput: 1,
      working: 3,
      unread: 1
    })
  })

  it('toggles $sidebarStatusFilter cleanly, filters sessions, and exposes aria-pressed + role=group', () => {
    render(<PortalDensityFilterStrip dotStates={DOT_STATES} sessions={SESSIONS} />)

    const group = screen.getByRole('group', { name: 'Quick session filters' })
    const allBtn = screen.getByRole('button', { name: /All\s*6/ })
    const attnBtn = screen.getByRole('button', { name: /Attention\s*1/ })
    const activeBtn = screen.getByRole('button', { name: /Active\s*3/ })
    const unreadBtn = screen.getByRole('button', { name: /Unread\s*1/ })

    expect(group).toBeTruthy()
    expect(allBtn.getAttribute('aria-pressed')).toBe('true')
    expect(attnBtn.getAttribute('aria-pressed')).toBe('false')

    fireEvent.click(attnBtn)
    expect($sidebarStatusFilter.get()).toEqual(['needs-input'])
    expect(attnBtn.getAttribute('aria-pressed')).toBe('true')
    expect(allBtn.getAttribute('aria-pressed')).toBe('false')
    expect(filterPortalSessions(SESSIONS, $sidebarStatusFilter.get(), DOT_STATES).map(s => s.id)).toEqual(['s-attn'])

    fireEvent.click(activeBtn)
    expect($sidebarStatusFilter.get()).toEqual(['working'])
    expect(activeBtn.getAttribute('aria-pressed')).toBe('true')
    expect(filterPortalSessions(SESSIONS, $sidebarStatusFilter.get(), DOT_STATES).map(s => s.id)).toEqual([
      's-work',
      's-bg',
      's-delegate'
    ])

    // Clicking the already-active bucket resets back to All.
    fireEvent.click(activeBtn)
    expect($sidebarStatusFilter.get()).toEqual([])
    expect(allBtn.getAttribute('aria-pressed')).toBe('true')

    fireEvent.click(unreadBtn)
    expect($sidebarStatusFilter.get()).toEqual(['unread'])
    expect(filterPortalSessions(SESSIONS, $sidebarStatusFilter.get(), DOT_STATES).map(s => s.id)).toEqual(['s-unread'])

    fireEvent.click(allBtn)
    expect($sidebarStatusFilter.get()).toEqual([])
    expect(allBtn.getAttribute('aria-pressed')).toBe('true')
  })

  it('clears active quick-filter pill when multiple status buckets are selected externally', () => {
    expect(activeQuickFilterId([])).toBe('all')
    expect(activeQuickFilterId(['needs-input'])).toBe('needs-input')
    expect(activeQuickFilterId(['needs-input', 'working'])).toBeNull()

    applyAttentionQuickFilter('needs-input')
    expect($sidebarStatusFilter.get()).toEqual(['needs-input'])
    applyAttentionQuickFilter('all')
    expect($sidebarStatusFilter.get()).toEqual([])
  })

  it('supports roving ArrowLeft/ArrowRight/Home/End keyboard navigation across pills', () => {
    render(<PortalDensityFilterStrip dotStates={DOT_STATES} sessions={SESSIONS} />)

    const allBtn = screen.getByRole('button', { name: /All\s*6/ })
    const attnBtn = screen.getByRole('button', { name: /Attention\s*1/ })
    const unreadBtn = screen.getByRole('button', { name: /Unread\s*1/ })

    allBtn.focus()
    expect(window.document.activeElement).toBe(allBtn)

    fireEvent.keyDown(allBtn, { key: 'ArrowRight' })
    expect(window.document.activeElement).toBe(attnBtn)

    fireEvent.keyDown(attnBtn, { key: 'End' })
    expect(window.document.activeElement).toBe(unreadBtn)

    fireEvent.keyDown(unreadBtn, { key: 'Home' })
    expect(window.document.activeElement).toBe(allBtn)

    fireEvent.keyDown(allBtn, { key: 'ArrowLeft' })
    expect(window.document.activeElement).toBe(unreadBtn)
  })
})

describe('Pro density switching independence from theme', () => {
  it('mirrors compact density onto data-portal-density independently of active theme or mode', () => {
    const root = window.document.documentElement
    const teardown = installPortalDensityAttribute(root)

    try {
      for (const theme of ['portal', 'precision-studio', 'noir', 'nous']) {
        root.dataset.hermesTheme = theme
        setPortalDensity('compact')
        expect($portalDensity.get()).toBe('compact')
        expect(root.dataset.portalDensity).toBe('compact')
        expect(root.dataset.hermesTheme).toBe(theme)

        setPortalDensity('comfortable')
        expect(root.dataset.portalDensity).toBeUndefined()
        expect(root.dataset.hermesTheme).toBe(theme)
      }
    } finally {
      teardown()
    }
  })
})
