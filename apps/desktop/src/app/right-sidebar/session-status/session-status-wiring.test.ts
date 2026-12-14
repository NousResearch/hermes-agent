// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { createElement } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { isTool } from '@/app/redesign/developer-tool-panel'
import { ContextUsagePanel } from '@/app/shell/context-usage-panel'
import { $narrowOverlayPaneIds } from '@/components/pane-shell/narrow-overlay-state'
import { $narrowViewport } from '@/components/pane-shell/tree/store'
import { $sessionStatusOpen, SESSION_STATUS_PANE_ID } from '@/store/session-status'
import { toolOpenState } from '@/store/tool-panel-panes'

const tree = vi.hoisted(() => ({ prepare: vi.fn(), reveal: vi.fn(), sheet: vi.fn(), visible: false }))

vi.mock('@/components/pane-shell', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  togglePaneReveal: tree.sheet
}))

vi.mock('@/app/redesign/developer-tool-panel', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  prepareDeveloperToolPanel: tree.prepare
}))

vi.mock('@/components/pane-shell/tree/store', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  isPaneVisible: () => tree.visible,
  revealTreePane: tree.reveal
}))

import { $chatToolPanels } from '@/app/redesign/chat-tool-panel'

import { isSessionStatusVisible, revealSessionStatusPane, toggleSessionStatusPane } from './reveal'

beforeEach(() => {
  $sessionStatusOpen.set(false)
  tree.visible = false
  tree.prepare.mockClear()
  tree.reveal.mockClear()
  tree.sheet.mockClear()
  $narrowViewport.set(false)
  $narrowOverlayPaneIds.set(new Set())
})

afterEach(() => {
  cleanup()
  $narrowViewport.set(false)
  $narrowOverlayPaneIds.set(new Set())
  $sessionStatusOpen.set(false)
})

describe('session-status wiring', () => {
  it('is a tool of the consolidated right panel', () => {
    expect(isTool(SESSION_STATUS_PANE_ID)).toBe(true)
  })

  it('registers its open state under the pane id and defaults closed', () => {
    expect(toolOpenState(SESSION_STATUS_PANE_ID)).toBe(false)
    $sessionStatusOpen.set(true)
    expect(toolOpenState(SESSION_STATUS_PANE_ID)).toBe(true)
  })

  it('reveal opens the store, gathers the panel and reveals the pane', () => {
    revealSessionStatusPane()

    expect($sessionStatusOpen.get()).toBe(true)
    expect(tree.prepare).toHaveBeenCalledWith(SESSION_STATUS_PANE_ID)
    expect(tree.reveal).toHaveBeenCalledWith(SESSION_STATUS_PANE_ID)
  })

  it('toggle reveals when hidden and closes when visible', () => {
    toggleSessionStatusPane()
    expect($sessionStatusOpen.get()).toBe(true)

    tree.visible = true
    toggleSessionStatusPane()
    expect($sessionStatusOpen.get()).toBe(false)
  })

  describe('narrow viewport sheet', () => {
    beforeEach(() => $narrowViewport.set(true))

    it('reveal opens the sheet instead of docking', () => {
      revealSessionStatusPane()

      expect($sessionStatusOpen.get()).toBe(true)
      expect(tree.sheet).toHaveBeenCalledWith(SESSION_STATUS_PANE_ID, 'open')
      expect(tree.reveal).not.toHaveBeenCalled()
      expect(tree.prepare).not.toHaveBeenCalled()
    })

    it('toggle opens when the sheet is closed and closes it when open', () => {
      expect(isSessionStatusVisible()).toBe(false)
      toggleSessionStatusPane()
      expect(tree.sheet).toHaveBeenLastCalledWith(SESSION_STATUS_PANE_ID, 'open')

      $narrowOverlayPaneIds.set(new Set([SESSION_STATUS_PANE_ID]))
      expect(isSessionStatusVisible()).toBe(true)
      toggleSessionStatusPane()
      expect(tree.sheet).toHaveBeenLastCalledWith(SESSION_STATUS_PANE_ID, 'close')
      expect($sessionStatusOpen.get()).toBe(false)
    })

    it('ignores the docked visibility of a hidden-by-viewport pane', () => {
      tree.visible = true
      expect(isSessionStatusVisible()).toBe(false)
    })

    it('treats an inactive zone mate behind another narrow sheet as not visible and reveals it on toggle', () => {
      $narrowOverlayPaneIds.set(new Set(['files', SESSION_STATUS_PANE_ID]))
      expect(isSessionStatusVisible()).toBe(false)

      toggleSessionStatusPane()
      expect(tree.sheet).toHaveBeenLastCalledWith(SESSION_STATUS_PANE_ID, 'open')
    })
  })

  it('persists per chat: stored entries accept the session-status tool', () => {
    expect($chatToolPanels.get()).toBeDefined()
    const raw = JSON.stringify({ chat: ['session-status', 'bogus'] })

    $chatToolPanels.set(JSON.parse(raw))
    expect($chatToolPanels.get().chat).toContain('session-status')
  })

  it('Context Usage popover offers an Open status panel action', () => {
    render(
      createElement(ContextUsagePanel, {
        breakdown: null,
        loading: false,
        usage: { calls: 0, context_max: 1000, context_percent: 10, context_used: 100, input: 0, output: 0, total: 0 }
      })
    )

    fireEvent.click(screen.getByRole('button', { name: 'Open status panel' }))

    expect($sessionStatusOpen.get()).toBe(true)
    expect(tree.reveal).toHaveBeenCalledWith(SESSION_STATUS_PANE_ID)
  })
})
