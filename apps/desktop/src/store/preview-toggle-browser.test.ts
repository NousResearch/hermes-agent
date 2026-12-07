// @vitest-environment jsdom

import { beforeEach, describe, expect, it, vi } from 'vitest'

import { PANE_TOGGLE_REVEAL_EVENT } from '@/components/pane-shell'
import { $narrowOverlayPaneIds } from '@/components/pane-shell/narrow-overlay-state'
import { group } from '@/components/pane-shell/tree/model'
import { $dismissedPanes, $layoutTree, $narrowViewport, isPaneVisible } from '@/components/pane-shell/tree/store'

import { $previewReveal, $previewTabs, closeRightRail, newBrowserTab, openBrowserTab, openPreview, toggleBrowserTab } from './preview'
import { $shellChoice } from './shell-variant'

beforeEach(() => {
  closeRightRail()
  $dismissedPanes.set(new Set())
  $narrowOverlayPaneIds.set(new Set())
  $layoutTree.set(null)
})

describe('toggleBrowserTab', () => {
  it('opens a blank browser when there is no browser tab yet', () => {
    toggleBrowserTab()

    const tabs = $previewTabs.get()

    expect(tabs).toHaveLength(1)
    expect(tabs[0]?.target.url).toBe('about:blank')
  })

  // Close must not cost the page: the TAB survives so the next toggle re-fronts
  // what was showing instead of landing on about:blank.
  it('dismisses the visible browser pane but keeps its tab', () => {
    openBrowserTab()

    const paneId = `preview-tile:${$previewTabs.get()[0]?.id}`

    // The shape watchPreviewTiles maintains: the mirrored pane in the tree,
    // fronted in its zone.
    $layoutTree.set(group([paneId, 'workspace'], { active: paneId, id: 'g-main' }))
    expect(isPaneVisible(paneId)).toBe(true)

    toggleBrowserTab()

    expect($previewTabs.get()).toHaveLength(1)
    expect(isPaneVisible(paneId)).toBe(false)
  })

  it('re-fronts the existing page instead of blanking it', () => {
    openPreview({ kind: 'url', label: 'Example', source: 'https://example.com', url: 'https://example.com' })

    // Browser away (no tree, pane not on screen): the toggle brings it back.
    toggleBrowserTab()

    const tabs = $previewTabs.get()

    expect(tabs).toHaveLength(1)
    expect(tabs[0]?.target.url).toBe('https://example.com')
  })

  it('reveals a hidden Browser sheet even when its pane is still active in the layout', () => {
    const shell = $shellChoice.get()
    const narrow = $narrowViewport.get()

    try {
      $shellChoice.set(true)
      $narrowViewport.set(true)
      const url = 'https://example.com/details'
      openPreview({ kind: 'url', label: 'Example', source: url, url })

      const tab = $previewTabs.get()[0]!
      const paneId = `preview-tile:${tab.id}`
      $layoutTree.set(group([paneId, 'workspace'], { active: paneId, id: 'g-main' }))
      const previousReveal = $previewReveal.get()!

      toggleBrowserTab()

      expect($previewReveal.get()).toEqual({ id: tab.id, seq: previousReveal.seq + 1 })
      expect($previewTabs.get()).toEqual([tab])
      expect($dismissedPanes.get().has(paneId)).toBe(false)
    } finally {
      $shellChoice.set(shell)
      $narrowViewport.set(narrow)
    }
  })

  it('closes the displayed Browser sheet when the layout has a different tab active', () => {
    const shell = $shellChoice.get()
    const narrow = $narrowViewport.get()
    const revealListener = vi.fn()

    try {
      $shellChoice.set(true)
      $narrowViewport.set(true)
      const url = 'https://example.com/details'
      openPreview({ kind: 'url', label: 'Example', source: url, url })
      newBrowserTab()

      const [first, second] = $previewTabs.get()
      const firstPane = `preview-tile:${first!.id}`
      const secondPane = `preview-tile:${second!.id}`
      $layoutTree.set(group([firstPane, secondPane], { active: secondPane, id: 'g-main' }))
      $narrowOverlayPaneIds.set(new Set([firstPane, secondPane]))
      window.addEventListener(PANE_TOGGLE_REVEAL_EVENT, revealListener)

      toggleBrowserTab()

      expect(revealListener).toHaveBeenCalledExactlyOnceWith(
        expect.objectContaining({ detail: { id: firstPane, mode: 'close' } })
      )
      expect($previewTabs.get()).toEqual([first, second])

      $narrowOverlayPaneIds.set(new Set())
      toggleBrowserTab()
      expect($previewReveal.get()?.id).toBe(first!.id)
    } finally {
      window.removeEventListener(PANE_TOGGLE_REVEAL_EVENT, revealListener)
      $narrowOverlayPaneIds.set(new Set())
      $shellChoice.set(shell)
      $narrowViewport.set(narrow)
    }
  })

  it('leaves other preview tabs alone', () => {
    openPreview({ kind: 'file', label: 'notes.md', source: '/work/notes.md', url: 'file:///work/notes.md' })
    toggleBrowserTab()

    const tabs = $previewTabs.get()

    expect(tabs).toHaveLength(2)
    expect(tabs.map(tab => tab.target.url)).toContain('file:///work/notes.md')
  })
})
