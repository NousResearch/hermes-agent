import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { togglePaneReveal } from '@/components/pane-shell'
import { group } from '@/components/pane-shell/tree/model'
import { NarrowOverlays } from '@/components/pane-shell/tree/renderer/narrow-overlays'
import {
  $layoutTree,
  $narrowViewport,
  declareDefaultTree,
  watchContributedPanes
} from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { $previewTabs, closeRightRail, newBrowserTab, openPreview, toggleBrowserTab } from '@/store/preview'
import { $shellChoice } from '@/store/shell-variant'
import { stubResizeObserver } from '@/test/jsdom'

import { watchPreviewTiles } from './preview-tile'

vi.mock('./right-rail/preview', () => ({ PreviewTilePane: () => null }))
vi.mock('./right-rail/preview-console-store', () => ({ forgetPreviewConsole: () => undefined }))

beforeAll(() => {
  stubResizeObserver()
  registry.register({
    area: 'panes',
    data: { placement: 'main', uncloseable: true },
    id: 'workspace',
    render: () => null,
    title: 'workspace'
  })
  watchContributedPanes()
  watchPreviewTiles()
})

beforeEach(() => {
  $shellChoice.set(true)
  declareDefaultTree(group(['workspace'], { active: 'workspace', id: 'grp-main' }))
  $narrowViewport.set(true)
})

afterEach(() => {
  cleanup()
  closeRightRail()
  $narrowViewport.set(false)
  $layoutTree.set(null)
  $shellChoice.set(null)
})

const overlay = () => globalThis.document.querySelector<HTMLElement>('[data-narrow-overlay]')

describe('narrow Browser sheet restoration', () => {
  it.each(['Escape', 'outside tap', 'shortcut'])('restores the tab selected in the sheet after %s', dismissal => {
    render(<NarrowOverlays />)
    act(() => {
      const url = 'https://example.com/details'
      openPreview({ kind: 'url', label: 'Example', source: url, url })
      newBrowserTab()
    })
    const [first, second] = $previewTabs.get()
    const firstPane = `preview-tile:${first!.id}`
    const secondPane = `preview-tile:${second!.id}`
    act(() => togglePaneReveal(secondPane, 'open'))
    expect(overlay()?.dataset.narrowOverlay).toBe(secondPane)

    const tab = globalThis.document.querySelector<HTMLElement>(`[data-narrow-overlay-tab="${firstPane}"]`)
    expect(tab).not.toBeNull()
    fireEvent.pointerDown(tab!, { button: 0 })
    expect(overlay()?.dataset.narrowOverlay).toBe(firstPane)

    if (dismissal === 'Escape') {
      fireEvent.keyDown(window, { key: 'Escape' })
    } else if (dismissal === 'shortcut') {
      act(() => toggleBrowserTab())
    } else {
      const backdrop = globalThis.document.querySelector<HTMLElement>('[data-narrow-overlay-backdrop]')!
      expect(backdrop).not.toBeNull()
      fireEvent.pointerDown(backdrop, { button: 0, pointerId: 1 })
      fireEvent.pointerUp(backdrop, { button: 0, pointerId: 1 })
    }
    expect(overlay()).toBeNull()

    act(() => toggleBrowserTab())
    expect(overlay()?.dataset.narrowOverlay).toBe(firstPane)
    expect($previewTabs.get().map(tab => tab.id)).toEqual([first!.id, second!.id])
  })
})
