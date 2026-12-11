import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { $globalNavCollapsed, setGlobalNavCollapsed } from '@/store/global-nav'
import { $sidebarOpen, setSidebarOpen } from '@/store/layout'
import { setPaneWidthOverride } from '@/store/panes'
import { $shellChoice } from '@/store/shell-variant'

import { $developerToolPanelWidth, installDeveloperToolPanelWidth } from './developer-tool-panel'
import {
  $sidePanelFocused,
  enterSidePanelFocus,
  exitSidePanelFocus,
  resetSidePanelFocusForTests,
  SIDE_PANEL_FOCUS_DEFAULT_WIDTH,
  SIDE_PANEL_FOCUS_WIDTH_PROPERTY,
  toggleSidePanelFocus
} from './side-panel-focus'

function createFakeRoot(): HTMLElement {
  const props = new Map<string, string>()
  const dataset: Record<string, string | undefined> = {}

  return {
    dataset,
    style: {
      getPropertyValue: (name: string) => props.get(name) ?? '',
      removeProperty: (name: string) => {
        const prev = props.get(name) ?? ''
        props.delete(name)

        return prev
      },
      setProperty: (name: string, value: string) => {
        props.set(name, value)
      }
    }
  } as unknown as HTMLElement
}

describe('side-panel-focus', () => {
  let root: HTMLElement

  beforeEach(() => {
    root = createFakeRoot()
    resetSidePanelFocusForTests(root)
    setSidebarOpen(true)
    setGlobalNavCollapsed(false)
    $developerToolPanelWidth.set(null)
    $shellChoice.set(true)
  })

  afterEach(() => {
    resetSidePanelFocusForTests(root)
    $developerToolPanelWidth.set(null)
  })

  it('folds the Chats sidebar and collapses the global nav rail on enter, then restores exact prior state on exit', () => {
    expect(enterSidePanelFocus(root)).toBe(true)
    expect($sidePanelFocused.get()).toBe(true)
    expect($sidebarOpen.get()).toBe(false)
    expect($globalNavCollapsed.get()).toBe(true)
    expect(root.dataset.sidePanelFocus).toBe('true')
    expect(root.style.getPropertyValue(SIDE_PANEL_FOCUS_WIDTH_PROPERTY)).toBe(SIDE_PANEL_FOCUS_DEFAULT_WIDTH)

    expect(exitSidePanelFocus(root)).toBe(true)
    expect($sidePanelFocused.get()).toBe(false)
    expect($sidebarOpen.get()).toBe(true)
    expect($globalNavCollapsed.get()).toBe(false)
    expect(root.dataset.sidePanelFocus).toBeUndefined()
    expect(root.style.getPropertyValue(SIDE_PANEL_FOCUS_WIDTH_PROPERTY)).toBe('')
  })

  it('preserves already-collapsed sidebar/rail preferences when restoring from focus mode', () => {
    setSidebarOpen(false)
    setGlobalNavCollapsed(true)

    expect(toggleSidePanelFocus(root)).toBe(true)
    expect($sidePanelFocused.get()).toBe(true)

    expect(toggleSidePanelFocus(root)).toBe(false)
    expect($sidePanelFocused.get()).toBe(false)
    expect($sidebarOpen.get()).toBe(false)
    expect($globalNavCollapsed.get()).toBe(true)
  })

  it('redirects sash resizes to the focus width property without clobbering the resting tool panel width', () => {
    $developerToolPanelWidth.set(420)
    const stop = installDeveloperToolPanelWidth(root)

    try {
      enterSidePanelFocus(root)
      setPaneWidthOverride('files', 920)

      expect($developerToolPanelWidth.get()).toBe(420)
      expect(root.style.getPropertyValue(SIDE_PANEL_FOCUS_WIDTH_PROPERTY)).toBe('920px')

      exitSidePanelFocus(root)
      expect(root.style.getPropertyValue('--developer-tool-panel-width')).toBe('420px')
      expect(root.style.getPropertyValue(SIDE_PANEL_FOCUS_WIDTH_PROPERTY)).toBe('')
    } finally {
      stop()
    }
  })
})
