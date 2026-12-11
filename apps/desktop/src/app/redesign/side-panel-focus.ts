import { atom } from 'nanostores'

import { $globalNavCollapsed, setGlobalNavCollapsed } from '@/store/global-nav'
import { $sidebarOpen, setSidebarOpen } from '@/store/layout'

export const SIDE_PANEL_FOCUS_WIDTH_PROPERTY = '--developer-tool-panel-focus-width'
export const SIDE_PANEL_FOCUS_DEFAULT_WIDTH =
  'clamp(38rem, 64vw, calc(100vw - var(--portal-rail-reserve, 5rem) - 22vw))'

interface FocusSnapshot {
  globalNavCollapsed: boolean
  sidebarOpen: boolean
}

/** Ephemeral (session-only) focus mode for Portal's right side panel so rich software plugins
 *  (pen.dev canvas, Browser, Review, IDE tools) can claim ~65% of the window in one click
 *  and losslessly restore the user's prior sidebar, nav-rail, and panel-width state. */
export const $sidePanelFocused = atom<boolean>(false)

let priorSnapshot: FocusSnapshot | null = null

const resolveRoot = (root?: HTMLElement): HTMLElement | null =>
  root ?? (typeof document !== 'undefined' ? document.documentElement : null)

export function enterSidePanelFocus(root?: HTMLElement): boolean {
  if ($sidePanelFocused.get()) {
    return false
  }

  priorSnapshot = {
    globalNavCollapsed: $globalNavCollapsed.get(),
    sidebarOpen: $sidebarOpen.get()
  }

  $sidePanelFocused.set(true)

  const target = resolveRoot(root)

  if (target) {
    target.style.setProperty(SIDE_PANEL_FOCUS_WIDTH_PROPERTY, SIDE_PANEL_FOCUS_DEFAULT_WIDTH)
    target.dataset.sidePanelFocus = 'true'
  }

  setSidebarOpen(false)
  setGlobalNavCollapsed(true)

  return true
}

export function exitSidePanelFocus(root?: HTMLElement): boolean {
  if (!$sidePanelFocused.get()) {
    return false
  }

  const snapshot = priorSnapshot
  priorSnapshot = null
  $sidePanelFocused.set(false)

  const target = resolveRoot(root)

  if (target) {
    target.style.removeProperty(SIDE_PANEL_FOCUS_WIDTH_PROPERTY)
    delete target.dataset.sidePanelFocus
  }

  if (snapshot) {
    setSidebarOpen(snapshot.sidebarOpen)
    setGlobalNavCollapsed(snapshot.globalNavCollapsed)
  }

  return true
}

export function toggleSidePanelFocus(root?: HTMLElement): boolean {
  if ($sidePanelFocused.get()) {
    exitSidePanelFocus(root)

    return false
  }

  enterSidePanelFocus(root)

  return true
}

/** Update the active focus-mode width from a sash drag without overwriting the user's resting
 *  `$developerToolPanelWidth` preference. */
export function setSidePanelFocusWidthPx(widthPx: number, root?: HTMLElement): void {
  if (!$sidePanelFocused.get() || widthPx <= 0) {
    return
  }

  const target = resolveRoot(root)

  if (target) {
    target.style.setProperty(SIDE_PANEL_FOCUS_WIDTH_PROPERTY, `${Math.round(widthPx)}px`)
  }
}

export function resetSidePanelFocusForTests(root?: HTMLElement): void {
  priorSnapshot = null
  $sidePanelFocused.set(false)

  const target = resolveRoot(root)

  if (target) {
    target.style.removeProperty(SIDE_PANEL_FOCUS_WIDTH_PROPERTY)
    delete target.dataset.sidePanelFocus
  }
}
