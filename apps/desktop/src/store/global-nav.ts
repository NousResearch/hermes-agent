import { atom, computed } from 'nanostores'

import { $widthClass } from '@/app/redesign/breakpoints'
import { Codecs, persistentAtom } from '@/lib/persisted'

/** Global nav sidebar geometry (HADESK-265 / Figma 2660:22050). */
export const GLOBAL_NAV_DEFAULT_WIDTH = 200
export const GLOBAL_NAV_MIN_WIDTH = 200
export const GLOBAL_NAV_MAX_WIDTH = 320
/** 80px matches Electron window-chrome.ts macOS traffic-light cluster (11px + 58px + 11px) so icons centre at x=40. */
export const GLOBAL_NAV_COLLAPSED_WIDTH = 80
export const GLOBAL_NAV_COLLAPSE_SNAP_PX = 160
export const GLOBAL_NAV_EXPAND_SNAP_PX = 120

export function clampGlobalNavWidth(width: number): number {
  if (!Number.isFinite(width)) {
    return GLOBAL_NAV_DEFAULT_WIDTH
  }

  return Math.round(Math.min(GLOBAL_NAV_MAX_WIDTH, Math.max(GLOBAL_NAV_MIN_WIDTH, width)))
}

/** Remembered expanded width (200–320px), persisted across sessions. */
export const $globalNavWidth = persistentAtom<number>(
  'hermes.desktop.globalNavWidth.v1',
  GLOBAL_NAV_DEFAULT_WIDTH,
  Codecs.json<number>(value => (typeof value === 'number' ? clampGlobalNavWidth(value) : GLOBAL_NAV_DEFAULT_WIDTH))
)

/** Whether the global nav sidebar is collapsed to the 74px icon strip. */
export const $globalNavCollapsed = persistentAtom<boolean>(
  'hermes.desktop.globalNavCollapsed.v1',
  false,
  Codecs.bool
)

/** Live width during a pointer drag, or null when idle. */
export const $globalNavDragWidth = atom<null | number>(null)

/** Effective collapsed state: compact viewports always collapse to the 80px rail without
 *  mutating desktop's persisted `$globalNavCollapsed` preference. */
export const $globalNavEffectiveCollapsed = computed(
  [$globalNavCollapsed, $widthClass],
  (collapsed, widthClass) => collapsed || widthClass === 'compact'
)

/** Effective painted width of the sidebar right now. */
export const $globalNavEffectiveWidth = computed(
  [$globalNavWidth, $globalNavEffectiveCollapsed, $globalNavDragWidth, $widthClass],
  (width, collapsed, dragWidth, widthClass) => {
    if (widthClass === 'compact') {
      return GLOBAL_NAV_COLLAPSED_WIDTH
    }

    if (dragWidth !== null) {
      return Math.round(Math.min(GLOBAL_NAV_MAX_WIDTH, Math.max(GLOBAL_NAV_COLLAPSED_WIDTH, dragWidth)))
    }

    return collapsed ? GLOBAL_NAV_COLLAPSED_WIDTH : clampGlobalNavWidth(width)
  }
)

/** Shared open trigger for the sidebar's 240px Settings popover menu (HADESK-265 §5). */
export const $globalSettingsMenuOpen = atom(false)

export function setGlobalNavWidth(width: number): void {
  $globalNavWidth.set(clampGlobalNavWidth(width))
}

export function setGlobalNavCollapsed(collapsed: boolean): void {
  $globalNavCollapsed.set(collapsed)
}

export function toggleGlobalNavCollapsed(): void {
  $globalNavCollapsed.set(!$globalNavCollapsed.get())
}

export function openGlobalSettingsMenu(): void {
  $globalSettingsMenuOpen.set(true)
}
