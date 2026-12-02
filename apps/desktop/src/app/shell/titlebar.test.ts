// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import { $touchPointer } from '@/lib/touch-interaction'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import {
  bandEndsAtWindow,
  MACOS_TAHOE_DARWIN_MAJOR,
  PORTAL_RAIL_WIDTH,
  PORTAL_WORKSPACE_INSET_TOP,
  portalBandLeadingInset,
  TITLEBAR_CONTROL_OFFSET_X,
  TITLEBAR_EDGE_INSET,
  TITLEBAR_HEIGHT,
  TITLEBAR_MAC_TRAFFIC_LIGHTS_Y_NUDGE,
  titlebarBandHeight,
  titlebarControlsPosition,
  titlebarControlsYNudge,
  titlebarToolsRightCss,
  TOUCH_TITLEBAR_HEIGHT,
  windowLightsInRail
} from './titlebar'
import { installTitlebarBandProperty, titlebarHeightNow, useTitlebarHeight } from './use-touch-titlebar'

describe('titlebarControlsPosition', () => {
  afterEach(() => vi.restoreAllMocks())

  it('offsets controls from visible traffic lights', () => {
    expect(titlebarControlsPosition({ x: 24, y: 10 }).left).toBe(24 + TITLEBAR_CONTROL_OFFSET_X)
  })

  it('pins to the edge when macOS fullscreen hides traffic lights', () => {
    expect(titlebarControlsPosition({ x: 24, y: 10 }, true).left).toBe(TITLEBAR_EDGE_INSET)
  })

  it('pins to the edge on Windows/Linux where native controls render on the right', () => {
    expect(titlebarControlsPosition(null).left).toBe(TITLEBAR_EDGE_INSET)
  })

  it('does not move macOS tools when the native traffic-light position arrives', () => {
    vi.spyOn(navigator, 'platform', 'get').mockReturnValue('MacIntel')
    expect(titlebarControlsPosition(undefined)).toEqual(titlebarControlsPosition({ x: 12, y: 10 }))
  })

  it.each(['Win32', 'Linux x86_64'])('preserves the previous startup spacing on %s', platform => {
    vi.spyOn(navigator, 'platform', 'get').mockReturnValue(platform)
    expect(titlebarControlsPosition(undefined).left).toBe(24 + TITLEBAR_CONTROL_OFFSET_X)
  })
})

describe('titlebarControlsYNudge', () => {
  it('nudges pre-Tahoe macOS when traffic lights are visible', () => {
    expect(titlebarControlsYNudge({ windowButtonPosition: { x: 24, y: 10 }, darwinMajor: 24 })).toBe(
      TITLEBAR_MAC_TRAFFIC_LIGHTS_Y_NUDGE
    )
  })

  it('stays flat on Tahoe, Windows/Linux, and macOS fullscreen', () => {
    expect(
      titlebarControlsYNudge({ windowButtonPosition: { x: 24, y: 10 }, darwinMajor: MACOS_TAHOE_DARWIN_MAJOR })
    ).toBe('0px')
    expect(titlebarControlsYNudge({ windowButtonPosition: null })).toBe('0px')
    expect(titlebarControlsYNudge({ windowButtonPosition: { x: 24, y: 10 }, isFullscreen: true })).toBe('0px')
  })

  it('nudges while macOS window-button position is still unknown on pre-Tahoe', () => {
    expect(titlebarControlsYNudge({ darwinMajor: 24 })).toBe(TITLEBAR_MAC_TRAFFIC_LIGHTS_Y_NUDGE)
  })
})

describe('titlebarToolsRightCss', () => {
  it('reserves the native overlay width when present', () => {
    expect(titlebarToolsRightCss(144)).toBe('144px')
  })

  it('matches the left edge inset on macOS fullscreen', () => {
    expect(titlebarToolsRightCss(0, { darwinMajor: 25, isFullscreen: true })).toBe(`${TITLEBAR_EDGE_INSET}px`)
  })
})

describe('bandEndsAtWindow', () => {
  it('is false beside native caption buttons and true where the corner is free', () => {
    // Windows, Linux, WSLg: the caption overlay holds the corner.
    expect(bandEndsAtWindow(144)).toBe(false)
    // macOS (lights at the start) and the browser report no overlay.
    expect(bandEndsAtWindow(0)).toBe(true)
  })
})

describe('titlebarBandHeight', () => {
  it('gives the redesign no band (its frame inset) and keeps classic compact (touch: 44px)', () => {
    expect(titlebarBandHeight({ portal: true, touch: false })).toBe(PORTAL_WORKSPACE_INSET_TOP)
    expect(titlebarBandHeight({ portal: true, touch: true })).toBe(PORTAL_WORKSPACE_INSET_TOP)
    expect(titlebarBandHeight({ portal: false, touch: false })).toBe(TITLEBAR_HEIGHT)
    expect(titlebarBandHeight({ portal: false, touch: true })).toBe(TOUCH_TITLEBAR_HEIGHT)
  })

  it('follows a live shell flip in the window band', () => {
    const { result } = renderHook(() => useTitlebarHeight())

    expect(result.current).toBe(PORTAL_WORKSPACE_INSET_TOP)
    act(() => $shellChoice.set(false))
    expect(result.current).toBe(TITLEBAR_HEIGHT)
    act(() => $shellChoice.set(null))
    expect(result.current).toBe(PORTAL_WORKSPACE_INSET_TOP)
  })

  it('publishes the frame inset on the root for body-portalled surfaces, in both shells', () => {
    const root = document.createElement('html')
    const band = () => root.style.getPropertyValue('--titlebar-band-height')
    const stop = installTitlebarBandProperty(root)

    expect(band()).toBe(`${PORTAL_WORKSPACE_INSET_TOP}px`)
    $shellChoice.set(false)
    expect(band()).toBe(`${TITLEBAR_HEIGHT}px`)
    $shellChoice.set(null)
    expect(band()).toBe(`${PORTAL_WORKSPACE_INSET_TOP}px`)
    stop()
  })

  // Main placed the find bar, toast stack and floating HUDs (and pets, floating panes) against the
  // compact 34px band on every host; a touch browser host must not push them down in classic.
  it("keeps classic's body-portalled readers on the compact band under a touch pointer", () => {
    const root = document.createElement('html')
    const stop = installTitlebarBandProperty(root)

    $touchPointer.set(true)
    $shellChoice.set(false)
    expect(root.style.getPropertyValue('--titlebar-band-height')).toBe(`${TITLEBAR_HEIGHT}px`)
    expect(titlebarHeightNow()).toBe(TITLEBAR_HEIGHT)

    $shellChoice.set(null)
    expect(titlebarHeightNow()).toBe(PORTAL_WORKSPACE_INSET_TOP)
    stop()
    $touchPointer.set(false)
  })

  it('reserves the 34px top caption band above the Portal frame on Windows/Linux and clears it in fullscreen or macOS', () => {
    const previousConnection = $connection.get()
    const root = document.createElement('html')
    const stop = installTitlebarBandProperty(root)
    const baseConnection: HermesConnection = {
      baseUrl: 'http://127.0.0.1:9119',
      isFullscreen: false,
      logs: [],
      mode: 'local',
      nativeOverlayWidth: 144,
      token: '',
      windowButtonPosition: null,
      wsUrl: 'ws://127.0.0.1:9119'
    }

    try {
      $connection.set(baseConnection)
      expect(root.style.getPropertyValue('--titlebar-band-height')).toBe(`${TITLEBAR_HEIGHT}px`)
      expect(root.hasAttribute('data-window-controls-bar')).toBe(true)

      $connection.set({ ...baseConnection, isFullscreen: true })
      expect(root.style.getPropertyValue('--titlebar-band-height')).toBe(`${PORTAL_WORKSPACE_INSET_TOP}px`)
      expect(root.hasAttribute('data-window-controls-bar')).toBe(false)

      $connection.set({ ...baseConnection, nativeOverlayWidth: 0, windowButtonPosition: { x: 11, y: 23 } })
      expect(root.style.getPropertyValue('--titlebar-band-height')).toBe(`${PORTAL_WORKSPACE_INSET_TOP}px`)
      expect(root.hasAttribute('data-window-controls-bar')).toBe(false)
    } finally {
      $connection.set(previousConnection)
      stop()
    }
  })
})

describe('portalBandLeadingInset', () => {
  it('starts at x=150 past macOS traffic lights', () => {
    expect(portalBandLeadingInset({ x: 23, y: 23 }, false, true)).toBe(150)
  })

  it('assumes lights on a mac before native state arrives', () => {
    expect(portalBandLeadingInset(undefined, false, true)).toBe(150)
  })

  it('aligns with the content inset, 20px into the frame, on Windows/Linux/web', () => {
    expect(portalBandLeadingInset(null, false, false)).toBe(PORTAL_RAIL_WIDTH + 20)
    expect(portalBandLeadingInset(undefined, false, false)).toBe(PORTAL_RAIL_WIDTH + 20)
  })

  it('aligns with the content inset in macOS fullscreen', () => {
    expect(portalBandLeadingInset({ x: 23, y: 23 }, true, true)).toBe(PORTAL_RAIL_WIDTH + 20)
    expect(portalBandLeadingInset(null, true, true)).toBe(PORTAL_RAIL_WIDTH + 20)
  })

  it('moves in by the rail on a compact window, where the rail has no column', () => {
    expect(portalBandLeadingInset(null, false, false, true)).toBe(20)
    // The lights do not move with the rail: a compact macOS band still starts at 90.
    expect(portalBandLeadingInset({ x: 23, y: 23 }, false, true, true)).toBe(90)
  })

  it('publishes the live start on the root for the band clusters and page toolbars', () => {
    const root = document.createElement('html')
    const start = () => root.style.getPropertyValue('--portal-band-start')
    const stop = installTitlebarBandProperty(root)

    $connection.set({ isFullscreen: false, windowButtonPosition: { x: 23, y: 23 } } as HermesConnection)
    expect(start()).toBe('150px')
    $connection.set({ isFullscreen: true, windowButtonPosition: { x: 23, y: 23 } } as HermesConnection)
    expect(start()).toBe(`${PORTAL_RAIL_WIDTH + 20}px`)
    $connection.set({ isFullscreen: false, windowButtonPosition: null } as HermesConnection)
    expect(start()).toBe(`${PORTAL_RAIL_WIDTH + 20}px`)
    stop()
    $connection.set(null)
  })
})

describe('windowLightsInRail', () => {
  it('holds for macOS traffic lights, reported or assumed before native state arrives', () => {
    expect(windowLightsInRail({ x: 23, y: 23 }, false, true)).toBe(true)
    expect(windowLightsInRail(undefined, false, true)).toBe(true)
  })

  it('is false in fullscreen, on Windows/Linux and in the browser', () => {
    expect(windowLightsInRail({ x: 23, y: 23 }, true, true)).toBe(false)
    expect(windowLightsInRail(null, false, true)).toBe(false)
    expect(windowLightsInRail(undefined, false, false)).toBe(false)
  })
})
