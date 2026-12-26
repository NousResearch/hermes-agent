import { describe, expect, it } from 'vitest'

import {
  MAC_LIGHTS_HEIGHT,
  MAC_LIGHTS_WIDTH,
  NATIVE_CHROME_GAP,
  nativeChromeGeometry,
  WINDOW_CONTROLS_HEIGHT
} from './native-chrome'
import { OVERLAY_FALLBACK_WIDTH } from './titlebar-overlay-width'

describe('nativeChromeGeometry (HADESK-303)', () => {
  it('clears all reservations in fullscreen on every platform', () => {
    for (const platform of ['mac', 'windows', 'linux', 'wslg'] as const) {
      expect(
        nativeChromeGeometry({
          buttonPosition: { x: 11, y: 23 },
          fullscreen: true,
          platform,
          zoomFactor: 0.75
        })
      ).toEqual({ end: 0, start: 0, top: 0 })
    }
  })

  it('scales macOS traffic-light clearance inversely with zoomFactor so zoomed-out rails never collide', () => {
    const pos = { x: 11, y: 23 }
    const at100 = nativeChromeGeometry({ buttonPosition: pos, platform: 'mac', zoomFactor: 1 })
    expect(at100).toEqual({
      end: 0,
      start: pos.x + MAC_LIGHTS_WIDTH + NATIVE_CHROME_GAP,
      top: pos.y + MAC_LIGHTS_HEIGHT + NATIVE_CHROME_GAP
    })

    // At 75% zoom, physical 77px right edge requires ceil(77 / 0.75) = 103 CSS px to keep 100% clear.
    const at75 = nativeChromeGeometry({ buttonPosition: pos, platform: 'mac', zoomFactor: 0.75 })
    expect(at75.start).toBe(Math.ceil((pos.x + MAC_LIGHTS_WIDTH + NATIVE_CHROME_GAP) / 0.75))
    expect(at75.top).toBe(Math.ceil((pos.y + MAC_LIGHTS_HEIGHT + NATIVE_CHROME_GAP) / 0.75))
    expect(at75.start * 0.75).toBeGreaterThanOrEqual(pos.x + MAC_LIGHTS_WIDTH + NATIVE_CHROME_GAP)
    expect(at75.top * 0.75).toBeGreaterThanOrEqual(pos.y + MAC_LIGHTS_HEIGHT + NATIVE_CHROME_GAP)

    // At 125% zoom, CSS reservation shrinks cleanly while preserving exact physical clearance.
    const at125 = nativeChromeGeometry({ buttonPosition: pos, platform: 'mac', zoomFactor: 1.25 })
    expect(at125.start * 1.25).toBeGreaterThanOrEqual(pos.x + MAC_LIGHTS_WIDTH + NATIVE_CHROME_GAP)
  })

  it('reports the DOM cluster in CSS px on Windows, Linux and WSLg at every zoom', () => {
    for (const platform of ['windows', 'linux', 'wslg'] as const) {
      // The renderer paints the same 138px cluster inside its 6px inset at all zooms; no physical conversion.
      for (const zoomFactor of [0.8, 1, 1.25]) {
        expect(nativeChromeGeometry({ platform, zoomFactor })).toEqual({
          end: OVERLAY_FALLBACK_WIDTH,
          start: 0,
          top: WINDOW_CONTROLS_HEIGHT
        })
      }
    }
  })

  it('keeps the fallback width caller-overridable but still in CSS px', () => {
    expect(nativeChromeGeometry({ overlayFallbackWidth: 120, platform: 'linux', zoomFactor: 0.5 })).toEqual({
      end: 120,
      start: 0,
      top: WINDOW_CONTROLS_HEIGHT
    })
  })

  it('guards against invalid or non-positive zoomFactor values', () => {
    const pos = { x: 11, y: 23 }
    expect(nativeChromeGeometry({ buttonPosition: pos, platform: 'mac', zoomFactor: 0 })).toEqual(
      nativeChromeGeometry({ buttonPosition: pos, platform: 'mac', zoomFactor: 1 })
    )
    expect(nativeChromeGeometry({ buttonPosition: pos, platform: 'mac', zoomFactor: Number.NaN })).toEqual(
      nativeChromeGeometry({ buttonPosition: pos, platform: 'mac', zoomFactor: 1 })
    )
  })
})
