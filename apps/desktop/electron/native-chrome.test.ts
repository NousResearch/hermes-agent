import { describe, expect, it } from 'vitest'

import {
  MAC_LIGHTS_HEIGHT,
  MAC_LIGHTS_WIDTH,
  NATIVE_CHROME_GAP,
  NATIVE_OVERLAY_FALLBACK_WIDTH,
  nativeChromeGeometry
} from './native-chrome'

describe('nativeChromeGeometry (HADESK-303)', () => {
  it('clears all reservations in fullscreen on every platform', () => {
    for (const platform of ['mac', 'windows', 'linux', 'wslg'] as const) {
      expect(
        nativeChromeGeometry({
          buttonPosition: { x: 11, y: 23 },
          fullscreen: true,
          platform,
          titlebarHeight: 60,
          zoomFactor: 0.75
        })
      ).toEqual({ end: 0, start: 0, top: 0 })
    }
  })

  it('scales macOS traffic-light clearance inversely with zoomFactor so zoomed-out rails never collide', () => {
    const pos = { x: 11, y: 23 }
    const at100 = nativeChromeGeometry({ buttonPosition: pos, platform: 'mac', titlebarHeight: 60, zoomFactor: 1 })
    expect(at100).toEqual({
      end: 0,
      start: pos.x + MAC_LIGHTS_WIDTH + NATIVE_CHROME_GAP,
      top: pos.y + MAC_LIGHTS_HEIGHT + NATIVE_CHROME_GAP
    })

    // At 75% zoom, physical 77px right edge requires ceil(77 / 0.75) = 103 CSS px to keep 100% clear.
    const at75 = nativeChromeGeometry({ buttonPosition: pos, platform: 'mac', titlebarHeight: 60, zoomFactor: 0.75 })
    expect(at75.start).toBe(Math.ceil((pos.x + MAC_LIGHTS_WIDTH + NATIVE_CHROME_GAP) / 0.75))
    expect(at75.top).toBe(Math.ceil((pos.y + MAC_LIGHTS_HEIGHT + NATIVE_CHROME_GAP) / 0.75))
    expect(at75.start * 0.75).toBeGreaterThanOrEqual(pos.x + MAC_LIGHTS_WIDTH + NATIVE_CHROME_GAP)
    expect(at75.top * 0.75).toBeGreaterThanOrEqual(pos.y + MAC_LIGHTS_HEIGHT + NATIVE_CHROME_GAP)

    // At 125% zoom, CSS reservation shrinks cleanly while preserving exact physical clearance.
    const at125 = nativeChromeGeometry({ buttonPosition: pos, platform: 'mac', titlebarHeight: 60, zoomFactor: 1.25 })
    expect(at125.start * 1.25).toBeGreaterThanOrEqual(pos.x + MAC_LIGHTS_WIDTH + NATIVE_CHROME_GAP)
  })

  it('scales Windows and Linux caption button width inversely with zoomFactor while keeping WSLg in CSS px', () => {
    const win75 = nativeChromeGeometry({ platform: 'windows', titlebarHeight: 60, zoomFactor: 0.75 })
    expect(win75).toEqual({ end: Math.ceil(NATIVE_OVERLAY_FALLBACK_WIDTH / 0.75), start: 0, top: 60 })
    expect(win75.end * 0.75).toBeGreaterThanOrEqual(NATIVE_OVERLAY_FALLBACK_WIDTH)

    const linux80 = nativeChromeGeometry({ platform: 'linux', titlebarHeight: 60, zoomFactor: 0.8 })
    expect(linux80.end).toBe(Math.ceil(NATIVE_OVERLAY_FALLBACK_WIDTH / 0.8))

    const wslg75 = nativeChromeGeometry({ platform: 'wslg', titlebarHeight: 60, zoomFactor: 0.75 })
    expect(wslg75).toEqual({ end: NATIVE_OVERLAY_FALLBACK_WIDTH, start: 0, top: 60 })
  })

  it('guards against invalid or non-positive zoomFactor values', () => {
    const pos = { x: 11, y: 23 }
    expect(nativeChromeGeometry({ buttonPosition: pos, platform: 'mac', titlebarHeight: 60, zoomFactor: 0 })).toEqual(
      nativeChromeGeometry({ buttonPosition: pos, platform: 'mac', titlebarHeight: 60, zoomFactor: 1 })
    )
    expect(nativeChromeGeometry({ buttonPosition: pos, platform: 'mac', titlebarHeight: 60, zoomFactor: Number.NaN })).toEqual(
      nativeChromeGeometry({ buttonPosition: pos, platform: 'mac', titlebarHeight: 60, zoomFactor: 1 })
    )
  })
})
