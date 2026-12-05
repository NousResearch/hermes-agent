import { readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useMediaImage } from './use-media-image'

// Regression for #74564 (landscape preview width) and HADESK-133 (viewport-fit
// preview height):
// - Width stays at 40rem so 16:9 stacked landscape sets span most of the
//   message column on desktop viewports.
// - Height tracks the dynamic viewport height (<= 50dvh) with a lower floor
//   and a 26.25rem ceiling so 1:1 square and 9:16 portrait images fit wholly
//   between the sticky prompt and the composer dock instead of overflowing at
//   70vh/40rem, while clicking still expands meaningfully into ImageLightbox.
describe('inline image preview envelope (#74564, HADESK-133)', () => {
  const stylesheet = readFileSync(resolve(dirname(fileURLToPath(import.meta.url)), '../styles.css'), 'utf8')

  beforeEach(() => {
    vi.stubGlobal('window', { hermesDesktop: {} })
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  const maxWidth = Number(stylesheet.match(/--image-preview-max-width:\s*([\d.]+)rem/)?.[1])

  const heightMatch = stylesheet.match(
    /--image-preview-height:\s*clamp\(([\d.]+)rem,\s*(?:([\d.]+)d?vh|calc\(var\(--vsq\)\s*\*\s*([\d.]+)\)),\s*([\d.]+)rem\)/
  )

  const floor = heightMatch ? Number(heightMatch[1]) : Number.NaN
  const vhPercent = heightMatch ? (heightMatch[2] ? Number(heightMatch[2]) : Number(heightMatch[3]) * 0.5) : Number.NaN
  const ceiling = heightMatch ? Number(heightMatch[4]) : Number.NaN

  it('preserves full 40rem landscape width on standard desktop viewports (#74564)', () => {
    expect(maxWidth).not.toBeNaN()
    expect(heightMatch).not.toBeNull()

    // Keep the widened #74564 preview width (> old 34rem).
    expect(maxWidth).toBeGreaterThanOrEqual(40)

    // At a 1280x800 desktop viewport (50rem tall), a 16:9 frame must still
    // reach the full preview max-width (height * 16/9 >= maxWidth).
    const desktopViewportRem = 800 / 16
    const desktopHeightRem = Math.min(ceiling, Math.max(floor, (desktopViewportRem * vhPercent) / 100))

    expect((desktopHeightRem * 16) / 9).toBeGreaterThanOrEqual(maxWidth)
  })

  it('bounds preview height to fit within the chat viewport (HADESK-133)', () => {
    expect(heightMatch).not.toBeNull()

    // Viewport-height scaling stays at or below 50dvh so square and portrait
    // previews fit between the sticky prompt and the composer dock.
    expect(vhPercent).toBeGreaterThan(0)
    expect(vhPercent).toBeLessThanOrEqual(50)

    // Floor stays low enough for short desktop windows (e.g. 1280x600) to
    // shrink instead of locking at the old 26.25rem floor.
    expect(floor).toBeGreaterThan(0)
    expect(floor).toBeLessThanOrEqual(16.25)

    // Ceiling grows above the floor on tall monitors without reaching the old
    // 40rem cap that matched the lightbox height inline.
    expect(ceiling).toBeGreaterThan(floor)
    expect(ceiling).toBeLessThanOrEqual(26.25)
  })

  it('keeps the natural-size cap so a small image is never upscaled', () => {
    const { result } = renderHook(() => useMediaImage('/home/user/out/shot.png', 16 / 9, { width: 640, height: 360 }))

    expect(String(result.current.frameStyle?.width)).toContain('640px')
  })

  it('emits viewport-height and max-width constraints for portrait, square, and landscape ratios', () => {
    for (const ratio of [9 / 16, 1, 16 / 9]) {
      const { result } = renderHook(() => useMediaImage(`/home/user/out/ratio-${ratio}.png`, ratio))
      const width = String(result.current.frameStyle?.width)

      expect(width).toContain('var(--image-preview-height)')
      expect(width).toContain('var(--image-preview-max-width)')
      expect(width).toContain('100%')
    }
  })
})
