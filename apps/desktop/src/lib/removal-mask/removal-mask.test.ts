import { describe, expect, it } from 'vitest'

import { exportRemovalMask, resolveRemovalMaskSupport } from './capability'
import { readExifOrientation } from './exif'
import { createMaskDocument, type MaskAction, maskReducer, rasterizeMask } from './mask'
import {
  displaySize,
  displayToOriginal,
  type ExifOrientation,
  originalToDisplay,
  type Size
} from './orientation'
import { decodeStoredPng } from './png'

// --- Synthetic fixture: a 40x24 "photo" whose pixel values encode their own
// original coordinates, plus independent bitmap rotations (no point math), so
// the geometry under test is checked against a second implementation.
const ORIGINAL: Size = { height: 24, width: 40 }

type Bitmap = { data: number[]; h: number; w: number }

const at = (b: Bitmap, x: number, y: number) => b.data[y * b.w + x]
const build = (w: number, h: number, f: (x: number, y: number) => number): Bitmap => ({
  data: Array.from({ length: w * h }, (_, i) => f(i % w, Math.floor(i / w))),
  h,
  w
})
const rotCW = (b: Bitmap) => build(b.h, b.w, (x, y) => at(b, y, b.h - 1 - x))
const flipH = (b: Bitmap) => build(b.w, b.h, (x, y) => at(b, b.w - 1 - x, y))
const flipV = (b: Bitmap) => build(b.w, b.h, (x, y) => at(b, x, b.h - 1 - y))

const DISPLAY_OPS: Record<ExifOrientation, (b: Bitmap) => Bitmap> = {
  1: b => b,
  2: flipH,
  3: b => rotCW(rotCW(b)),
  4: flipV,
  5: b => flipH(rotCW(b)),
  6: rotCW,
  7: b => flipV(rotCW(b)),
  8: b => rotCW(rotCW(rotCW(b)))
}

const photo = build(ORIGINAL.width, ORIGINAL.height, (x, y) => y * ORIGINAL.width + x)

/** Minimal JPEG header carrying only an EXIF Orientation tag. */
function jpegWithOrientation(orientation: number, little: boolean): Uint8Array {
  const tiff = little
    ? [0x49, 0x49, 0x2a, 0, 8, 0, 0, 0, 1, 0, 0x12, 0x01, 3, 0, 1, 0, 0, 0, orientation, 0, 0, 0, 0, 0, 0, 0]
    : [0x4d, 0x4d, 0, 0x2a, 0, 0, 0, 8, 0, 1, 0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, orientation, 0, 0, 0, 0, 0, 0]
  const app1 = [0x45, 0x78, 0x69, 0x66, 0, 0, ...tiff]
  const len = app1.length + 2

  return Uint8Array.from([0xff, 0xd8, 0xff, 0xe1, len >> 8, len & 0xff, ...app1, 0xff, 0xda, 0, 2])
}

const ORIENTATIONS: ExifOrientation[] = [1, 2, 3, 4, 5, 6, 7, 8]

describe('orientation geometry', () => {
  it.each(ORIENTATIONS)('display pixel centres map to the original pixel shown there (orientation %i)', o => {
    const shown = DISPLAY_OPS[o](photo)
    const size = displaySize(ORIGINAL, o)
    expect([shown.w, shown.h]).toEqual([size.width, size.height])

    for (let y = 0; y < shown.h; y++) {
      for (let x = 0; x < shown.w; x++) {
        const p = displayToOriginal({ x: x + 0.5, y: y + 0.5 }, ORIGINAL, o)
        expect(at(photo, Math.floor(p.x), Math.floor(p.y))).toBe(at(shown, x, y))
        expect(originalToDisplay(p, ORIGINAL, o)).toEqual({ x: x + 0.5, y: y + 0.5 })
      }
    }
  })

  it('reads EXIF orientation in both byte orders and defaults to 1', () => {
    expect(readExifOrientation(jpegWithOrientation(6, true))).toBe(6)
    expect(readExifOrientation(jpegWithOrientation(8, false))).toBe(8)
    expect(readExifOrientation(Uint8Array.from([0x89, 0x50, 0x4e, 0x47]))).toBe(1)
    expect(readExifOrientation(jpegWithOrientation(6, true).subarray(0, 14))).toBe(1)
  })

  // Chromium (measured) rotates PNG for an eXIf chunk ahead of IDAT, but not after it, and
  // never rotates WebP for its EXIF chunk: report exactly what the browser displays.
  it.each(ORIENTATIONS)('reads PNG eXIf the way Chromium applies it (orientation %i)', o => {
    const tiff = jpegWithOrientation(o, o % 2 === 0).subarray(12, -4)
    const chunk = (type: string, data: ArrayLike<number>) => {
      const n = data.length

      return [n >>> 24, (n >> 16) & 0xff, (n >> 8) & 0xff, n & 0xff, ...[...type].map(c => c.charCodeAt(0)), ...Array.from(data), 0, 0, 0, 0]
    }
    const png = (...chunks: number[][]) => Uint8Array.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, ...chunks.flat()])
    const ihdr = chunk('IHDR', new Array(13).fill(0))
    const idat = chunk('IDAT', [0])

    expect(readExifOrientation(png(ihdr, chunk('eXIf', tiff), idat, chunk('IEND', [])))).toBe(o)
    expect(readExifOrientation(png(ihdr, idat, chunk('eXIf', tiff), chunk('IEND', [])))).toBe(1)

    const exif = chunk('EXIF', tiff).slice(0, -4) // RIFF chunk: no CRC, little-endian size below
    const n = tiff.length
    exif.splice(0, 8, ...[...'EXIF'].map(c => c.charCodeAt(0)), n & 0xff, (n >> 8) & 0xff, 0, 0)
    const webp = [...'RIFF'].map(c => c.charCodeAt(0)).concat([0, 0, 0, 0], [...'WEBPVP8X'].map(c => c.charCodeAt(0)), exif)
    expect(readExifOrientation(Uint8Array.from(webp))).toBe(1)
  })
})

describe('removal brush on a rotated photo', () => {
  const orientation = readExifOrientation(jpegWithOrientation(6, true))
  // Displayed 24 wide x 40 tall. "Object" occupies display rect x 6..14, y 10..20.
  const ring: MaskAction[] = [
    { mode: 'add', point: { x: 6, y: 10 }, radius: 1.5, type: 'begin' },
    { point: { x: 14, y: 10 }, type: 'extend' },
    { point: { x: 14, y: 20 }, type: 'extend' },
    { type: 'commit' }
  ]
  const second: MaskAction[] = [
    { mode: 'add', point: { x: 14, y: 20 }, radius: 1.5, type: 'begin' },
    { point: { x: 6, y: 20 }, type: 'extend' },
    { point: { x: 6, y: 10 }, type: 'extend' },
    { type: 'commit' }
  ]
  const run = (actions: MaskAction[], from = createMaskDocument(ORIGINAL, orientation)) =>
    actions.reduce(maskReducer, from)

  it('stores strokes in original space and undo removes exactly one stroke', () => {
    const one = run(ring)
    const both = run(second, one)
    expect(both.strokes).toHaveLength(2)
    // Display (6,10) on orientation 6 is original (10, 24-6).
    expect(both.strokes[0].points[0]).toEqual({ x: 10, y: 18 })
    expect(both.strokes[1].points.at(-1)).toEqual({ x: 10, y: 18 })

    const undone = maskReducer(both, { type: 'undo' })
    expect(undone.strokes).toEqual(one.strokes)
    expect(Array.from(rasterizeMask(undone))).toEqual(Array.from(rasterizeMask(one)))
    expect(undone.redo).toEqual([both.strokes[1]])

    const redone = maskReducer(undone, { type: 'redo' })
    expect(redone.strokes).toEqual(both.strokes)
    // A fresh stroke after undo drops the redo branch.
    expect(run(ring, undone).redo).toEqual([])
  })

  it('exports a lossless original-space mask that matches the brushed display area', () => {
    const doc = run(second, run(ring))
    const mask = rasterizeMask(doc)

    const out = exportRemovalMask(doc, 'alpha-transparent')
    expect([out.width, out.height, out.space]).toEqual([40, 24, 'original'])
    const decoded = decodeStoredPng(out.png)
    expect(decoded.channels).toBe(4)
    // Binary alpha only: 0 = remove, 255 = keep; RGB never carries data.
    const selected = Array.from({ length: mask.length }, (_, i) => {
      expect([0, 255]).toContain(decoded.data[i * 4 + 3])
      expect(decoded.data[i * 4] | decoded.data[i * 4 + 1] | decoded.data[i * 4 + 2]).toBe(0)

      return decoded.data[i * 4 + 3] === 0
    })
    expect(selected.map(Number)).toEqual(Array.from(mask))
    expect(out.coveredPixels).toBe(selected.filter(Boolean).length)
    expect(out.coveredPixels).toBeGreaterThan(0)

    // Every covered original pixel, viewed on screen, sits on the brushed ring.
    const shown = DISPLAY_OPS[orientation](build(40, 24, (x, y) => mask[y * 40 + x]))

    for (let y = 0; y < shown.h; y++) {
      for (let x = 0; x < shown.w; x++) {
        const cx = x + 0.5
        const cy = y + 0.5
        // Distance from the pixel centre to the display-space rectangle outline.
        const dx = Math.max(6 - cx, 0, cx - 14)
        const dy = Math.max(10 - cy, 0, cy - 20)
        const inside = dx === 0 && dy === 0
        const edge = inside ? Math.min(cx - 6, 14 - cx, cy - 10, 20 - cy) : Math.hypot(dx, dy)
        expect(at(shown, x, y) === 1).toBe(edge <= 1.5)
      }
    }
  })
})

describe('erase strokes', () => {
  it('clear earlier coverage and undoing the erase restores it exactly', () => {
    const painted = [
      { mode: 'add', point: { x: 2, y: 12 }, radius: 2, type: 'begin' },
      { point: { x: 38, y: 12 }, type: 'extend' },
      { type: 'commit' }
    ] satisfies MaskAction[]
    const erased = [
      { mode: 'erase', point: { x: 20, y: 12 }, radius: 3, type: 'begin' },
      { type: 'commit' }
    ] satisfies MaskAction[]
    const a = painted.reduce(maskReducer, createMaskDocument(ORIGINAL, 1))
    const b = erased.reduce(maskReducer, a)
    expect(rasterizeMask(a)[12 * 40 + 20]).toBe(1)
    expect(rasterizeMask(b)[12 * 40 + 20]).toBe(0)
    expect(rasterizeMask(b)[12 * 40 + 5]).toBe(1)
    expect(Array.from(rasterizeMask(maskReducer(b, { type: 'undo' })))).toEqual(Array.from(rasterizeMask(a)))
  })
})

describe('capability gate', () => {
  it('enables only an explicit, known mask declaration', () => {
    expect(resolveRemovalMaskSupport(undefined)).toEqual({ enabled: false, reason: 'not-declared' })
    expect(resolveRemovalMaskSupport(null)).toEqual({ enabled: false, reason: 'not-declared' })
    expect(resolveRemovalMaskSupport(true)).toEqual({ enabled: false, reason: 'not-declared' })
    expect(resolveRemovalMaskSupport({ format: 'luma-white' })).toEqual({ enabled: false, reason: 'unknown-format' })
    expect(resolveRemovalMaskSupport({ format: 'alpha-transparent', max_pixels: 16_000_000 })).toEqual({
      enabled: true,
      format: 'alpha-transparent',
      maxPixels: 16_000_000
    })
    expect(resolveRemovalMaskSupport({ format: 'alpha-transparent', max_pixels: -1 })).toMatchObject({ maxPixels: null })
  })
})
