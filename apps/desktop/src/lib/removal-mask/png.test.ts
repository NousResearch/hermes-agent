import { describe, expect, it } from 'vitest'

import { exportRemovalMask, pngToBase64 } from './capability'
import { createMaskDocument, type MaskAction, maskReducer, rasterizeMask } from './mask'
import { decodeStoredPng, encodePng, type RawImage } from './png'

// The smallest limits a mask upload meets: 4 MB raw file (OpenAI Images edit)
// and an 8 MiB request body for the base64 JSON field (router).
const FILE_LIMIT = 4_000_000
const BODY_LIMIT = 8 * 1024 * 1024

function stroke(doc: ReturnType<typeof createMaskDocument>, radius: number, points: [number, number][]) {
  const [first, ...rest] = points
  const actions: MaskAction[] = [
    { mode: 'add', point: { x: first[0], y: first[1] }, radius, type: 'begin' },
    ...rest.map(([x, y]): MaskAction => ({ point: { x, y }, type: 'extend' })),
    { type: 'commit' }
  ]

  return actions.reduce(maskReducer, doc)
}

describe('mask PNG codec', () => {
  it('packs a brushed 12 MP photo mask under upload limits, losslessly', () => {
    let doc = createMaskDocument({ height: 3024, width: 4032 }, 1)
    doc = stroke(doc, 80, [
      [300, 200],
      [1800, 1400],
      [3700, 2800]
    ])
    const ring = Array.from({ length: 64 }, (_, i): [number, number] => [
      2600 + Math.cos(i / 10) * 600,
      1200 + Math.sin(i / 10) * 600
    ])
    doc = stroke(doc, 45, ring)

    const out = exportRemovalMask(doc, 'alpha-transparent')
    expect(out.png.length).toBeLessThan(FILE_LIMIT)
    expect(pngToBase64(out.png).length).toBeLessThan(BODY_LIMIT)

    const decoded = decodeStoredPng(out.png)
    const mask = rasterizeMask(doc)
    expect([decoded.width, decoded.height, decoded.channels]).toEqual([4032, 3024, 4])
    let mismatches = 0

    for (let i = 0; i < mask.length; i++) {
      const want = mask[i] ? 0 : 255
      const rgb = decoded.data[i * 4] | decoded.data[i * 4 + 1] | decoded.data[i * 4 + 2]
      mismatches += decoded.data[i * 4 + 3] === want && rgb === 0 ? 0 : 1
    }

    expect(mismatches).toBe(0)
    expect(out.coveredPixels).toBeGreaterThan(100_000)
  })

  it('round-trips arbitrary bytes exactly, including incompressible and grey images', () => {
    let seed = 7
    const noise = (n: number) => Uint8Array.from({ length: n }, () => (seed = (seed * 1103515245 + 12345) >>> 0) >>> 24)
    const opaque = new Uint8Array(2048 * 2048 * 4).fill(255)
    const images: RawImage[] = [
      { channels: 4, data: opaque, height: 2048, width: 2048 },
      { channels: 4, data: noise(97 * 61 * 4), height: 61, width: 97 },
      { channels: 1, data: noise(33 * 7), height: 7, width: 33 },
      { channels: 4, data: new Uint8Array(4), height: 1, width: 1 }
    ]

    for (const image of images) {
      const png = encodePng(image)
      const back = decodeStoredPng(png)
      expect([back.width, back.height, back.channels]).toEqual([image.width, image.height, image.channels])
      expect(Buffer.from(back.data).equals(Buffer.from(image.data))).toBe(true)
      // Deterministic bytes for identical input.
      expect(Buffer.from(encodePng(image)).equals(Buffer.from(png))).toBe(true)
    }

    expect(encodePng(images[0]).length).toBeLessThan(FILE_LIMIT / 10)
  })

  it('verifies streams from other encoders (zlib dynamic Huffman, split IDAT) and refuses corruption', () => {
    // 8x6 RGBA written by Python zlib level 9 (dynamic block), IDAT split in two.
    const png = Uint8Array.from(
      atob(
        'iVBORw0KGgoAAAANSUhEUgAAAAgAAAAGCAYAAAD+Bd/7AAAAFElEQVR42n3NQQ0AQQhD0YpBDGIQgxjE4HTasisAAAA1SURBVKYLSSe7exmuL58Cc+7OzGR3w8wYEayqJULAAQj4jU4BAQd+Ec4rFRC80W1/Dbf9jR4AW1yhIrdE7gAAAABJRU5ErkJggg=='
      ),
      c => c.charCodeAt(0)
    )
    const want = new Uint8Array(8 * 6 * 4)

    for (let y = 0; y < 6; y++) {
      for (let x = 0; x < 8; x++) {
        const o = (y * 8 + x) * 4
        want.fill(((x * 37 + y * 11) % 7) * 36, o, o + 3)
        want[o + 3] = (x + y) % 3 === 0 ? 0 : 255
      }
    }

    expect(Buffer.from(decodeStoredPng(png).data).equals(Buffer.from(want))).toBe(true)

    const ours = encodePng({ channels: 4, data: want, height: 6, width: 8 })
    const flipped = ours.slice()
    flipped[ours.length - 20] ^= 1 // inside the IDAT payload
    expect(() => decodeStoredPng(flipped)).toThrow(/CRC/)
  })
})
