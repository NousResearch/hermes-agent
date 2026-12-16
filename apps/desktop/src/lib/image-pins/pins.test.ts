import { describe, expect, it } from 'vitest'

import { buildImagePinEditBatch, resolveImagePinEditCapability } from './adapter'
import { addImagePin, applySourceHash, applySourceHashError, emptyImagePinSession, normalizePoint, updateImagePinNote } from './pins'
import { hashImageSource } from './source-hash'

const bytes = (text: string) => new TextEncoder().encode(text).buffer as ArrayBuffer

describe('image pins', () => {
  it('keeps the same normalized target for a source pixel at any zoom or window size', () => {
    // The same source pixel (30% across, 60% down) seen at three on-screen boxes:
    // fit, 2.5x zoom with pan, and a smaller window after resize.
    const boxes = [
      { height: 400, left: 100, top: 50, width: 600 },
      { height: 1000, left: -350, top: -200, width: 1500 },
      { height: 200, left: 10, top: 10, width: 300 }
    ]
    const points = boxes.map(box =>
      normalizePoint(box.left + box.width * 0.3, box.top + box.height * 0.6, box)
    )

    for (const point of points) {
      expect(point!.x).toBeCloseTo(0.3, 10)
      expect(point!.y).toBeCloseTo(0.6, 10)
    }

    expect(normalizePoint(0, 0, boxes[0])).toBeNull()
  })

  it('binds pins to the SHA-256 of the source bytes; new bytes clear them', async () => {
    const original = await hashImageSource('a', async () => bytes('pixels-v1'))
    const sameBytes = await hashImageSource('b', async () => bytes('pixels-v1'))
    const replaced = await hashImageSource('a', async () => bytes('pixels-v2'))

    // Known SHA-256 of the bytes, not of the URL.
    expect(original).toBe(sameBytes)
    expect(original).toMatch(/^[0-9a-f]{64}$/)
    expect(replaced).not.toBe(original)

    let session = applySourceHash(emptyImagePinSession(), original)
    session = addImagePin(addImagePin(session, { x: 0.2, y: 0.2 }), { x: 0.8, y: 0.4 })
    expect(applySourceHash(session, original).pins).toHaveLength(2)

    const invalidated = applySourceHash(session, replaced)
    expect(invalidated.pins).toEqual([])
    expect(invalidated.invalidated).toBe(true)
    expect(invalidated.source).toEqual({ kind: 'ready', sha256: replaced })

    // An unreadable source cannot bind pins at all.
    expect(applySourceHashError(session)).toMatchObject({ pins: [], source: { kind: 'error' } })
    expect(addImagePin(emptyImagePinSession(), { x: 0.5, y: 0.5 }).pins).toEqual([])
    await expect(hashImageSource('x', async () => new ArrayBuffer(0))).rejects.toThrow()
  })

  it('batches only annotated pins, and reports no backend without an adapter', async () => {
    let session = applySourceHash(emptyImagePinSession(), 'f'.repeat(64))
    session = addImagePin(addImagePin(addImagePin(session, { x: 0.1, y: 0.1 }), { x: 0.5, y: 0.5 }), { x: 0.9, y: 0.9 })
    expect(buildImagePinEditBatch(session, 'img.png')).toBeNull()

    session = updateImagePinNote(session, 'image-pin-1', '  make it red  ')
    session = updateImagePinNote(session, 'image-pin-3', 'remove the cup')

    expect(buildImagePinEditBatch(session, 'img.png')).toEqual({
      coordinateSpace: 'normalized',
      pins: [
        { note: 'make it red', number: 1, x: 0.1, y: 0.1 },
        { note: 'remove the cup', number: 3, x: 0.9, y: 0.9 }
      ],
      sourceSha256: 'f'.repeat(64),
      sourceUrl: 'img.png'
    })

    expect(await resolveImagePinEditCapability(null, { path: '/a/img.png', sessionId: 's' })).toEqual({ kind: 'unsupported', reason: 'no-backend' })
    expect(
      await resolveImagePinEditCapability(
        { capability: async () => Promise.reject(new Error('boom')), submit: async () => ({ image: '/a/out.png', ok: true }) },
        { path: '/a/img.png', sessionId: 's' }
      )
    ).toEqual({ detail: 'boom', kind: 'error' })
  })
})
