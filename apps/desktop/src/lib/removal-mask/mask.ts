// Removal-mask document: brush strokes kept in ORIGINAL pixel space with an
// undo/redo history, rasterised to a binary mask the size of the stored image.
// The source image is never modified; the document only references its size and
// orientation. Strokes are the source of truth, so undo is exact (no lossy
// bitmap snapshots) and the raster is deterministic for a given stroke list.

import {
  displayToOriginal,
  type ExifOrientation,
  type Point,
  type Size
} from './orientation'

export type StrokeMode = 'add' | 'erase'

export interface Stroke {
  mode: StrokeMode
  /** Original-space points (continuous coordinates). */
  points: Point[]
  /** Brush radius in original-space pixels. */
  radius: number
}

export interface MaskDocument {
  /** Stroke in progress (not yet in history). */
  draft: Stroke | null
  orientation: ExifOrientation
  original: Size
  redo: Stroke[]
  strokes: Stroke[]
}

export type MaskAction =
  | { mode: StrokeMode; point: Point; radius: number; type: 'begin' }
  | { point: Point; type: 'extend' }
  | { type: 'commit' }
  | { type: 'cancel' }
  | { type: 'undo' }
  | { type: 'redo' }

export function createMaskDocument(original: Size, orientation: ExifOrientation): MaskDocument {
  if (!(original.width > 0 && original.height > 0)) {
    throw new Error('removal mask needs a positive image size')
  }

  return { draft: null, orientation, original: { ...original }, redo: [], strokes: [] }
}

/**
 * Pure reducer. `begin`/`extend` take DISPLAY-space points (what the pointer
 * reports over the rendered image) and a display-space radius; they are stored
 * in original space. Display and original pixels have the same scale (rotation
 * and mirroring only), so the radius is unchanged.
 */
export function maskReducer(doc: MaskDocument, action: MaskAction): MaskDocument {
  switch (action.type) {
    case 'begin':
      return {
        ...doc,
        draft: {
          mode: action.mode,
          points: [toOriginal(doc, action.point)],
          radius: Math.max(0.5, action.radius)
        }
      }
    case 'extend':
      return doc.draft
        ? { ...doc, draft: { ...doc.draft, points: [...doc.draft.points, toOriginal(doc, action.point)] } }
        : doc
    case 'commit':
      // A new stroke invalidates the redo branch, like every editor's history.
      return doc.draft ? { ...doc, draft: null, redo: [], strokes: [...doc.strokes, doc.draft] } : doc
    case 'cancel':
      return doc.draft ? { ...doc, draft: null } : doc
    case 'undo':
      return doc.strokes.length
        ? { ...doc, redo: [doc.strokes[doc.strokes.length - 1], ...doc.redo], strokes: doc.strokes.slice(0, -1) }
        : doc
    case 'redo':
      return doc.redo.length ? { ...doc, redo: doc.redo.slice(1), strokes: [...doc.strokes, doc.redo[0]] } : doc
  }
}

function toOriginal(doc: MaskDocument, p: Point): Point {
  const q = displayToOriginal(p, doc.original, doc.orientation)

  return { x: clamp(q.x, 0, doc.original.width), y: clamp(q.y, 0, doc.original.height) }
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v
}

/**
 * Binary mask in original space, row-major, 1 = selected for removal. A pixel is
 * covered when its centre lies within `radius` of a stroke segment; strokes apply
 * in order so `erase` removes earlier coverage.
 */
export function rasterizeMask(doc: Pick<MaskDocument, 'original' | 'strokes'>): Uint8Array {
  const { height, width } = doc.original
  const out = new Uint8Array(width * height)

  for (const stroke of doc.strokes) {
    const value = stroke.mode === 'add' ? 1 : 0
    const pts = stroke.points.length === 1 ? [stroke.points[0], stroke.points[0]] : stroke.points

    for (let i = 1; i < pts.length; i++) {
      paintSegment(out, width, height, pts[i - 1], pts[i], stroke.radius, value)
    }
  }

  return out
}

function paintSegment(
  out: Uint8Array,
  width: number,
  height: number,
  a: Point,
  b: Point,
  r: number,
  value: number
): void {
  const x0 = Math.max(0, Math.floor(Math.min(a.x, b.x) - r))
  const x1 = Math.min(width - 1, Math.ceil(Math.max(a.x, b.x) + r))
  const y0 = Math.max(0, Math.floor(Math.min(a.y, b.y) - r))
  const y1 = Math.min(height - 1, Math.ceil(Math.max(a.y, b.y) + r))
  const r2 = r * r

  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      if (segmentDistance2(x + 0.5, y + 0.5, a, b) <= r2) {
        out[y * width + x] = value
      }
    }
  }
}

function segmentDistance2(px: number, py: number, a: Point, b: Point): number {
  const dx = b.x - a.x
  const dy = b.y - a.y
  const len2 = dx * dx + dy * dy
  const t = len2 === 0 ? 0 : clamp(((px - a.x) * dx + (py - a.y) * dy) / len2, 0, 1)
  const ex = px - (a.x + t * dx)
  const ey = py - (a.y + t * dy)

  return ex * ex + ey * ey
}

export function maskCoverage(mask: Uint8Array): number {
  let n = 0

  for (const v of mask) {
    n += v
  }

  return n
}
