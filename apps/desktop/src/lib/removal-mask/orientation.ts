// EXIF orientation geometry for the removal brush.
//
// A photo's stored pixels ("original space") can differ from what the user sees
// ("display space") when the file carries an EXIF Orientation tag: browsers rotate
// or mirror the bitmap before painting it. Brush strokes are captured in display
// space but masks must be exported in original space, because edit backends read
// the stored pixels. Coordinates here are continuous (pixel edges at integers), so
// a pixel's centre is (i + 0.5, j + 0.5) and every mapping is exact.

export type ExifOrientation = 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8

export interface Size {
  height: number
  width: number
}

export interface Point {
  x: number
  y: number
}

export function normalizeOrientation(value: unknown): ExifOrientation {
  return typeof value === 'number' && Number.isInteger(value) && value >= 1 && value <= 8
    ? (value as ExifOrientation)
    : 1
}

/** Orientations 5–8 swap width and height on screen. */
export function displaySize(original: Size, orientation: ExifOrientation): Size {
  return orientation >= 5 ? { height: original.width, width: original.height } : { ...original }
}

/** Display-space point → original-space point, per the EXIF Orientation definitions. */
export function displayToOriginal(p: Point, original: Size, orientation: ExifOrientation): Point {
  const { height: H, width: W } = original

  switch (orientation) {
    case 2:
      return { x: W - p.x, y: p.y }
    case 3:
      return { x: W - p.x, y: H - p.y }
    case 4:
      return { x: p.x, y: H - p.y }
    case 5:
      return { x: p.y, y: p.x }
    case 6:
      return { x: p.y, y: H - p.x }
    case 7:
      return { x: W - p.y, y: H - p.x }
    case 8:
      return { x: W - p.y, y: p.x }
    default:
      return { x: p.x, y: p.y }
  }
}

/** Original-space point → display-space point (inverse of displayToOriginal). */
export function originalToDisplay(p: Point, original: Size, orientation: ExifOrientation): Point {
  const { height: H, width: W } = original

  switch (orientation) {
    case 2:
      return { x: W - p.x, y: p.y }
    case 3:
      return { x: W - p.x, y: H - p.y }
    case 4:
      return { x: p.x, y: H - p.y }
    case 5:
      return { x: p.y, y: p.x }
    case 6:
      return { x: H - p.y, y: p.x }
    case 7:
      return { x: H - p.y, y: W - p.x }
    case 8:
      return { x: p.y, y: W - p.x }
    default:
      return { x: p.x, y: p.y }
  }
}
