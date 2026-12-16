// Read the EXIF Orientation tag (0x0112) from JPEG bytes. Anything else
// (PNG, WebP without EXIF, truncated or malformed data) reports 1, the
// orientation browsers assume when no tag is present.

import { type ExifOrientation, normalizeOrientation } from './orientation'

const ORIENTATION_TAG = 0x0112

export function readExifOrientation(bytes: Uint8Array): ExifOrientation {
  if (bytes.length < 4 || bytes[0] !== 0xff || bytes[1] !== 0xd8) {
    return 1
  }

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  let offset = 2

  while (offset + 4 <= bytes.length) {
    if (bytes[offset] !== 0xff) {
      return 1
    }

    const marker = bytes[offset + 1]
    const length = view.getUint16(offset + 2)

    // Start of scan: no metadata segments follow.
    if (marker === 0xda || length < 2) {
      return 1
    }

    if (marker === 0xe1 && isExifHeader(bytes, offset + 4)) {
      return orientationFromTiff(view, offset + 10, offset + 2 + length)
    }

    offset += 2 + length
  }

  return 1
}

function isExifHeader(bytes: Uint8Array, at: number): boolean {
  // "Exif\0\0"
  return (
    bytes[at] === 0x45 &&
    bytes[at + 1] === 0x78 &&
    bytes[at + 2] === 0x69 &&
    bytes[at + 3] === 0x66 &&
    bytes[at + 4] === 0 &&
    bytes[at + 5] === 0
  )
}

function orientationFromTiff(view: DataView, tiff: number, end: number): ExifOrientation {
  if (tiff + 8 > end || end > view.byteLength) {
    return 1
  }

  const order = view.getUint16(tiff)
  const little = order === 0x4949

  if (!little && order !== 0x4d4d) {
    return 1
  }

  const ifd = tiff + view.getUint32(tiff + 4, little)

  if (ifd + 2 > end) {
    return 1
  }

  const count = view.getUint16(ifd, little)

  for (let i = 0; i < count; i++) {
    const entry = ifd + 2 + i * 12

    if (entry + 12 > end) {
      return 1
    }

    if (view.getUint16(entry, little) === ORIENTATION_TAG) {
      return normalizeOrientation(view.getUint16(entry + 8, little))
    }
  }

  return 1
}
