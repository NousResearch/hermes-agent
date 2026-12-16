// Read the EXIF Orientation tag (0x0112) the browser APPLIES when it paints the
// image, so brush strokes captured in display space map back to stored pixels.
//
// Measured in Chromium (Electron's renderer): it rotates JPEG (APP1 "Exif") and
// PNG (`eXIf` chunk before `IDAT`) for orientations 1–8, but ignores an `eXIf`
// chunk after `IDAT` and WebP's EXIF chunk entirely. Those, and anything else
// (GIF, no EXIF, truncated or malformed data), report 1: the stored pixels are
// what the user sees. The backend (`hermes_cli/web_routers/image_pins.py`)
// applies the same rule before sending the pair to a provider.

import { type ExifOrientation, normalizeOrientation } from './orientation'

const ORIENTATION_TAG = 0x0112
const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]

export function readExifOrientation(bytes: Uint8Array): ExifOrientation {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)

  if (bytes.length >= 4 && bytes[0] === 0xff && bytes[1] === 0xd8) {
    return jpegOrientation(bytes, view)
  }

  if (bytes.length >= 8 && PNG_SIGNATURE.every((b, i) => bytes[i] === b)) {
    return pngOrientation(bytes, view)
  }

  return 1
}

function jpegOrientation(bytes: Uint8Array, view: DataView): ExifOrientation {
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

function pngOrientation(bytes: Uint8Array, view: DataView): ExifOrientation {
  let offset = 8

  while (offset + 8 <= bytes.length) {
    const length = view.getUint32(offset)
    const type = String.fromCharCode(...bytes.subarray(offset + 4, offset + 8))
    const data = offset + 8

    // Chromium reads eXIf only ahead of the image data.
    if (type === 'IDAT' || type === 'IEND' || data + length > bytes.length) {
      return 1
    }

    if (type === 'eXIf') {
      return orientationFromTiff(view, data, data + length)
    }

    offset = data + length + 4 // + CRC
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
