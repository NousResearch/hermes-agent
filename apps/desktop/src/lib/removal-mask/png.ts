// Dependency-free lossless PNG encoder/decoder for masks. Uses stored (level 0)
// deflate blocks: masks are small and binary, the bytes are deterministic, and
// the decoder below can prove the round trip exactly. No canvas involved, so
// there is no colour management, premultiplication or resampling in the path.

const SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]
const MAX_STORED = 65535

/** Colour type 0 (grey, 1 channel) or 6 (RGBA, 4 channels), 8 bits per sample. */
export type PngColorType = 0 | 6

export interface RawImage {
  channels: 1 | 4
  data: Uint8Array
  height: number
  width: number
}

let crcTable: Uint32Array | null = null

function crc32(bytes: Uint8Array): number {
  if (!crcTable) {
    crcTable = new Uint32Array(256)

    for (let n = 0; n < 256; n++) {
      let c = n

      for (let k = 0; k < 8; k++) {
        c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1
      }

      crcTable[n] = c >>> 0
    }
  }

  let c = 0xffffffff

  for (const b of bytes) {
    c = crcTable[(c ^ b) & 0xff] ^ (c >>> 8)
  }

  return (c ^ 0xffffffff) >>> 0
}

function adler32(bytes: Uint8Array): number {
  let a = 1
  let b = 0

  for (const v of bytes) {
    a = (a + v) % 65521
    b = (b + a) % 65521
  }

  return ((b << 16) | a) >>> 0
}

function u32(n: number): number[] {
  return [(n >>> 24) & 0xff, (n >>> 16) & 0xff, (n >>> 8) & 0xff, n & 0xff]
}

function chunk(type: string, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(12 + data.length)
  const typeBytes = Array.from(type, c => c.charCodeAt(0))
  out.set(u32(data.length), 0)
  out.set(typeBytes, 4)
  out.set(data, 8)
  out.set(u32(crc32(out.subarray(4, 8 + data.length))), 8 + data.length)

  return out
}

function zlibStored(raw: Uint8Array): Uint8Array {
  const blocks = Math.max(1, Math.ceil(raw.length / MAX_STORED))
  const out = new Uint8Array(2 + raw.length + blocks * 5 + 4)
  out[0] = 0x78
  out[1] = 0x01
  let o = 2

  for (let i = 0; i < blocks; i++) {
    const start = i * MAX_STORED
    const len = Math.min(MAX_STORED, raw.length - start)
    out[o++] = i === blocks - 1 ? 1 : 0
    out[o++] = len & 0xff
    out[o++] = (len >>> 8) & 0xff
    out[o++] = ~len & 0xff
    out[o++] = (~len >>> 8) & 0xff
    out.set(raw.subarray(start, start + len), o)
    o += len
  }

  out.set(u32(adler32(raw)), o)

  return out
}

export function encodePng(image: RawImage): Uint8Array {
  const { channels, data, height, width } = image
  const stride = width * channels

  if (data.length !== stride * height) {
    throw new Error('pixel buffer does not match image size')
  }

  const raw = new Uint8Array((stride + 1) * height)

  for (let y = 0; y < height; y++) {
    raw[y * (stride + 1)] = 0 // filter: none
    raw.set(data.subarray(y * stride, (y + 1) * stride), y * (stride + 1) + 1)
  }

  const ihdr = new Uint8Array([...u32(width), ...u32(height), 8, channels === 1 ? 0 : 6, 0, 0, 0])
  const parts = [
    new Uint8Array(SIGNATURE),
    chunk('IHDR', ihdr),
    chunk('IDAT', zlibStored(raw)),
    chunk('IEND', new Uint8Array())
  ]
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0))
  let o = 0

  for (const p of parts) {
    out.set(p, o)
    o += p.length
  }

  return out
}

/** Decodes only what encodePng writes (stored deflate, filter 0). Verifies CRCs. */
export function decodeStoredPng(png: Uint8Array): RawImage {
  const view = new DataView(png.buffer, png.byteOffset, png.byteLength)

  if (!SIGNATURE.every((b, i) => png[i] === b)) {
    throw new Error('not a PNG')
  }

  let o = 8
  let width = 0
  let height = 0
  let channels: 1 | 4 = 1
  const idat: number[] = []

  while (o + 12 <= png.length) {
    const len = view.getUint32(o)
    const type = String.fromCharCode(...png.subarray(o + 4, o + 8))
    const body = png.subarray(o + 8, o + 8 + len)

    if (crc32(png.subarray(o + 4, o + 8 + len)) !== view.getUint32(o + 8 + len)) {
      throw new Error(`bad CRC in ${type}`)
    }

    if (type === 'IHDR') {
      width = view.getUint32(o + 8)
      height = view.getUint32(o + 12)
      channels = body[9] === 6 ? 4 : 1
    } else if (type === 'IDAT') {
      idat.push(...body)
    }

    o += 12 + len
  }

  const z = Uint8Array.from(idat)
  const raw: number[] = []
  let p = 2

  for (;;) {
    const final = z[p] & 1
    const len = z[p + 1] | (z[p + 2] << 8)
    raw.push(...z.subarray(p + 5, p + 5 + len))
    p += 5 + len

    if (final) {
      break
    }
  }

  const stride = width * channels
  const data = new Uint8Array(stride * height)

  for (let y = 0; y < height; y++) {
    data.set(raw.slice(y * (stride + 1) + 1, (y + 1) * (stride + 1)), y * stride)
  }

  return { channels, data, height, width }
}
