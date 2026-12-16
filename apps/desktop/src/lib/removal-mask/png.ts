// Dependency-free lossless PNG encoder/decoder for masks. No canvas involved, so
// there is no colour management, premultiplication or resampling in the path.
//
// The encoder writes one fixed-Huffman deflate block whose matcher only looks one
// pixel back and one row up. A removal mask is a few long uniform runs (opaque
// keep, transparent remove), so a 4032x3024 RGBA mask (46.5 MiB of raw pixels)
// packs into a few hundred KiB instead of exceeding upload limits as stored
// blocks did. Output is deterministic; the decoder below proves the round trip.

const SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]
const MAX_MATCH = 258
const MAX_DISTANCE = 32768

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

  for (let i = 0; i < bytes.length; i++) {
    c = crcTable[(c ^ bytes[i]) & 0xff] ^ (c >>> 8)
  }

  return (c ^ 0xffffffff) >>> 0
}

function adler32(bytes: Uint8Array): number {
  let a = 1
  let b = 0

  // 5552 bytes is the longest run before `b` can pass 2^32 (zlib's NMAX).
  for (let i = 0; i < bytes.length;) {
    const end = Math.min(bytes.length, i + 5552)

    for (; i < end; i++) {
      a += bytes[i]
      b += a
    }

    a %= 65521
    b %= 65521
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

// RFC 1951 §3.2.5 length and distance alphabets.
const LENGTH_BASE = [
  3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
]
const LENGTH_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0]
const DIST_BASE = [
  1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
  8193, 12289, 16385, 24577
]
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13]

/** Fixed literal/length code lengths (RFC 1951 §3.2.6). */
function fixedLitLengths(): Uint8Array {
  const lengths = new Uint8Array(288)
  lengths.fill(8, 0, 144)
  lengths.fill(9, 144, 256)
  lengths.fill(7, 256, 280)
  lengths.fill(8, 280, 288)

  return lengths
}

function reverseBits(code: number, len: number): number {
  let r = 0

  for (let i = 0; i < len; i++) {
    r = (r << 1) | ((code >>> i) & 1)
  }

  return r
}

interface FixedCodes {
  /** Bit-reversed (LSB-first) canonical code per literal/length symbol. */
  bits: Uint16Array
  lengths: Uint8Array
  /** Length symbol index (0..28) per match length 3..258. */
  lengthSymbol: Uint8Array
}

let fixedCodes: FixedCodes | null = null

function getFixedCodes(): FixedCodes {
  if (fixedCodes) {
    return fixedCodes
  }

  const lengths = fixedLitLengths()
  const count = new Uint16Array(16)
  lengths.forEach(l => count[l]++)
  const next = new Uint16Array(16)

  for (let len = 1, code = 0; len < 16; len++) {
    code = (code + count[len - 1]) << 1
    next[len] = code
  }

  const bits = new Uint16Array(288)

  for (let s = 0; s < 288; s++) {
    bits[s] = reverseBits(next[lengths[s]]++, lengths[s])
  }

  const lengthSymbol = new Uint8Array(MAX_MATCH + 1)

  for (let s = 0; s < LENGTH_BASE.length - 1; s++) {
    lengthSymbol.fill(s, LENGTH_BASE[s], LENGTH_BASE[s + 1])
  }

  // 258 has its own symbol (285) although 227's extra bits could also reach it.
  lengthSymbol[MAX_MATCH] = LENGTH_BASE.length - 1
  fixedCodes = { bits, lengths, lengthSymbol }

  return fixedCodes
}

class BitWriter {
  private buf: Uint8Array
  private pos = 0
  private acc = 0
  private n = 0

  constructor(capacity: number) {
    this.buf = new Uint8Array(Math.max(64, capacity))
  }

  /** Writes the low `len` (≤ 16) bits of `value`, least significant first. */
  write(value: number, len: number): void {
    this.acc |= value << this.n
    this.n += len

    while (this.n >= 8) {
      if (this.pos === this.buf.length) {
        const grown = new Uint8Array(this.buf.length * 2)
        grown.set(this.buf)
        this.buf = grown
      }

      this.buf[this.pos++] = this.acc & 0xff
      this.acc >>>= 8
      this.n -= 8
    }
  }

  finish(): Uint8Array {
    if (this.n > 0) {
      this.write(0, 8 - this.n)
    }

    return this.buf.subarray(0, this.pos)
  }
}

function distanceSymbol(d: number): number {
  let s = 0

  while (s + 1 < DIST_BASE.length && DIST_BASE[s + 1] <= d) {
    s++
  }

  return s
}

/** Longest run (≤ limit) at `i` that repeats the bytes `d` back. */
function matchLength(raw: Uint8Array, i: number, d: number, limit: number): number {
  let len = 0

  while (len < limit && raw[i + len] === raw[i + len - d]) {
    len++
  }

  return len
}

/**
 * One final fixed-Huffman deflate block. Matches are tried only at the given
 * distances, in order (the cheapest code first); everything else is a literal.
 */
function deflateFixed(raw: Uint8Array, distances: number[]): Uint8Array {
  const { bits, lengths, lengthSymbol } = getFixedCodes()
  const candidates = [...new Set(distances)].filter(d => d > 0 && d <= MAX_DISTANCE)
  const symbols = candidates.map(distanceSymbol)
  const w = new BitWriter((raw.length >>> 6) + 1024)
  w.write(1, 1) // BFINAL
  w.write(1, 2) // BTYPE = 01, fixed Huffman
  let i = 0

  while (i < raw.length) {
    const limit = Math.min(MAX_MATCH, raw.length - i)
    let bestLen = 0
    let best = 0

    for (let c = 0; c < candidates.length && bestLen < limit; c++) {
      const len = candidates[c] <= i ? matchLength(raw, i, candidates[c], limit) : 0

      if (len > bestLen) {
        bestLen = len
        best = c
      }
    }

    if (bestLen < 3) {
      w.write(bits[raw[i]], lengths[raw[i]])
      i++
      continue
    }

    const ls = lengthSymbol[bestLen]
    w.write(bits[257 + ls], lengths[257 + ls])
    w.write(bestLen - LENGTH_BASE[ls], LENGTH_EXTRA[ls])
    const ds = symbols[best]
    w.write(reverseBits(ds, 5), 5)
    w.write(candidates[best] - DIST_BASE[ds], DIST_EXTRA[ds])
    i += bestLen
  }

  w.write(bits[256], lengths[256]) // end of block

  return w.finish()
}

function zlib(raw: Uint8Array, distances: number[]): Uint8Array {
  const body = deflateFixed(raw, distances)
  const out = new Uint8Array(2 + body.length + 4)
  // CMF 0x78: deflate, 32 KiB window. FLG 0x01: no dictionary, header check bits.
  out[0] = 0x78
  out[1] = 0x01
  out.set(body, 2)
  out.set(u32(adler32(raw)), 2 + body.length)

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
    // Previous pixel, then the same pixel one row up (filter byte included).
    chunk('IDAT', zlib(raw, [channels, stride + 1])),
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

// ---- Verifying decoder: full inflate (stored, fixed and dynamic blocks) ----

interface Huffman {
  count: Uint16Array
  symbol: Uint16Array
}

function buildHuffman(lengths: Uint8Array): Huffman {
  const count = new Uint16Array(16)
  lengths.forEach(l => count[l]++)
  count[0] = 0
  const offs = new Uint16Array(16)

  for (let len = 1; len < 15; len++) {
    offs[len + 1] = offs[len] + count[len]
  }

  const symbol = new Uint16Array(lengths.length)
  lengths.forEach((l, s) => l && (symbol[offs[l]++] = s))

  return { count, symbol }
}

const CODE_LENGTH_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]

class BitReader {
  readonly bytes: Uint8Array
  pos = 0
  private acc = 0
  private n = 0

  constructor(bytes: Uint8Array) {
    this.bytes = bytes
  }

  bits(need: number): number {
    while (this.n < need) {
      if (this.pos >= this.bytes.length) {
        throw new Error('truncated deflate stream')
      }

      this.acc |= this.bytes[this.pos++] << this.n
      this.n += 8
    }

    const v = this.acc & ((1 << need) - 1)
    this.acc >>>= need
    this.n -= need

    return v
  }

  /** Drops the rest of the current byte (stored blocks and the trailer are byte-aligned). */
  align(): void {
    this.acc = 0
    this.n = 0
  }

  decode(h: Huffman): number {
    let code = 0
    let first = 0
    let index = 0

    for (let len = 1; len < 16; len++) {
      code |= this.bits(1)
      const c = h.count[len]

      if (code - c < first) {
        return h.symbol[index + (code - first)]
      }

      index += c
      first = (first + c) << 1
      code <<= 1
    }

    throw new Error('invalid Huffman code')
  }
}

function readDynamicTables(r: BitReader): [Huffman, Huffman] {
  const nlen = r.bits(5) + 257
  const ndist = r.bits(5) + 1
  const ncode = r.bits(4) + 4
  const cl = new Uint8Array(19)

  for (let k = 0; k < ncode; k++) {
    cl[CODE_LENGTH_ORDER[k]] = r.bits(3)
  }

  const clh = buildHuffman(cl)
  const lengths = new Uint8Array(nlen + ndist)

  for (let k = 0; k < lengths.length;) {
    const sym = r.decode(clh)

    if (sym < 16) {
      lengths[k++] = sym
      continue
    }

    const value = sym === 16 ? (k ? lengths[k - 1] : -1) : 0
    const repeat = sym === 16 ? 3 + r.bits(2) : sym === 17 ? 3 + r.bits(3) : 11 + r.bits(7)

    if (value < 0 || k + repeat > lengths.length) {
      throw new Error('bad code lengths')
    }

    lengths.fill(value, k, k + repeat)
    k += repeat
  }

  return [buildHuffman(lengths.subarray(0, nlen)), buildHuffman(lengths.subarray(nlen))]
}

/** Inflates one Huffman-coded block into `out` from `op`; returns the new end. */
function inflateCodes(r: BitReader, lit: Huffman, dist: Huffman, out: Uint8Array, op: number): number {
  for (let sym = r.decode(lit); sym !== 256; sym = r.decode(lit)) {
    if (sym < 256) {
      if (op >= out.length) {
        throw new Error('inflated data exceeds image size')
      }

      out[op++] = sym
      continue
    }

    // Stream order: length symbol, its extra bits, distance symbol, its extra bits.
    const ls = sym - 257
    const len = ls < LENGTH_BASE.length ? LENGTH_BASE[ls] + r.bits(LENGTH_EXTRA[ls]) : 0
    const ds = len ? r.decode(dist) : -1

    if (ds < 0 || ds >= DIST_BASE.length) {
      throw new Error('bad length or distance symbol')
    }

    const d = DIST_BASE[ds] + r.bits(DIST_EXTRA[ds])

    if (d > op || op + len > out.length) {
      throw new Error('bad back-reference')
    }

    for (const end = op + len; op < end; op++) {
      out[op] = out[op - d]
    }
  }

  return op
}

function inflateStored(r: BitReader, out: Uint8Array, op: number): number {
  r.align()
  const z = r.bytes
  const p = r.pos
  const len = z[p] | (z[p + 1] << 8)

  if ((len ^ 0xffff) !== (z[p + 2] | (z[p + 3] << 8)) || p + 4 + len > z.length || op + len > out.length) {
    throw new Error('bad stored block')
  }

  out.set(z.subarray(p + 4, p + 4 + len), op)
  r.pos = p + 4 + len

  return op + len
}

/** zlib stream → exactly `expected` bytes, Adler-32 verified. */
function inflateZlib(z: Uint8Array, expected: number): Uint8Array {
  if (z.length < 6 || (z[0] & 0x0f) !== 8 || ((z[0] << 8) | z[1]) % 31 !== 0 || z[1] & 0x20) {
    throw new Error('bad zlib header')
  }

  const r = new BitReader(z.subarray(2))
  const out = new Uint8Array(expected)
  const fixed = [buildHuffman(fixedLitLengths()), buildHuffman(new Uint8Array(30).fill(5))] as const
  let op = 0
  let final = 0

  while (!final) {
    final = r.bits(1)
    const type = r.bits(2)

    if (type === 0) {
      op = inflateStored(r, out, op)
    } else if (type === 1 || type === 2) {
      const [lit, dist] = type === 1 ? fixed : readDynamicTables(r)
      op = inflateCodes(r, lit, dist, out, op)
    } else {
      throw new Error('bad deflate block type')
    }
  }

  r.align()
  const t = r.pos

  if (op !== expected || t + 4 > r.bytes.length) {
    throw new Error('inflated data does not match image size')
  }

  const trailer = ((r.bytes[t] << 24) | (r.bytes[t + 1] << 16) | (r.bytes[t + 2] << 8) | r.bytes[t + 3]) >>> 0

  if (trailer !== adler32(out)) {
    throw new Error('bad Adler-32')
  }

  return out
}

/**
 * Decodes 8-bit grey or RGBA, non-interlaced, unfiltered PNGs (what encodePng
 * writes) in any deflate block type. Verifies chunk CRCs, Adler-32 and size.
 */
export function decodeStoredPng(png: Uint8Array): RawImage {
  const view = new DataView(png.buffer, png.byteOffset, png.byteLength)

  if (!SIGNATURE.every((b, i) => png[i] === b)) {
    throw new Error('not a PNG')
  }

  let o = 8
  let width = 0
  let height = 0
  let channels: 1 | 4 = 1
  const idat: Uint8Array[] = []

  while (o + 12 <= png.length) {
    const len = view.getUint32(o)
    const type = String.fromCharCode(...png.subarray(o + 4, o + 8))
    const body = png.subarray(o + 8, o + 8 + len)

    if (crc32(png.subarray(o + 4, o + 8 + len)) !== view.getUint32(o + 8 + len)) {
      throw new Error(`bad CRC in ${type}`)
    }

    if (type === 'IHDR') {
      if (body[8] !== 8 || (body[9] !== 0 && body[9] !== 6) || body[10] || body[11] || body[12]) {
        throw new Error('unsupported PNG format')
      }

      width = view.getUint32(o + 8)
      height = view.getUint32(o + 12)
      channels = body[9] === 6 ? 4 : 1
    } else if (type === 'IDAT') {
      idat.push(body)
    }

    o += 12 + len
  }

  const z = new Uint8Array(idat.reduce((n, b) => n + b.length, 0))
  idat.reduce((at, b) => (z.set(b, at), at + b.length), 0)
  const stride = width * channels
  const raw = inflateZlib(z, (stride + 1) * height)
  const data = new Uint8Array(stride * height)

  for (let y = 0; y < height; y++) {
    if (raw[y * (stride + 1)] !== 0) {
      throw new Error('unsupported PNG row filter')
    }

    data.set(raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1)), y * stride)
  }

  return { channels, data, height, width }
}
