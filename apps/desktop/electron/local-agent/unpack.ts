/** Unpacks the archive scripts/releases/local_agent.py writes: a POSIX (pax) tar, compressed with zstd.
 *  In this process, because many systems have tar but no zstd, and Windows' own tar depends on the long-path setting. */
import { createReadStream } from 'node:fs'
import fs from 'node:fs/promises'
import path from 'node:path'
import zlib from 'node:zlib'

import { LocalAgentFailure } from './release'

const BLOCK = 512
/** Files up to this size are written side by side: a payload holds tens of thousands of them. */
const SMALL_BYTES = 1024 ** 2
const WRITERS = 16

const DIRECTORY = '5'
const SYMLINK = '2'
const HARD_LINK = '1'
const PAX = 'x'

interface Entry {
  name: string
  link: string
  mode: number
  size: number
  modified: number
  type: string
}

/** Reads exact lengths from a stream of chunks. */
class Input {
  private held: Buffer = Buffer.alloc(0)
  private readonly chunks: AsyncIterator<Buffer>

  constructor(source: AsyncIterable<Buffer>) {
    this.chunks = source[Symbol.asyncIterator]()
  }

  /** At most `limit` bytes; empty only at the end. */
  async some(limit: number): Promise<Buffer> {
    while (this.held.length === 0) {
      const next = await this.chunks.next()

      if (next.done) {
        return this.held
      }

      this.held = next.value
    }

    const taken = this.held.subarray(0, limit)
    this.held = this.held.subarray(taken.length)

    return taken
  }

  async *exactly(length: number): AsyncGenerator<Buffer> {
    for (let left = length; left > 0; ) {
      const part = await this.some(left)

      if (part.length === 0) {
        throw new Error('the archive ends early')
      }

      left -= part.length
      yield part
    }
  }

  async read(length: number): Promise<Buffer> {
    const parts: Buffer[] = []

    for await (const part of this.exactly(length)) {
      parts.push(part)
    }

    return Buffer.concat(parts)
  }
}

const padding = (size: number) => (BLOCK - (size % BLOCK)) % BLOCK

function text(header: Buffer, at: number, length: number): string {
  const field = header.subarray(at, at + length)
  const end = field.indexOf(0)

  return field.toString('utf8', 0, end < 0 ? length : end)
}

function number(header: Buffer, at: number, length: number): number {
  const value = parseInt(text(header, at, length).trim() || '0', 8)

  if (!Number.isSafeInteger(value) || value < 0) {
    throw new Error('the archive has an unreadable header')
  }

  return value
}

function parseHeader(header: Buffer): Entry {
  const sum = header.reduce((total, byte, at) => total + (at >= 148 && at < 156 ? 0x20 : byte), 0)

  if (sum !== number(header, 148, 8)) {
    throw new Error('the archive has a damaged header')
  }

  const prefix = text(header, 345, 155)
  const name = text(header, 0, 100)

  return {
    name: prefix ? `${prefix}/${name}` : name,
    link: text(header, 157, 100),
    mode: number(header, 100, 8) & 0o777,
    size: number(header, 124, 12),
    modified: number(header, 136, 12),
    type: text(header, 156, 1) || '0'
  }
}

/** `<length> <key>=<value>\n` records, which replace what the next header could not hold. */
function paxRecords(body: Buffer): Map<string, string> {
  const records = new Map<string, string>()

  for (let at = 0; at < body.length; ) {
    const space = body.indexOf(0x20, at)
    const length = space < 0 ? 0 : Number(body.toString('latin1', at, space))
    const [key, ...value] = body.toString('utf8', space + 1, at + length - 1).split('=')

    if (!(length > 0)) {
      throw new Error('the archive has an unreadable header')
    }

    records.set(key, value.join('='))
    at += length
  }

  return records
}

/** Where `name` belongs below `into`. */
function placed(into: string, name: string): string {
  const parts = name.split('/').filter(part => part !== '' && part !== '.')

  if (parts.length === 0 || parts.includes('..') || name.startsWith('/') || name.includes('\0')) {
    throw new Error(`the archive has an entry outside its folder: ${name}`)
  }

  return path.join(into, ...parts)
}

async function writeFile(file: string, entry: Entry, content: AsyncIterable<Buffer> | Buffer): Promise<void> {
  const handle = await fs.open(file, 'wx', entry.mode)

  try {
    await handle.writeFile(content)
    await handle.utimes(entry.modified, entry.modified)
  } finally {
    await handle.close()
  }
}

async function extract(input: Input, into: string): Promise<void> {
  const writing = new Set<Promise<void>>()
  const folders = new Set<string>()
  let failure: unknown
  let pax = new Map<string, string>()

  const folder = async (dir: string) => {
    if (!folders.has(dir)) {
      await fs.mkdir(dir, { recursive: true })
      folders.add(dir)
    }
  }

  try {
    for (;;) {
      const header = await input.read(BLOCK)

      if (header.every(byte => byte === 0)) {
        break
      }

      const entry = parseHeader(header)

      if (entry.type === PAX) {
        pax = paxRecords(await input.read(entry.size))
        await input.read(padding(entry.size))

        continue
      }

      entry.name = pax.get('path') ?? entry.name
      entry.link = pax.get('linkpath') ?? entry.link
      entry.size = Number(pax.get('size') ?? entry.size)
      entry.modified = Number(pax.get('mtime') ?? entry.modified)
      pax = new Map()
      const file = placed(into, entry.name)
      await folder(entry.type === DIRECTORY ? file : path.dirname(file))

      if (entry.type === SYMLINK) {
        await fs.symlink(entry.link, file)
      } else if (entry.type === HARD_LINK) {
        await Promise.all(writing)
        await fs.link(placed(into, entry.link), file)
      } else if (entry.type === '0' && entry.size > SMALL_BYTES) {
        await writeFile(file, entry, input.exactly(entry.size))
        await input.read(padding(entry.size))
      } else if (entry.type === '0') {
        const content = await input.read(entry.size)
        await input.read(padding(entry.size))
        const write: Promise<void> = writeFile(file, entry, content)
          .catch(error => void (failure ??= error))
          .finally(() => writing.delete(write))
        writing.add(write)

        if (writing.size >= WRITERS) {
          await Promise.race(writing)
        }
      } else if (entry.type !== DIRECTORY) {
        throw new Error(`the archive has an entry of an unknown kind: ${entry.name}`)
      }

      if (failure) {
        throw failure
      }
    }

    // To the end, so that a cut-off archive is noticed even when its files are complete.
    while ((await input.some(BLOCK)).length > 0) {
      // Only padding is left.
    }
  } finally {
    await Promise.all(writing)
  }

  if (failure) {
    throw failure
  }
}

export async function unpackAgent(archive: string, into: string): Promise<void> {
  const source = createReadStream(archive)
  const plain = source.pipe(zlib.createZstdDecompress())
  source.on('error', error => plain.destroy(error))

  try {
    await extract(new Input(plain), into)
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code

    // A full or unwritable disk is not the download's fault. zlib's own codes start with ZSTD or ERR.
    if (code && /^E[A-Z]+$/.test(code)) {
      throw error
    }

    throw new LocalAgentFailure('verify', `The download could not be unpacked: ${String(error)}`)
  } finally {
    source.destroy()
    plain.destroy()
  }
}
