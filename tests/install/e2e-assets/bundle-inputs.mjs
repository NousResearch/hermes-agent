#!/usr/bin/env node
// Pin real release packages before a destructive update leg starts.
import { createHash } from 'node:crypto'
import { createReadStream, createWriteStream } from 'node:fs'
import { mkdir, open, rename, rm, writeFile } from 'node:fs/promises'
import path from 'node:path'
import { Transform, Readable } from 'node:stream'
import { pipeline } from 'node:stream/promises'
import { parseArgs } from 'node:util'
import { pathToFileURL } from 'node:url'
import { FORMATS, SHA256, artifactUrl, validateBundleInputs } from './bundle-manifest.cjs'

// A reset connection mid-body (ECONNRESET from the CDN) surfaces as `TypeError: terminated`
// and fails the whole acceptance leg for a network blip. A wrong digest or an HTTP error
// answer is a real defect and is never retried.
const TRANSIENT = Symbol('transient')
const DEFAULT_CHUNK_BYTES = 32 * 1024 * 1024
const DEFAULT_RANGE_CONCURRENCY = 6
const CHUNK_TIMEOUT_MS = 5 * 60 * 1000
const FULL_TIMEOUT_MS = 30 * 60 * 1000
const CONTENT_RANGE_RE = /^bytes (\d+)-(\d+)\/(\d+)$/i

function combinedSignal(parentSignal, timeoutMs) {
  const timeoutSignal = AbortSignal.timeout(timeoutMs)
  return parentSignal ? AbortSignal.any([parentSignal, timeoutSignal]) : timeoutSignal
}

async function withRetries(attempt, tries = 3, signal) {
  for (let n = 1; ; n++) {
    if (signal?.aborted) throw signal.reason ?? new Error('Download aborted')
    try {
      return await attempt()
    } catch (error) {
      if (signal?.aborted || !error?.[TRANSIENT] || n >= tries) throw error
      console.error(`transient network failure (attempt ${n} of ${tries}): ${error.cause?.code ?? error.message}`)
    }
  }
}

async function transient(work, signal) {
  try {
    return await work()
  } catch (error) {
    if (!signal?.aborted && (error instanceof TypeError || error?.name === 'TimeoutError' || error?.name === 'AbortError')) {
      error[TRANSIENT] = true
    }
    throw error
  }
}

async function hashFile(filepath) {
  const digest = createHash('sha256')
  await pipeline(createReadStream(filepath), new Transform({
    transform(chunk, _encoding, done) { digest.update(chunk); done() }
  }))
  return digest.digest('hex')
}

async function readResponseBuffer(response, expectedBytes, signal) {
  const chunks = []
  let received = 0
  for await (const chunk of Readable.fromWeb(response.body)) {
    if (signal?.aborted) throw signal.reason ?? new Error('Download aborted')
    const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk)
    chunks.push(buf)
    received += buf.length
  }
  if (expectedBytes !== undefined && received !== expectedBytes) {
    const error = new TypeError(`Truncated range response: got ${received} of ${expectedBytes} bytes`)
    error[TRANSIENT] = true
    throw error
  }
  return Buffer.concat(chunks, received)
}

async function writeAtOffset(handle, buffer, offset) {
  let written = 0
  while (written < buffer.length) {
    const { bytesWritten } = await handle.write(buffer, written, buffer.length - written, offset + written)
    if (bytesWritten <= 0) throw new Error('Short write while staging bundle artifact')
    written += bytesWritten
  }
}

async function fetchRangeChunk(url, start, end, etag, signal) {
  const expected = end - start + 1
  return withRetries(() => transient(async () => {
    const headers = { Range: `bytes=${start}-${end}` }
    if (etag && !etag.startsWith('W/')) headers['If-Range'] = etag
    const response = await fetch(url, { headers, signal: combinedSignal(signal, CHUNK_TIMEOUT_MS) })
    if (response.status >= 500 || response.status === 429) {
      const error = new TypeError(`Range download returned HTTP ${response.status}`)
      error[TRANSIENT] = true
      throw error
    }
    if (response.status !== 206 || !response.body) {
      throw new Error(`Range download returned HTTP ${response.status}`)
    }
    const match = CONTENT_RANGE_RE.exec(response.headers.get('content-range') || '')
    if (!match || Number(match[1]) !== start || Number(match[2]) !== end) {
      throw new Error(`Unexpected Content-Range header: ${response.headers.get('content-range')}`)
    }
    return readResponseBuffer(response, expected, signal)
  }, signal), 3, signal)
}

async function downloadRangedRemaining(url, temporary, firstChunk, totalSize, chunkBytes, concurrency, etag, parentSignal) {
  const ranges = []
  for (let start = firstChunk.length; start < totalSize; start += chunkBytes) {
    ranges.push([start, Math.min(start + chunkBytes - 1, totalSize - 1)])
  }
  const poolAbort = new AbortController()
  const workerSignal = parentSignal ? AbortSignal.any([parentSignal, poolAbort.signal]) : poolAbort.signal
  const handle = await open(temporary, 'wx')
  try {
    await handle.truncate(totalSize)
    await writeAtOffset(handle, firstChunk, 0)
    let nextIndex = 0
    const workerCount = Math.min(concurrency, ranges.length)
    const results = await Promise.allSettled(Array.from({ length: workerCount }, async () => {
      while (!workerSignal.aborted && nextIndex < ranges.length) {
        const index = nextIndex++
        const [start, end] = ranges[index]
        try {
          const data = await fetchRangeChunk(url, start, end, etag, workerSignal)
          if (workerSignal.aborted) return
          await writeAtOffset(handle, data, start)
        } catch (error) {
          if (!poolAbort.signal.aborted) poolAbort.abort(error)
          throw error
        }
      }
    }))
    const failed = results.find(result => result.status === 'rejected')
    if (failed) throw failed.reason
    if (parentSignal?.aborted) throw parentSignal.reason ?? new Error('Download aborted')
  } finally {
    await handle.close()
  }
}

async function streamToTemporary(response, temporary, signal) {
  const digest = createHash('sha256')
  await pipeline(Readable.fromWeb(response.body), new Transform({
    transform(chunk, _encoding, done) { digest.update(chunk); done(null, chunk) }
  }), createWriteStream(temporary, { flags: 'wx' }), signal ? { signal } : {})
  return digest.digest('hex')
}

async function downloadFullSequential(url, temporary, signal) {
  const response = await fetch(url, { signal: combinedSignal(signal, FULL_TIMEOUT_MS) })
  if (response.status >= 500 || response.status === 429) {
    const error = new TypeError(`Package download returned HTTP ${response.status}`)
    error[TRANSIENT] = true
    throw error
  }
  if (!response.ok || !response.body) throw new Error(`Package download returned HTTP ${response.status}`)
  return streamToTemporary(response, temporary, signal)
}

export async function downloadArtifact(artifact, destination, options = {}) {
  const url = artifactUrl(artifact.url)
  const chunkBytes = options.chunkBytes ?? DEFAULT_CHUNK_BYTES
  const concurrency = Math.max(1, options.concurrency ?? DEFAULT_RANGE_CONCURRENCY)
  const signal = options.signal
  const temporary = `${destination}.partial`
  await withRetries(async () => {
    try {
      let actualSha256
      await transient(async () => {
        const response = await fetch(url, {
          headers: { Range: `bytes=0-${chunkBytes - 1}` },
          signal: combinedSignal(signal, FULL_TIMEOUT_MS),
        })
        if (response.status >= 500 || response.status === 429) {
          const error = new TypeError(`Package download returned HTTP ${response.status}`)
          error[TRANSIENT] = true
          throw error
        }
        if (!response.ok || !response.body) throw new Error(`Package download returned HTTP ${response.status}`)
        const rangeMatch = response.status === 206
          ? CONTENT_RANGE_RE.exec(response.headers.get('content-range') || '')
          : null
        if (rangeMatch) {
          const start = Number(rangeMatch[1])
          const end = Number(rangeMatch[2])
          const total = Number(rangeMatch[3])
          if (start === 0 && end < total - 1 && total > end + 1) {
            try {
              const firstChunk = await readResponseBuffer(response, end - start + 1, signal)
              const etag = response.headers.get('etag') || undefined
              await downloadRangedRemaining(url, temporary, firstChunk, total, chunkBytes, concurrency, etag, signal)
              actualSha256 = await hashFile(temporary)
              return
            } catch (error) {
              if (signal?.aborted) throw error
              await rm(temporary, { force: true })
              console.error(`ranged download failed (${error.message}); falling back to sequential GET`)
              actualSha256 = await downloadFullSequential(url, temporary, signal)
              return
            }
          }
        }
        actualSha256 = await streamToTemporary(response, temporary, signal)
      }, signal)
      if (signal?.aborted) throw signal.reason ?? new Error('Download aborted')
      if (actualSha256 !== artifact.sha256) throw new Error('Package SHA-256 mismatch')
      await rename(temporary, destination)
    } catch (error) {
      await rm(temporary, { force: true })
      throw error
    }
  }, 3, signal)
}

export async function stageBundleInputs({ manifestUrl, platform, arch, out, expectedCommit, manifestSha256, chunkBytes, concurrency }) {
  const text = await withRetries(() => transient(async () => {
    const response = await fetch(artifactUrl(manifestUrl), { signal: AbortSignal.timeout(60_000) })
    if (!response.ok) throw new Error(`Manifest download returned HTTP ${response.status}`)
    return response.text()
  }))
  if (text.length > 1024 * 1024) throw new Error('Bundle input manifest is too large')
  if (manifestSha256 && (!SHA256.test(manifestSha256) || createHash('sha256').update(text).digest('hex') !== manifestSha256)) {
    throw new Error('Transition manifest SHA-256 mismatch')
  }
  const manifest = validateBundleInputs(JSON.parse(text), platform, arch)
  if (expectedCommit && manifest.new.commit !== expectedCommit) {
    throw new Error('Candidate commit must equal the tested workflow SHA')
  }
  await mkdir(out, { recursive: true })
  const staged = { ...manifest }
  const slots = ['old', 'new']
  const destinations = Object.fromEntries(slots.map(slot => [slot, path.resolve(out, `${slot}${FORMATS[platform]}`)]))
  const stageAbort = new AbortController()
  const results = await Promise.allSettled(slots.map(async slot => {
    try {
      await downloadArtifact(manifest[slot].artifact, destinations[slot], { chunkBytes, concurrency, signal: stageAbort.signal })
      staged[slot] = { ...manifest[slot], artifact: { ...manifest[slot].artifact, path: destinations[slot] } }
    } catch (error) {
      if (!stageAbort.signal.aborted) stageAbort.abort(error)
      throw error
    }
  }))
  const failed = results.find(result => result.status === 'rejected')
  if (failed) {
    await Promise.all(slots.map(slot => rm(destinations[slot], { force: true })))
    throw failed.reason
  }
  const filename = path.resolve(out, 'bundle-inputs.json')
  await writeFile(filename, JSON.stringify(staged, null, 2) + '\n', { encoding: 'utf8', flag: 'wx' })
  return filename
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  const { values } = parseArgs({ options: {
    'manifest-url': { type: 'string' }, platform: { type: 'string' },
    arch: { type: 'string' }, out: { type: 'string' }
  } })
  if (!values['manifest-url'] || !values.platform || !values.arch || !values.out) {
    throw new Error('--manifest-url, --platform, --arch and --out are required')
  }
  console.log(await stageBundleInputs({ manifestUrl: values['manifest-url'], platform: values.platform, arch: values.arch, out: values.out,
    expectedCommit: process.env.GITHUB_ACTIONS === 'true' ? (process.env.HERMES_TESTED_COMMIT || process.env.GITHUB_SHA) : undefined,
    manifestSha256: process.env.BUNDLE_MANIFEST_SHA256 || undefined }))
}
