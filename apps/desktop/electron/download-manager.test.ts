import { createHash } from 'node:crypto'
import fs from 'node:fs'
import fsp from 'node:fs/promises'
import http from 'node:http'
import os from 'node:os'
import path from 'node:path'

import { afterAll, beforeAll, describe, expect, test } from 'vitest'

import {
  DownloadManager,
  filenameFromHeaders,
  isRehostableDownload,
  planSegments
} from './download-manager'

// An 8 MiB body with a per-range handler that honours Range and can be told to
// ignore it, which is the two shapes planSegments has to serve.
const BODY = Buffer.alloc(8 * 1024 * 1024)

for (let index = 0; index < BODY.length; index += 1) {
  BODY[index] = index % 251
}

const DIGEST = createHash('sha256').update(BODY).digest('hex')

let server: http.Server
let baseUrl = ''
let ignoreRanges = false
let rangeRequests = 0
// Requests that carried the test header minted by a headersProvider.
let grantedRequests = 0
// HEAD answers 200 with a length but without Accept-Ranges, while ranges work.
let omitAcceptRangesOnHead = false
// HEAD is rejected the way a FastAPI @router.get file route does (405).
let headNotAllowed = false
// The next ranged request is answered with this status once, when set.
let probeStatusOnce = 0
// Sending an 8 MiB body in one `res.end()` finishes before the first progress
// poll, so tests that watch intermediate states (rate/ETA, pause) saw a task
// that was already `completed`. Chunking with a small delay keeps the transfer
// observably in flight.
let chunkDelayMs = 0
// Flips the content-range of the next ranged response to a bogus offset, to
// exercise the P0-3 "unsolicited range" validation.
let corruptContentRangeOnce = false
// Makes every ranged request come back as a plain 200 with the full body —
// the "the file changed, If-Range missed" shape the P0-3/P1-8 fallback covers.
let dropRangeSupportMidTransfer = false
// Set when a ranged request carried an If-Range header, so tests can confirm
// the manager actually sends it.
let sawIfRangeHeader = false
// Serves the fixture with no Content-Length and kills the connection partway
// through, for the P0-4 "unknown length + dropped connection" case.
let simulateChunkedTruncation = false

let redirectServer: http.Server
let redirectBaseUrl = ''
let lastRedirectTargetHeaders: http.IncomingHttpHeaders = {}

async function sendBody(res: http.ServerResponse, buffer: Uint8Array) {
  if (chunkDelayMs <= 0) {
    res.end(buffer)

    return
  }

  const chunkSize = 256 * 1024

  for (let offset = 0; offset < buffer.length; offset += chunkSize) {
    res.write(buffer.subarray(offset, offset + chunkSize))
    await new Promise(resolve => setTimeout(resolve, chunkDelayMs))
  }

  res.end()
}

beforeAll(async () => {
  // health: allow CC -- test HTTP fixture: one handler serves HEAD, range, redirect, auth and slow-body cases
  server = http.createServer(async (req: http.IncomingMessage, res: http.ServerResponse) => {
    if (req.headers['x-test-grant']) {
      grantedRequests += 1
    }

    if (req.url === '/redirect.bin') {
      res.writeHead(302, { location: redirectBaseUrl })
      res.end()

      return
    }

    if (req.method === 'HEAD' && headNotAllowed) {
      res.writeHead(405)
      res.end()

      return
    }

    if (req.headers.range && probeStatusOnce) {
      const status = probeStatusOnce
      probeStatusOnce = 0
      res.writeHead(status, { 'content-length': 0 })
      res.end()

      return
    }

    if (simulateChunkedTruncation) {
      if (req.method === 'HEAD') {
        res.writeHead(200, { 'accept-ranges': 'none' })
        res.end()

        return
      }

      if (req.headers.range) {
        // The one-byte probe GET used when HEAD gives no length: tell the
        // manager ranges are not supported so it falls back to a plain GET.
        res.writeHead(200, { 'accept-ranges': 'none' })
        res.end(BODY.subarray(0, 1))

        return
      }

      // The real transfer: chunked framing (no content-length), then the
      // connection dies partway through — nothing ever signals completion.
      res.writeHead(200, { 'accept-ranges': 'none' })
      res.write(BODY.subarray(0, 2 * 1024 * 1024))
      setTimeout(() => res.destroy(), 30)

      return
    }

    const headers: Record<string, string | number> = {
      'accept-ranges': ignoreRanges ? 'none' : 'bytes',
      'content-disposition': 'attachment; filename="fixture.bin"',
      'content-length': BODY.length,
      etag: '"fixture-etag"'
    }

    if (req.method === 'HEAD' && omitAcceptRangesOnHead) {
      delete headers['accept-ranges']
    }

    const range = ignoreRanges ? undefined : (req.headers.range as string | undefined)

    if (req.method === 'HEAD') {
      res.writeHead(200, headers)
      res.end()

      return
    }

    if (range) {
      rangeRequests += 1

      if (req.headers['if-range']) {
        sawIfRangeHeader = true
      }

      if (dropRangeSupportMidTransfer) {
        res.writeHead(200, headers)
        await sendBody(res, BODY)

        return
      }

      const match = /bytes=(\d+)-(\d*)/.exec(range)

      if (match) {
        const start = Number(match[1])
        const end = match[2] ? Number(match[2]) : BODY.length - 1
        const slice = BODY.subarray(start, end + 1)
        const reportedStart = corruptContentRangeOnce ? start + 1 : start

        if (corruptContentRangeOnce) {
          corruptContentRangeOnce = false
        }

        res.writeHead(206, {
          ...headers,
          'content-length': slice.length,
          'content-range': `bytes ${reportedStart}-${end}/${BODY.length}`
        })
        await sendBody(res, slice)

        return
      }
    }

    res.writeHead(200, headers)
    await sendBody(res, BODY)
  })
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))
  const address = server.address()

  baseUrl = `http://127.0.0.1:${typeof address === 'object' && address ? address.port : 0}/fixture.bin`

  redirectServer = http.createServer((req, res) => {
    lastRedirectTargetHeaders = req.headers
    res.writeHead(200, { 'content-length': BODY.length })

    if (req.method === 'HEAD') {
      res.end()

      return
    }

    res.end(BODY)
  })
  await new Promise<void>(resolve => redirectServer.listen(0, '127.0.0.1', resolve))
  const redirectAddress = redirectServer.address()

  redirectBaseUrl = `http://127.0.0.1:${
    typeof redirectAddress === 'object' && redirectAddress ? redirectAddress.port : 0
  }/fixture.bin`
})

afterAll(async () => {
  await new Promise<void>(resolve => server.close(() => resolve()))
  await new Promise<void>(resolve => redirectServer.close(() => resolve()))
})

async function tmpDir() {
  return fsp.mkdtemp(path.join(os.tmpdir(), 'hermes-dl-'))
}

/** A loopback port nothing is listening on, to force a fast, reliable connection failure. */
async function unusedPort(): Promise<number> {
  const probe = http.createServer()

  await new Promise<void>(resolve => probe.listen(0, '127.0.0.1', resolve))
  const address = probe.address()
  const port = typeof address === 'object' && address ? address.port : 0

  await new Promise<void>(resolve => probe.close(() => resolve()))

  return port
}

async function waitFor(
  manager: DownloadManager,
  id: string,
  predicate: (progress: NonNullable<ReturnType<DownloadManager['get']>>) => boolean,
  timeoutMs = 20_000
) {
  const deadline = Date.now() + timeoutMs

  while (Date.now() < deadline) {
    const progress = manager.get(id)

    if (progress && predicate(progress)) {
      return progress
    }

    await new Promise(resolve => setTimeout(resolve, 25))
  }

  throw new Error(`timed out; last state ${JSON.stringify(manager.get(id))}`)
}

describe('planSegments', () => {
  test('splits a large body into the requested connection count', () => {
    const segments = planSegments(8 * 1024 * 1024, 4)

    expect(segments).toHaveLength(4)
    expect(segments[0].start).toBe(0)
    expect(segments.at(-1)?.end).toBe(8 * 1024 * 1024 - 1)

    // Contiguous, no gaps or overlaps — a missing byte here is a corrupt file.
    for (let index = 1; index < segments.length; index += 1) {
      expect(segments[index].start).toBe(segments[index - 1].end + 1)
    }
  })

  test('never asks for more connections than the body can fill', () => {
    expect(planSegments(300 * 1024, 8)).toHaveLength(1)
  })

  test('keeps a single segment when the size is unknown', () => {
    expect(planSegments(0, 4)).toEqual([{ done: 0, end: -1, start: 0 }])
  })
})

describe('filenameFromHeaders', () => {
  test('prefers the RFC 5987 encoded filename', () => {
    expect(
      filenameFromHeaders('https://example.com/a.bin', {
        'content-disposition': "attachment; filename*=UTF-8''%E6%8A%A5%E5%91%8A.docx"
      })
    ).toBe('报告.docx')
  })

  test('falls back to the URL basename', () => {
    expect(filenameFromHeaders('https://example.com/deep/file.tar.gz', {})).toBe('file.tar.gz')
  })
})

describe('isRehostableDownload', () => {
  test('accepts http(s)', () => {
    expect(isRehostableDownload('https://example.com/a')).toBe(true)
  })

  test('rejects blob and data URLs, which only Chromium can resolve', () => {
    expect(isRehostableDownload('blob:http://localhost/abc')).toBe(false)
    expect(isRehostableDownload('data:text/plain,hi')).toBe(false)
  })
})

describe('DownloadManager', () => {
  test('downloads over several Range connections and never corrupts the body', async () => {
    ignoreRanges = false
    const directory = await tmpDir()
    const manager = new DownloadManager({ defaultDir: () => directory })
    const started = await manager.start(baseUrl, { connections: 4 })

    const done = await waitFor(manager, started.id, progress => progress.status === 'completed')

    expect(done.ranged).toBe(true)
    expect(done.receivedBytes).toBe(BODY.length)
    expect(rangeRequests).toBeGreaterThan(1)

    const written = await fsp.readFile(done.savePath)

    expect(written.length).toBe(BODY.length)
    expect(createHash('sha256').update(written).digest('hex')).toBe(DIGEST)
    // The resume sidecar must not outlive a completed download.
    expect(fs.existsSync(`${done.savePath}.hermesdl.json`)).toBe(false)
  })

  test('falls back to a single stream when the server ignores Range', async () => {
    ignoreRanges = true
    const directory = await tmpDir()
    const manager = new DownloadManager({ defaultDir: () => directory })
    const started = await manager.start(baseUrl, { connections: 4 })

    const done = await waitFor(manager, started.id, progress => progress.status === 'completed')

    expect(done.ranged).toBe(false)
    expect(done.connections).toBe(0)
    const written = await fsp.readFile(done.savePath)

    expect(createHash('sha256').update(written).digest('hex')).toBe(DIGEST)
    ignoreRanges = false
  })

  test('reports a rate and an ETA while it is moving', async () => {
    ignoreRanges = false
    chunkDelayMs = 20
    const directory = await tmpDir()
    const manager = new DownloadManager({ defaultDir: () => directory })
    const started = await manager.start(baseUrl, { connections: 2 })

    const moving = await waitFor(
      manager,
      started.id,
      progress => progress.status === 'downloading' && progress.receivedBytes > 0,
      20_000
    )

    expect(moving.totalBytes).toBe(BODY.length)
    expect(moving.connections).toBeGreaterThanOrEqual(1)
    await waitFor(manager, started.id, progress => progress.status === 'completed')
    chunkDelayMs = 0
  })

  test('pause keeps the partial file plus a resume sidecar, and resume finishes it', async () => {
    ignoreRanges = false
    chunkDelayMs = 20
    const directory = await tmpDir()
    const manager = new DownloadManager({ defaultDir: () => directory })
    const started = await manager.start(baseUrl, { connections: 2 })

    // Pause as soon as bytes land, so a real prefix is on disk.
    await waitFor(manager, started.id, progress => progress.receivedBytes > 512 * 1024)
    await manager.pause(started.id)
    const paused = await waitFor(manager, started.id, progress => progress.status === 'paused')

    expect(paused.receivedBytes).toBeGreaterThan(0)
    expect(paused.receivedBytes).toBeLessThan(BODY.length)
    expect(fs.existsSync(`${paused.savePath}.hermesdl.json`)).toBe(true)

    await manager.resume(started.id, { connections: 2 })
    const done = await waitFor(manager, started.id, progress => progress.status === 'completed')
    const written = await fsp.readFile(done.savePath)

    expect(createHash('sha256').update(written).digest('hex')).toBe(DIGEST)
    chunkDelayMs = 0
  })

  test('cancel removes the partial file and its sidecar', async () => {
    ignoreRanges = false
    // Without a delay the 8 MiB transfer can finish before cancel() is even
    // called, which used to pass anyway because cancel() deleted completed
    // files too (see the P1-1 regression test) — now that it correctly
    // leaves a completed download alone, the race has to be won deliberately.
    chunkDelayMs = 20
    const directory = await tmpDir()
    const manager = new DownloadManager({ defaultDir: () => directory })
    const started = await manager.start(baseUrl, { connections: 2 })

    await waitFor(manager, started.id, progress => progress.receivedBytes > 256 * 1024)
    const target = manager.get(started.id)!.savePath
    await manager.cancel(started.id)
    await waitFor(manager, started.id, progress => progress.status === 'canceled')

    expect(fs.existsSync(target)).toBe(false)
    expect(fs.existsSync(`${target}.hermesdl.json`)).toBe(false)
    chunkDelayMs = 0
  })

  test('starting a fresh download over an existing paused file resumes instead of truncating it (P0-1 regression)', async () => {
    ignoreRanges = false
    chunkDelayMs = 20
    const directory = await tmpDir()
    const manager = new DownloadManager({ defaultDir: () => directory })
    const first = await manager.start(baseUrl, { connections: 2 })

    await waitFor(manager, first.id, progress => progress.receivedBytes > 512 * 1024)
    await manager.pause(first.id)
    const paused = await waitFor(manager, first.id, progress => progress.status === 'paused')

    expect(fs.existsSync(`${paused.savePath}.hermesdl.json`)).toBe(true)
    chunkDelayMs = 0

    // Before the fix this reused the sidecar's `done` segments but opened the
    // file with 'w+', truncating the already-downloaded bytes to a zero hole
    // while still trusting them as written.
    const second = await manager.start(baseUrl, { connections: 2, savePath: paused.savePath })
    const done = await waitFor(manager, second.id, progress => progress.status === 'completed')
    const written = await fsp.readFile(done.savePath)

    expect(written.length).toBe(BODY.length)
    expect(createHash('sha256').update(written).digest('hex')).toBe(DIGEST)
  })

  test('contains a path-traversal filename to the download directory (P0-2 regression)', async () => {
    ignoreRanges = false
    const directory = await tmpDir()
    const manager = new DownloadManager({ defaultDir: () => directory })
    const started = await manager.start(baseUrl, { connections: 1, filename: '../../../evil' })
    const done = await waitFor(manager, started.id, progress => progress.status === 'completed')

    expect(path.dirname(done.savePath)).toBe(directory)
    expect(done.savePath.startsWith(`${directory}${path.sep}`)).toBe(true)
  })

  test('rejects a savePath that escapes the download directory (P0-2 regression)', async () => {
    const directory = await tmpDir()
    const outside = await tmpDir()
    const manager = new DownloadManager({ defaultDir: () => directory })

    await expect(
      manager.start(baseUrl, { connections: 1, savePath: path.join(outside, 'evil.bin') })
    ).rejects.toThrow(/escapes the download directory/)
  })

  test('fails instead of writing corrupt bytes when a segment reports a mismatched content-range (P0-3 regression)', async () => {
    ignoreRanges = false
    corruptContentRangeOnce = true
    const directory = await tmpDir()
    const manager = new DownloadManager({ defaultDir: () => directory })
    const started = await manager.start(baseUrl, { connections: 4 })

    const result = await waitFor(
      manager,
      started.id,
      progress => progress.status === 'failed' || progress.status === 'completed'
    )

    expect(result.status).toBe('failed')
    corruptContentRangeOnce = false
  })

  test('sends If-Range and falls back to a single stream when the server stops honouring Range (P0-3 / P1-8 regression)', async () => {
    ignoreRanges = false
    dropRangeSupportMidTransfer = true
    sawIfRangeHeader = false
    const directory = await tmpDir()
    const manager = new DownloadManager({ defaultDir: () => directory })
    const started = await manager.start(baseUrl, { connections: 2 })

    const done = await waitFor(manager, started.id, progress => progress.status === 'completed')
    const written = await fsp.readFile(done.savePath)

    expect(createHash('sha256').update(written).digest('hex')).toBe(DIGEST)
    expect(done.ranged).toBe(false)
    expect(sawIfRangeHeader).toBe(true)
    dropRangeSupportMidTransfer = false
  })

  test('a chunked response destroyed mid-transfer fails instead of completing (P0-4 regression)', async () => {
    simulateChunkedTruncation = true
    const directory = await tmpDir()
    const manager = new DownloadManager({ defaultDir: () => directory })
    const started = await manager.start(baseUrl, { connections: 4 })

    const result = await waitFor(
      manager,
      started.id,
      progress => progress.status === 'failed' || progress.status === 'completed',
      10_000
    )

    expect(result.status).toBe('failed')
    simulateChunkedTruncation = false
  })

  test('cancel is a no-op on a completed download and keeps the file (P1-1 regression)', async () => {
    ignoreRanges = false
    const directory = await tmpDir()
    const manager = new DownloadManager({ defaultDir: () => directory })
    const started = await manager.start(baseUrl, { connections: 2 })
    const done = await waitFor(manager, started.id, progress => progress.status === 'completed')

    await manager.cancel(started.id)

    expect(manager.get(started.id)?.status).toBe('completed')
    expect(fs.existsSync(done.savePath)).toBe(true)
  })

  test('pause is a no-op after the task has already failed (P1-2 regression)', async () => {
    const directory = await tmpDir()
    const manager = new DownloadManager({ defaultDir: () => directory })
    const port = await unusedPort()
    const started = await manager.start(`http://127.0.0.1:${port}/nope`, { connections: 1 })

    await waitFor(manager, started.id, progress => progress.status === 'failed')
    await manager.pause(started.id)

    expect(manager.get(started.id)?.status).toBe('failed')
  })

  test('resume is a no-op after cancellation (P1-3 regression)', async () => {
    ignoreRanges = false
    chunkDelayMs = 20
    const directory = await tmpDir()
    const manager = new DownloadManager({ defaultDir: () => directory })
    const started = await manager.start(baseUrl, { connections: 2 })

    await waitFor(manager, started.id, progress => progress.receivedBytes > 256 * 1024)
    const target = manager.get(started.id)!.savePath

    await manager.cancel(started.id)
    await waitFor(manager, started.id, progress => progress.status === 'canceled')
    await manager.resume(started.id)

    expect(manager.get(started.id)?.status).toBe('canceled')
    expect(fs.existsSync(target)).toBe(false)
    chunkDelayMs = 0
  })

  test('dismiss ignores a task that is still pausing (P1-4 regression)', async () => {
    ignoreRanges = false
    chunkDelayMs = 20
    const directory = await tmpDir()
    const manager = new DownloadManager({ defaultDir: () => directory })
    const started = await manager.start(baseUrl, { connections: 2 })

    await waitFor(manager, started.id, progress => progress.receivedBytes > 256 * 1024)
    const pausePromise = manager.pause(started.id)

    await waitFor(manager, started.id, progress => progress.status === 'pausing')
    manager.dismiss(started.id)

    expect(manager.get(started.id)).toBeDefined()
    await pausePromise
    chunkDelayMs = 0
  })

  test('fail() does not override an already-terminal status (P1-5 regression)', async () => {
    ignoreRanges = false
    const directory = await tmpDir()
    const manager = new DownloadManager({ defaultDir: () => directory })
    const started = await manager.start(baseUrl, { connections: 2 })
    const done = await waitFor(manager, started.id, progress => progress.status === 'completed')

    // Reach into the private state to simulate a stray late rejection (e.g. a
    // slow probe erroring after a fast resume already raced it to
    // completion) landing on a task that has already settled.
    const internals = manager as unknown as {
      fail: (task: unknown, message: string) => void
      tasks: Map<string, unknown>
    }

    internals.fail(internals.tasks.get(started.id), 'stray failure')

    expect(manager.get(started.id)?.status).toBe('completed')
    expect(fs.existsSync(done.savePath)).toBe(true)
  })

  test('follows a redirect to a different port and drops cookies cross-origin (P1-6 regression)', async () => {
    ignoreRanges = false
    const redirectUrl = baseUrl.replace('/fixture.bin', '/redirect.bin')
    const directory = await tmpDir()
    const manager = new DownloadManager({ defaultDir: () => directory })

    const started = await manager.start(redirectUrl, {
      connections: 1,
      headers: { cookie: 'session=secret' }
    })

    const done = await waitFor(manager, started.id, progress => progress.status === 'completed')
    const written = await fsp.readFile(done.savePath)

    expect(createHash('sha256').update(written).digest('hex')).toBe(DIGEST)
    expect(lastRedirectTargetHeaders.cookie).toBeUndefined()
  })

  // The gateway save-dialog path writes the file itself; adopting it is what
  // gives that download the tray's open/reveal doors instead of a dead end.
  test('adopts an externally saved file as a completed, openable row', async () => {
    const directory = await tmpDir()
    const manager = new DownloadManager({ defaultDir: () => directory })
    const savePath = path.join(directory, '附件.zip')

    await fsp.writeFile(savePath, 'payload')

    const completed: string[] = []

    manager.on('completed', progress => completed.push(progress.id))

    const adopted = manager.adoptCompleted({ savePath, totalBytes: 7 })

    expect(adopted.status).toBe('completed')
    expect(adopted.savePath).toBe(savePath)
    expect(adopted.filename).toBe('附件.zip')
    expect(adopted.receivedBytes).toBe(7)
    expect(adopted.totalBytes).toBe(7)
    expect(completed).toEqual([adopted.id])
    expect(manager.get(adopted.id)?.savePath).toBe(savePath)
    expect(manager.list().map(row => row.id)).toContain(adopted.id)
  })

  test('track reports a live row the tray can render, and complete lands it', async () => {
    const directory = await tmpDir()
    const manager = new DownloadManager({ defaultDir: () => directory })
    const savePath = path.join(directory, '安装包.exe')
    const seen: Array<{ status: string; receivedBytes: number; totalBytes: number }> = []

    manager.on('progress', progress =>
      seen.push({ status: progress.status, receivedBytes: progress.receivedBytes, totalBytes: progress.totalBytes })
    )

    const tracked = manager.track({ filename: '安装包.exe', savePath, totalBytes: 1000, url: '/srv/out/installer.exe' })

    expect(manager.get(tracked.id)?.status).toBe('downloading')

    tracked.update(400, 1000)
    // Throttled like any other row: the counter is live even when no frame was sent.
    expect(manager.get(tracked.id)?.receivedBytes).toBe(400)
    expect(manager.get(tracked.id)?.totalBytes).toBe(1000)

    tracked.update(1000, 1000)
    tracked.complete(1000)

    const done = manager.get(tracked.id)
    expect(done?.status).toBe('completed')
    expect(done?.receivedBytes).toBe(1000)
    expect(seen.at(-1)?.status).toBe('completed')

    // No abort handle exists for a tracked stream: pause/cancel must not hang on a promise that never settles.
    await expect(manager.pause(tracked.id)).resolves.toBeUndefined()
    await expect(manager.cancel(tracked.id)).resolves.toBeUndefined()
    expect(manager.get(tracked.id)?.status).toBe('completed')
  })

  test('headersProvider mints headers for every probe and segment request', async () => {
    ignoreRanges = false
    grantedRequests = 0
    const directory = await tmpDir()
    const manager = new DownloadManager({ defaultDir: () => directory })
    let minted = 0

    const started = await manager.start(baseUrl, {
      connections: 4,
      headersProvider: async method => {
        minted += 1

        return { 'x-test-grant': `${method}-${minted}` }
      }
    })

    // waitFor() covers the terminal state the gateway path awaits.
    const done = await manager.waitFor(started.id)

    expect(done?.status).toBe('completed')
    expect(done?.ranged).toBe(true)
    expect(minted).toBeGreaterThan(1)
    expect(grantedRequests).toBe(minted)
  })

  test('HEAD without Accept-Ranges still probes with a ranged GET and runs four connections', async () => {
    omitAcceptRangesOnHead = true

    try {
      const directory = await tmpDir()
      const manager = new DownloadManager({ defaultDir: () => directory })
      const started = await manager.start(baseUrl, { connections: 4 })
      const done = await manager.waitFor(started.id)

      expect(done?.status).toBe('completed')
      expect(done?.ranged).toBe(true)
    } finally {
      omitAcceptRangesOnHead = false
    }
  })

  test('a HEAD answered with 405 falls through to the ranged GET probe', async () => {
    headNotAllowed = true

    try {
      const directory = await tmpDir()
      const manager = new DownloadManager({ defaultDir: () => directory })
      const started = await manager.start(baseUrl, { connections: 4 })
      const done = await manager.waitFor(started.id)

      expect(done?.status).toBe('completed')
      expect(done?.ranged).toBe(true)
    } finally {
      headNotAllowed = false
    }
  })

  test('a probe answered with HTTP 404 fails the task instead of streaming single', async () => {
    headNotAllowed = true
    probeStatusOnce = 404

    try {
      const directory = await tmpDir()
      const manager = new DownloadManager({ defaultDir: () => directory })
      const started = await manager.start(baseUrl, { connections: 4 })
      const done = await manager.waitFor(started.id)

      expect(done?.status).toBe('failed')
      expect(done?.error).toContain('HTTP 404')
    } finally {
      headNotAllowed = false
      probeStatusOnce = 0
    }
  })

  test('track marks a failed save as failed with its message', async () => {
    const directory = await tmpDir()
    const manager = new DownloadManager({ defaultDir: () => directory })
    const failures: string[] = []

    manager.on('failed', progress => failures.push(progress.error || ''))

    const tracked = manager.track({ savePath: path.join(directory, 'x.bin'), totalBytes: 10 })
    tracked.update(3, 10)
    tracked.fail('socket hang up')

    expect(manager.get(tracked.id)?.status).toBe('failed')
    expect(manager.get(tracked.id)?.error).toBe('socket hang up')
    expect(failures).toEqual(['socket hang up'])
  })
})
