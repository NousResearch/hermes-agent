import { createHash } from 'node:crypto'
import { execFileSync } from 'node:child_process'
import { createServer } from 'node:http'
import http2 from 'node:http2'
import { mkdtemp, readFile, readdir, rm } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import tls from 'node:tls'
import { fileURLToPath } from 'node:url'
import { afterEach, expect, test, vi } from 'vitest'

// Retries here are real (real servers cut real streams); only the backoff between them is not, or the
// HTTP/2 cut case sleeps 1 s + 1 s + 2 s of its 5 s timeout and a busy runner times it out. The module
// imports timers/promises only for that backoff sleep.
vi.mock('node:timers/promises', async importOriginal => ({ ...await importOriginal(), setTimeout: async () => {} }))
import { describeError, downloadArtifact, stageBundleInputs } from '../tests/install/e2e-assets/bundle-inputs.mjs'
import { validateBundleInputs, validateDownloadedBundle } from '../tests/install/e2e-assets/bundle-manifest.cjs'
import { bundledMatrix, renderMarkdownResults } from '../scripts/sandbox/generate-e2e-matrix.mjs'
import { releaseVersion } from '../scripts/msix-shared.mjs'

const cleanup = []
afterEach(async () => { while (cleanup.length) await cleanup.pop()() })
function fixture(platform = 'windows') {
  const extension = platform === 'windows' ? 'msixbundle' : 'zip'
  return { schema: 1, platform, arch: 'x64', old: {
    tag: 'v1.2.0', version: platform === 'windows' ? '1.2.0.0' : '1.2.0',
    commit: 'a'.repeat(40), identity: 'test.bundle', teamId: 'ABCDEFGHIJ', publisher: 'CN=Test', applicationId: 'Test',
    artifact: { url: `https://example.com/old.${extension}`, sha256: 'a'.repeat(64) }
  }, new: {
    tag: 'v1.3.0', version: platform === 'windows' ? '1.3.0.0' : '1.3.0',
    commit: 'b'.repeat(40), identity: 'test.bundle', teamId: 'ABCDEFGHIJ', publisher: 'CN=Test', applicationId: 'Test',
    artifact: { url: `https://example.com/new.${extension}`, sha256: 'b'.repeat(64) }
  } }
}

test('package transitions are ordered, identity-preserving, and report through the existing family', () => {
  for (const platform of ['windows', 'macos']) {
    const manifest = fixture(platform)
    expect(validateBundleInputs(manifest, platform, 'x64')).toBe(manifest)
    const arm = { ...manifest, arch: 'arm64' }
    expect(validateBundleInputs(arm, platform, 'arm64')).toBe(arm)
    const { include } = bundledMatrix(platform, manifest.old.tag)
    expect(include).toHaveLength(1)
    expect(include[0].update_method).toBe('open-app-update')
    expect(renderMarkdownResults([{ name: `${include[0].name} / e2e`, conclusion: 'failure' }])).toContain('1 failed')
  }
})

// Independent fault inputs apply to remote admission and resumed phases alike.
test.each(['windows', 'macos'])('%s rejects malformed and incompatible pairs', platform => {
  const cases = [
    ['schema', 2, /schema/], ['platform', 'linux', /platform/], ['arch', 'riscv', /architecture/],
    ['arch', 'arm64', /architecture/],
    ['new', null, /tag/], ['new.tag', 'main', /tag/], ['new.commit', 'not-a-commit', /commit/],
    ['new.identity', 4, /identity/], ['new.identity', 'other.bundle', /identity/],
    ['new.commit', 'a'.repeat(40), /commit/], ['new.artifact', null, /SHA-256/],
    ['new.artifact.sha256', ['b'.repeat(64)], /SHA-256/],
    ['new.artifact.sha256', 'A'.repeat(64), /SHA-256/], ['new.artifact.sha256', 'a'.repeat(64), /differ/],
    ['new.artifact.url', '', /url/], ['new.artifact.url', 'http://example.com/new.zip', /HTTPS/],
    ['new.artifact.url', 'https://user:pass@example.com/new.zip', /credentials/],
    ['new.artifact.url', 'https://example.com/new.exe', /artifact/],
    ...(platform === 'windows' ? [
      ['new.version', '1.2.0.0', /increase/], ['new.version', '1.1.9.9', /increase/],
      ['new.version', '1.3.0', /four numeric/], ['new.version', '1.3.65536.0', /16 bits/],
      ['new.publisher', '', /publisher/], ['new.publisher', 'CN=Other', /publisher/],
      ['new.applicationId', 7, /applicationId/], ['new.applicationId', 'Other', /applicationId/],
    ] : [
      ['new.identity', 'TEAM123456', /CFBundleIdentifier/], ['new.version', '1.9.0', /match/],
      ['new.teamId', ['ABCDEFGHIJ'], /teamId/], ['new.teamId', '', /teamId/], ['new.teamId', 'OTHER12345', /signing team/],
    ]),
  ]
  const oldCases = cases.filter(([field]) => field.startsWith('new') && field !== 'new.version')
    .map(([field, value, diagnostic]) => [field.replace(/^new/, 'old'),
      field === 'new.commit' && value === 'a'.repeat(40) ? 'b'.repeat(40) :
        field === 'new.artifact.sha256' && value === 'a'.repeat(64) ? 'b'.repeat(64) : value, diagnostic])
  oldCases.push(...(platform === 'windows' ? [
    ['old.version', '1.3.0.0', /increase/], ['old.version', '1.4.0.0', /increase/],
    ['old.version', '1.2.0', /four numeric/], ['old.version', '1.2.65536.0', /16 bits/],
  ] : [['old.version', '1.9.0', /match/]]))
  for (const [field, value, diagnostic] of [...cases, ...oldCases]) {
    const bad = fixture(platform), keys = field.split('.')
    const last = keys.pop()
    keys.reduce((object, key) => object[key], bad)[last] = value
    expect(() => validateBundleInputs(bad, platform, 'x64'), field).toThrow(diagnostic)
    expect(() => validateDownloadedBundle(bad, platform, 'x64'), field).toThrow(diagnostic)
  }
  expect(() => validateBundleInputs(fixture(platform), platform, 'riscv')).toThrow('Unsupported')
  expect(() => validateBundleInputs(fixture(platform), platform, 'arm64')).toThrow('architecture')
  const pair = fixture(platform)
  if (platform === 'macos') {
    pair.new.tag = 'canary.20260907T000000Z-v1.3.0'; pair.new.version = releaseVersion(pair.new.tag)
    expect(() => validateBundleInputs(pair, platform, 'x64')).toThrow('channel')
    pair.new.tag = pair.old.tag; pair.new.version = pair.old.version
    expect(() => validateBundleInputs(pair, platform, 'x64')).toThrow('increase')
  } else {
    for (const [old, newer] of [['1.2.3.9', '1.2.3.10'], ['1.2.65535.0', '1.3.0.0']]) {
      pair.old.version = old; pair.new.version = newer
      expect(validateBundleInputs(pair, platform, 'x64')).toBe(pair)
    }
  }
})

test.each(['windows', 'macos'])('%s staging and resumed validation use actual files and reject tampering', async platform => {
  // These bytes test download integrity only, not native package acceptance.
  const bytes = { old: Buffer.from('old transport payload'), new: Buffer.from('new transport payload') }
  const manifest = fixture(platform)
  const server = createServer((req, res) => {
    res.end(req.url === '/manifest.json' ? JSON.stringify(manifest) : bytes[req.url.slice(1).split('.')[0]])
  })
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve))
  cleanup.push(() => new Promise(resolve => { server.closeAllConnections(); server.close(resolve) }))
  const directory = await mkdtemp(path.join(os.tmpdir(), 'bundle-input-test-'))
  cleanup.push(() => rm(directory, { recursive: true, force: true }))
  const base = `http://127.0.0.1:${server.address().port}`
  for (const slot of ['old', 'new']) {
    manifest[slot].artifact.url = `${base}/${slot}.${platform === 'windows' ? 'msixbundle' : 'zip'}`
    manifest[slot].artifact.sha256 = createHash('sha256').update(bytes[slot]).digest('hex')
  }
  const out = path.join(directory, 'good')
  const manifestSha256 = createHash('sha256').update(JSON.stringify(manifest)).digest('hex')
  await expect(stageBundleInputs({ manifestUrl: `${base}/manifest.json`, platform, arch: 'x64', out, manifestSha256: '0'.repeat(64) })).rejects.toThrow('manifest SHA-256')
  await expect(stageBundleInputs({ manifestUrl: `${base}/manifest.json`, platform, arch: 'x64', out, expectedCommit: 'c'.repeat(40) })).rejects.toThrow('workflow SHA')
  const filename = await stageBundleInputs({ manifestUrl: `${base}/manifest.json`, platform, arch: 'x64', out, manifestSha256 })
  const result = JSON.parse(await readFile(filename, 'utf8'))
  expect(validateDownloadedBundle(result, platform, 'x64')).toBe(result)
  // Native Mac resume uses require(), not an ESM-only import.
  const validator = fileURLToPath(new URL('../tests/install/e2e-assets/bundle-manifest.cjs', import.meta.url))
  execFileSync(process.execPath, ['-e', 'require(process.argv[1]).validateDownloadedBundle(require(process.argv[2]), process.argv[3], "x64")', validator, filename, platform])
  for (const slot of ['old', 'new']) {
    for (const missing of [undefined, path.join(directory, 'missing'), directory]) {
      const bad = structuredClone(result); bad[slot].artifact.path = missing
      expect(() => validateDownloadedBundle(bad, platform, 'x64')).toThrow('artifact.path')
    }
  }
  const altered = structuredClone(result); altered.new.commit = altered.old.commit
  expect(() => validateDownloadedBundle(altered, platform, 'x64')).toThrow('commit')
  for (const slot of ['old', 'new']) expect(await readFile(result[slot].artifact.path)).toEqual(bytes[slot])
  manifest.old.artifact.sha256 = 'c'.repeat(64)
  const bad = path.join(directory, 'bad')
  await expect(stageBundleInputs({ manifestUrl: `${base}/manifest.json`, platform, arch: 'x64', out: bad })).rejects.toThrow('SHA-256')
  expect(await readdir(bad)).toEqual([])
})

test('explicit bundled routes refuse absent package inputs instead of reporting a skipped pass', async () => {
  const directory = await mkdtemp(path.join(os.tmpdir(), 'bundle-plan-test-'))
  cleanup.push(() => rm(directory, { recursive: true, force: true }))
  const script = fileURLToPath(new URL('../tests/install/e2e-assets/bundle-plan.mjs', import.meta.url))
  const env = { ...process.env, BUNDLE_WINDOWS_MANIFEST: '', BUNDLE_MACOS_MANIFEST: '',
    GITHUB_OUTPUT: path.join(directory, 'output'), GITHUB_STEP_SUMMARY: path.join(directory, 'summary') }
  expect(() => execFileSync(process.execPath, [script], { env: { ...env, BUNDLE_ROUTE: 'windows-bundled' }, stdio: 'pipe' })).toThrow()
  execFileSync(process.execPath, [script], { env: { ...env, BUNDLE_ROUTE: 'all' }, stdio: 'pipe' })
  expect(await readFile(env.GITHUB_STEP_SUMMARY, 'utf8')).toContain('no signed package pair supplied')
  expect(await readFile(env.GITHUB_OUTPUT, 'utf8')).toContain('windows={"include":[]}')
})

test('a download whose connection resets mid-body is retried, a wrong digest is not', async () => {
  const bytes = Buffer.from('x'.repeat(4096))
  let requests = 0
  const server = createServer((req, res) => {
    requests++
    if (requests === 1) {
      res.writeHead(200, { 'content-length': String(bytes.length) })
      res.write(bytes.subarray(0, 100), () => res.socket.destroy())
      return
    }
    res.end(bytes)
  })
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve))
  cleanup.push(() => new Promise(resolve => { server.closeAllConnections(); server.close(resolve) }))
  const directory = await mkdtemp(path.join(os.tmpdir(), 'bundle-retry-test-'))
  cleanup.push(() => rm(directory, { recursive: true, force: true }))
  const url = `http://127.0.0.1:${server.address().port}/new.zip`
  const sha256 = createHash('sha256').update(bytes).digest('hex')
  await downloadArtifact({ url, sha256 }, path.join(directory, 'new.zip'))
  expect(requests).toBe(2)
  expect((await readFile(path.join(directory, 'new.zip'))).equals(bytes)).toBe(true)
  requests = 1
  await expect(downloadArtifact({ url, sha256: 'f'.repeat(64) }, path.join(directory, 'bad.zip'))).rejects.toThrow('SHA-256 mismatch')
  expect(requests).toBe(2)
})

test('a chunk whose HTTP/2 stream is reset mid-body is retried, and the bytes still match the pin', async () => {
  // Node 26's fetch reaches the CDN over HTTP/2; a RST_STREAM ends the body as TypeError('terminated')
  // caused by ERR_HTTP2_STREAM_ERROR. The release A/B's background NEW download died on that, unretried.
  const payload = Buffer.alloc(24_576)
  for (let i = 0; i < payload.length; i++) payload[i] = i % 251
  const sha = createHash('sha256').update(payload).digest('hex')
  const requests = []
  let resets = 0
  const fetchImpl = async (_url, init) => {
    const [, first, last] = /bytes=(\d+)-(\d+)/.exec(init.headers.Range)
    const start = Number(first)
    const end = Math.min(Number(last), payload.length - 1)
    requests.push(start)
    const slice = payload.subarray(start, end + 1)
    const body = start === 8192 && resets++ === 0
      ? new ReadableStream({
          start(controller) {
            controller.enqueue(slice.subarray(0, 1024))
            controller.error(new TypeError('terminated', {
              cause: Object.assign(new Error('Stream closed with error code NGHTTP2_INTERNAL_ERROR'), { code: 'ERR_HTTP2_STREAM_ERROR' }),
            }))
          },
        })
      : slice
    return new Response(body, {
      status: 206,
      headers: { 'content-range': `bytes ${start}-${end}/${payload.length}`, 'content-length': String(slice.length) },
    })
  }
  const directory = await mkdtemp(path.join(os.tmpdir(), 'bundle-h2-reset-test-'))
  cleanup.push(() => rm(directory, { recursive: true, force: true }))
  const out = path.join(directory, 'new.msixbundle')
  await downloadArtifact({ url: 'https://cdn.example.com/new.msixbundle', sha256: sha }, out, { chunkBytes: 8192, concurrency: 1, fetchImpl })
  expect((await readFile(out)).equals(payload)).toBe(true)
  expect(resets).toBe(2)
  expect(requests).toEqual([0, 8192, 8192, 16384])
})

const hasOpenssl = (() => { try { execFileSync('openssl', ['version'], { stdio: 'ignore' }); return true } catch { return false } })()

test.skipIf(!hasOpenssl)('a real HTTP/2 body cut mid-stream is retried and its failure names the cause chain', async () => {
  // After a reset mid-body, Node 26's fetch reports `TypeError: terminated` caused by either
  // a Content-Length mismatch or the HTTP/2 stream error itself.
  const directory = await mkdtemp(path.join(os.tmpdir(), 'bundle-h2-cut-test-'))
  cleanup.push(() => rm(directory, { recursive: true, force: true }))
  const [keyFile, certFile] = [path.join(directory, 'key.pem'), path.join(directory, 'cert.pem')]
  execFileSync('openssl', ['req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-keyout', keyFile, '-out', certFile,
    '-days', '1', '-subj', '/CN=127.0.0.1', '-addext', 'subjectAltName=IP:127.0.0.1'], { stdio: 'ignore' })
  const cert = await readFile(certFile, 'utf8')
  const trusted = tls.getCACertificates('default')
  tls.setDefaultCACertificates([...trusted, cert])
  cleanup.push(() => tls.setDefaultCACertificates(trusted))

  const payload = Buffer.alloc(24_576)
  for (let i = 0; i < payload.length; i++) payload[i] = i % 251
  const sha256 = createHash('sha256').update(payload).digest('hex')
  const requests = []
  let cut = () => false
  const server = http2.createSecureServer({ key: await readFile(keyFile), cert })
  server.on('stream', (stream, headers) => {
    stream.on('error', () => {})
    const range = /bytes=(\d+)-(\d+)/.exec(headers.range || '')
    const start = range ? Number(range[1]) : 0
    const end = range ? Math.min(Number(range[2]), payload.length - 1) : payload.length - 1
    requests.push(start)
    const slice = payload.subarray(start, end + 1)
    stream.respond(range
      ? { ':status': 206, 'content-range': `bytes ${start}-${end}/${payload.length}`, 'content-length': slice.length }
      : { ':status': 200, 'content-length': slice.length })
    if (!cut(start)) { stream.end(slice); return }
    stream.write(slice.subarray(0, 1024), () => setTimeout(() => stream.close(http2.constants.NGHTTP2_INTERNAL_ERROR), 20))
  })
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve))
  cleanup.push(() => new Promise(resolve => server.close(resolve)))
  const url = `https://127.0.0.1:${server.address().port}/new.msixbundle`
  const logged = vi.spyOn(console, 'error').mockImplementation(() => {})
  cleanup.push(() => logged.mockRestore())

  // One chunk cut once: retried in place, and the retry line names the transport code.
  let cuts = 0
  cut = start => start === 8192 && cuts++ === 0
  const out = path.join(directory, 'new.msixbundle')
  await downloadArtifact({ url, sha256 }, out, { chunkBytes: 8192, concurrency: 1 })
  expect((await readFile(out)).equals(payload)).toBe(true)
  expect(requests).toEqual([0, 8192, 8192, 16384])
  expect(logged.mock.calls.flat().join('\n')).toMatch(/transient network failure \(attempt 1 of 3\): TypeError: terminated <- caused by \w+ \[(?:UND_ERR_RES_CONTENT_LENGTH_MISMATCH|ERR_HTTP2_STREAM_ERROR)\]: /)

  // Every attempt cut: three attempts, then the failure carries a cause chain naming the code.
  requests.length = 0
  cut = () => true
  const error = await downloadArtifact({ url, sha256 }, path.join(directory, 'always-cut.msixbundle'), { chunkBytes: 1 << 20, concurrency: 1 })
    .then(() => null, caught => caught)
  expect(error?.message).toBe('terminated')
  // Attempt 1 is the range probe plus its sequential fallback; attempts 2 and 3 are sequential GETs.
  expect(requests).toHaveLength(4)
  expect(describeError(error)).toMatch(/^TypeError: terminated <- caused by \w+ \[(?:UND_ERR_RES_CONTENT_LENGTH_MISMATCH|ERR_HTTP2_STREAM_ERROR)\]: /)
})

test('ranged download fetches chunks concurrently, retries a reset chunk, and stages old/new in parallel', async () => {
  const payloadOld = Buffer.alloc(40_000, 0x41)
  const payloadNew = Buffer.alloc(40_000, 0x42)
  for (let i = 0; i < payloadOld.length; i++) {
    payloadOld[i] = (i * 31) & 0xff
    payloadNew[i] = (i * 17 + 7) & 0xff
  }
  const manifest = fixture('windows')
  const seenSlots = new Set()
  let releaseBarrier
  const bothArrived = new Promise(resolve => { releaseBarrier = resolve })
  const seenRanges = []
  let failedOnce = false

  const server = createServer((req, res) => {
    if (req.url === '/manifest.json') {
      res.end(JSON.stringify(manifest))
      return
    }
    const slot = req.url === '/old.msixbundle' ? 'old' : 'new'
    const payload = slot === 'old' ? payloadOld : payloadNew
    const range = req.headers.range
    if (range) seenRanges.push(`${slot}:${range}`)
    seenSlots.add(slot)
    if (seenSlots.size === 2) releaseBarrier()
    const match = /^bytes=(\d+)-(\d+)$/.exec(range || '')
    const send = () => {
      if (!match) {
        res.writeHead(200, { 'content-length': String(payload.length) })
        res.end(payload)
        return
      }
      const start = Number(match[1])
      const end = Math.min(Number(match[2]), payload.length - 1)
      const slice = payload.subarray(start, end + 1)
      if (slot === 'new' && start > 0 && !failedOnce) {
        failedOnce = true
        res.writeHead(206, {
          'content-range': `bytes ${start}-${end}/${payload.length}`,
          'content-length': String(slice.length),
          etag: '"v1"',
        })
        res.write(slice.subarray(0, 10), () => res.socket.destroy())
        return
      }
      res.writeHead(206, {
        'content-range': `bytes ${start}-${end}/${payload.length}`,
        'content-length': String(slice.length),
        etag: '"v1"',
      })
      res.end(slice)
    }
    // Wait briefly so serial downloads cannot satisfy bothArrived before timing out.
    if (match && Number(match[1]) === 0) {
      Promise.race([bothArrived, new Promise((_, reject) => setTimeout(() => reject(new Error('serial download')), 2000))])
        .then(send, () => { res.statusCode = 500; res.end('serial') })
      return
    }
    send()
  })
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve))
  cleanup.push(() => new Promise(resolve => { server.closeAllConnections(); server.close(resolve) }))
  const directory = await mkdtemp(path.join(os.tmpdir(), 'bundle-ranged-test-'))
  cleanup.push(() => rm(directory, { recursive: true, force: true }))
  const base = `http://127.0.0.1:${server.address().port}`
  manifest.old.artifact = { url: `${base}/old.msixbundle`, sha256: createHash('sha256').update(payloadOld).digest('hex') }
  manifest.new.artifact = { url: `${base}/new.msixbundle`, sha256: createHash('sha256').update(payloadNew).digest('hex') }

  const out = path.join(directory, 'ranged')
  const filename = await stageBundleInputs({
    manifestUrl: `${base}/manifest.json`,
    platform: 'windows',
    arch: 'x64',
    out,
    chunkBytes: 8192,
    concurrency: 3,
  })
  const staged = JSON.parse(await readFile(filename, 'utf8'))
  expect((await readFile(staged.old.artifact.path)).equals(payloadOld)).toBe(true)
  expect((await readFile(staged.new.artifact.path)).equals(payloadNew)).toBe(true)
  expect(failedOnce).toBe(true)
  expect(seenRanges.some(r => r.startsWith('old:bytes=8192-'))).toBe(true)
  expect(seenRanges.some(r => r.startsWith('new:bytes=8192-'))).toBe(true)
})

test('falls back to sequential GET when high-offset range requests fail and aborts peers cleanly before cleanup', async () => {
  const payloadOld = Buffer.alloc(30_000, 0x5a)
  const payloadNew = Buffer.alloc(30_000, 0x6b)
  let fullGetCount = 0
  const server = createServer((req, res) => {
    if (req.url === '/manifest.json') {
      res.end(JSON.stringify(manifest))
      return
    }
    if (req.url === '/slow.msixbundle') {
      // Never finishes quickly; verifies peer abort completes before cleanup.
      res.writeHead(200, { 'content-length': String(payloadNew.length) })
      res.write(payloadNew.subarray(0, 64))
      return
    }
    const range = req.headers.range
    if (req.url === '/range-fail.msixbundle') {
      if (range && range.startsWith('bytes=0-')) {
        const end = 8191
        res.writeHead(206, {
          'content-range': `bytes 0-${end}/${payloadOld.length}`,
          'content-length': String(end + 1),
        })
        res.end(payloadOld.subarray(0, end + 1))
        return
      }
      if (range) {
        res.writeHead(503)
        res.end('range stalled')
        return
      }
      fullGetCount += 1
      res.writeHead(200, { 'content-length': String(payloadOld.length) })
      res.end(payloadOld)
      return
    }
    res.writeHead(200, { 'content-length': String(payloadNew.length) })
    res.end(payloadNew)
  })
  const manifest = fixture('windows')
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve))
  cleanup.push(() => new Promise(resolve => { server.closeAllConnections(); server.close(resolve) }))
  const directory = await mkdtemp(path.join(os.tmpdir(), 'bundle-fallback-test-'))
  cleanup.push(() => rm(directory, { recursive: true, force: true }))
  const base = `http://127.0.0.1:${server.address().port}`
  const oldSha = createHash('sha256').update(payloadOld).digest('hex')
  const newSha = createHash('sha256').update(payloadNew).digest('hex')

  manifest.old.artifact = { url: `${base}/range-fail.msixbundle`, sha256: oldSha }
  manifest.new.artifact = { url: `${base}/ok.msixbundle`, sha256: newSha }
  const outOk = path.join(directory, 'fallback')
  const filename = await stageBundleInputs({
    manifestUrl: `${base}/manifest.json`,
    platform: 'windows',
    arch: 'x64',
    out: outOk,
    chunkBytes: 8192,
    concurrency: 2,
  })
  const staged = JSON.parse(await readFile(filename, 'utf8'))
  expect((await readFile(staged.old.artifact.path)).equals(payloadOld)).toBe(true)
  expect((await readFile(staged.new.artifact.path)).equals(payloadNew)).toBe(true)
  expect(fullGetCount).toBe(1)

  // Peer failure aborts the slow download and leaves zero staged/partial files behind.
  manifest.old.artifact = { url: `${base}/ok.msixbundle`, sha256: '0'.repeat(64) }
  manifest.new.artifact = { url: `${base}/slow.msixbundle`, sha256: newSha }
  const outFail = path.join(directory, 'aborted')
  await expect(stageBundleInputs({
    manifestUrl: `${base}/manifest.json`,
    platform: 'windows',
    arch: 'x64',
    out: outFail,
    chunkBytes: 8192,
    concurrency: 2,
  })).rejects.toThrow(/SHA-256 mismatch/)
  const { readdir } = await import('node:fs/promises')
  expect(await readdir(outFail)).toEqual([])
})

test('falls back immediately to sequential GET on cold Cloudflare cache fill without high-offset ranges', async () => {
  const payloadOld = Buffer.alloc(30_000, 0x33)
  const payloadNew = Buffer.alloc(30_000, 0x44)
  const highRanges = []
  let fullGets = 0
  const server = createServer((req, res) => {
    if (req.url === '/manifest.json') {
      res.end(JSON.stringify(manifest))
      return
    }
    const payload = req.url === '/miss.msixbundle' ? payloadOld : payloadNew
    const range = req.headers.range
    if (range) {
      if (!range.startsWith('bytes=0-')) highRanges.push(`${req.url}:${range}`)
      const end = 8191
      const headers = {
        'content-range': `bytes 0-${end}/${payload.length}`,
        'content-length': String(end + 1),
      }
      if (req.url === '/miss.msixbundle') {
        headers['cf-cache-status'] = 'MISS'
      } else {
        headers['cf-cache-status'] = 'HIT'
        headers.age = '0'
      }
      res.writeHead(206, headers)
      res.end(payload.subarray(0, end + 1))
      return
    }
    fullGets += 1
    res.writeHead(200, { 'content-length': String(payload.length) })
    res.end(payload)
  })
  const manifest = fixture('windows')
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve))
  cleanup.push(() => new Promise(resolve => { server.closeAllConnections(); server.close(resolve) }))
  const directory = await mkdtemp(path.join(os.tmpdir(), 'bundle-cdn-fill-test-'))
  cleanup.push(() => rm(directory, { recursive: true, force: true }))
  const base = `http://127.0.0.1:${server.address().port}`
  manifest.old.artifact = { url: `${base}/miss.msixbundle`, sha256: createHash('sha256').update(payloadOld).digest('hex') }
  manifest.new.artifact = { url: `${base}/age0.msixbundle`, sha256: createHash('sha256').update(payloadNew).digest('hex') }

  const filename = await stageBundleInputs({
    manifestUrl: `${base}/manifest.json`,
    platform: 'windows',
    arch: 'x64',
    out: path.join(directory, 'out'),
    chunkBytes: 8192,
    concurrency: 2,
  })
  const staged = JSON.parse(await readFile(filename, 'utf8'))
  expect((await readFile(staged.old.artifact.path)).equals(payloadOld)).toBe(true)
  expect((await readFile(staged.new.artifact.path)).equals(payloadNew)).toBe(true)
  expect(highRanges).toEqual([])
  expect(fullGets).toBe(2)
})

test('switches to sequential GET when every range probe fails with 503 or malformed 206', async () => {
  const payloadOld = Buffer.alloc(30_000, 0x71)
  const payloadNew = Buffer.alloc(30_000, 0x72)
  let fullGets = 0
  const server = createServer((req, res) => {
    if (req.url === '/manifest.json') {
      res.end(JSON.stringify(manifest))
      return
    }
    const payload = req.url === '/probe-503.msixbundle' ? payloadOld : payloadNew
    if (req.headers.range) {
      if (req.url === '/probe-503.msixbundle') {
        res.writeHead(503)
        res.end('no range')
        return
      }
      // Malformed 206 with missing Content-Range must be discarded and recovered via plain GET.
      res.writeHead(206, { 'content-length': '8192' })
      res.end(payload.subarray(0, 8192))
      return
    }
    fullGets += 1
    res.writeHead(200, { 'content-length': String(payload.length) })
    res.end(payload)
  })
  const manifest = fixture('windows')
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve))
  cleanup.push(() => new Promise(resolve => { server.closeAllConnections(); server.close(resolve) }))
  const directory = await mkdtemp(path.join(os.tmpdir(), 'bundle-probe-fallback-test-'))
  cleanup.push(() => rm(directory, { recursive: true, force: true }))
  const base = `http://127.0.0.1:${server.address().port}`
  manifest.old.artifact = { url: `${base}/probe-503.msixbundle`, sha256: createHash('sha256').update(payloadOld).digest('hex') }
  manifest.new.artifact = { url: `${base}/malformed-206.msixbundle`, sha256: createHash('sha256').update(payloadNew).digest('hex') }

  const filename = await stageBundleInputs({
    manifestUrl: `${base}/manifest.json`,
    platform: 'windows',
    arch: 'x64',
    out: path.join(directory, 'out'),
    chunkBytes: 8192,
    concurrency: 2,
  })
  const staged = JSON.parse(await readFile(filename, 'utf8'))
  expect((await readFile(staged.old.artifact.path)).equals(payloadOld)).toBe(true)
  expect((await readFile(staged.new.artifact.path)).equals(payloadNew)).toBe(true)
  expect(fullGets).toBe(2)
})

test('rejects HTTPS-to-HTTP redirect downgrades and does not mask high-offset TLS errors with a full GET', async () => {
  const payload = Buffer.alloc(30_000, 0x88)
  const sha = createHash('sha256').update(payload).digest('hex')
  const directory = await mkdtemp(path.join(os.tmpdir(), 'bundle-sec-test-'))
  cleanup.push(() => rm(directory, { recursive: true, force: true }))

  // 1. HTTPS -> HTTP redirect downgrade must be rejected without following the Location.
  const followed = []
  const redirectFetch = async (url, init) => {
    followed.push({ url, redirect: init?.redirect })
    return new Response(null, {
      status: 302,
      headers: { location: 'http://cdn.example.com/pkg.msixbundle' },
    })
  }
  await expect(downloadArtifact(
    { url: 'https://cdn.example.com/pkg.msixbundle', sha256: sha },
    path.join(directory, 'downgrade.msixbundle'),
    { chunkBytes: 8192, concurrency: 2, fetchImpl: redirectFetch },
  )).rejects.toThrow(/downgraded HTTPS/)
  expect(followed).toEqual([{ url: 'https://cdn.example.com/pkg.msixbundle', redirect: 'manual' }])

  // 2. High-offset TLS/SSL verification & handshake failures must fail immediately with zero full GET fallback.
  for (const code of ['UNABLE_TO_VERIFY_LEAF_SIGNATURE', 'INVALID_PURPOSE', 'ERR_SSL_WRONG_VERSION_NUMBER']) {
    let fullGetCount = 0
    const tlsFetch = async (_url, init) => {
      const range = init?.headers?.Range
      if (!range) {
        fullGetCount += 1
        return new Response(payload, { status: 200, headers: { 'content-length': String(payload.length) } })
      }
      if (range.startsWith('bytes=0-')) {
        return new Response(payload.subarray(0, 8192), {
          status: 206,
          headers: { 'content-range': `bytes 0-8191/${payload.length}`, 'content-length': '8192' },
        })
      }
      throw new TypeError('fetch failed', {
        cause: Object.assign(new Error(`tls error ${code}`), { code }),
      })
    }
    await expect(downloadArtifact(
      { url: 'https://cdn.example.com/pkg.msixbundle', sha256: sha },
      path.join(directory, `tls-${code}.msixbundle`),
      { chunkBytes: 8192, concurrency: 2, fetchImpl: tlsFetch },
    )).rejects.toThrow(/fetch failed/)
    expect(fullGetCount).toBe(0)
  }

  // 3. Programmatic URL object targeting non-loopback HTTP manifest is rejected before any fetch.
  let manifestFetches = 0
  await expect(stageBundleInputs({
    manifestUrl: new URL('http://cdn.example.com/manifest.json'),
    platform: 'windows',
    arch: 'x64',
    out: path.join(directory, 'bad-manifest'),
    fetchImpl: async () => { manifestFetches += 1; return new Response('{}') },
  })).rejects.toThrow(/artifact\.url/)
  expect(manifestFetches).toBe(0)

  // 4. Whole-object 206 whose body resets mid-stream falls back to sequential plain GET.
  let plainGets = 0
  const resetWhole206Fetch = async (_url, init) => {
    if (init?.headers?.Range) {
      const stream = new ReadableStream({
        start(controller) {
          controller.enqueue(payload.subarray(0, 1024))
          controller.error(new TypeError('terminated'))
        },
      })
      return new Response(stream, {
        status: 206,
        headers: {
          'content-range': `bytes 0-${payload.length - 1}/${payload.length}`,
          'content-length': String(payload.length),
        },
      })
    }
    plainGets += 1
    return new Response(payload, { status: 200, headers: { 'content-length': String(payload.length) } })
  }
  const whole206Out = path.join(directory, 'whole206-fallback.msixbundle')
  await downloadArtifact(
    { url: 'https://cdn.example.com/pkg.msixbundle', sha256: sha },
    whole206Out,
    { chunkBytes: 65536, concurrency: 2, fetchImpl: resetWhole206Fetch },
  )
  expect((await readFile(whole206Out)).equals(payload)).toBe(true)
  expect(plainGets).toBe(1)

  // 5. Body-stream TypeError('terminated') wrapping a TLS record error must NOT fall back to full GET.
  let bodyTlsPlainGets = 0
  const bodyTlsFetch = async (_url, init) => {
    if (!init?.headers?.Range) {
      bodyTlsPlainGets += 1
      return new Response(payload, { status: 200, headers: { 'content-length': String(payload.length) } })
    }
    const stream = new ReadableStream({
      start(controller) {
        controller.enqueue(payload.subarray(0, 1024))
        controller.error(new TypeError('terminated', {
          cause: Object.assign(new Error('bad record mac'), { code: 'ERR_SSL_SSLV3_ALERT_BAD_RECORD_MAC' }),
        }))
      },
    })
    return new Response(stream, {
      status: 206,
      headers: {
        'content-range': `bytes 0-8191/${payload.length}`,
        'content-length': '8192',
      },
    })
  }
  await expect(downloadArtifact(
    { url: 'https://cdn.example.com/pkg.msixbundle', sha256: sha },
    path.join(directory, 'body-tls.msixbundle'),
    { chunkBytes: 8192, concurrency: 2, fetchImpl: bodyTlsFetch },
  )).rejects.toThrow(/terminated/)
  expect(bodyTlsPlainGets).toBe(0)
})

