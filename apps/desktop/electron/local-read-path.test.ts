import assert from 'node:assert/strict'

import { beforeEach, test, vi } from 'vitest'

// resolveLocalReadPath is the WSL->Windows bridge every file-read boundary must
// route its raw path through on a Windows host. Spy on it so each test asserts
// the boundary *applies* the bridge (and with what argument) rather than
// re-testing the translation itself, which wsl-path-bridge.test.ts already covers.
const { bridge } = vi.hoisted(() => ({ bridge: vi.fn() }))

vi.mock('./wsl-path-bridge', () => ({ resolveLocalReadPath: bridge }))

import {
  readBridged,
  resolveIpcFileReadPath,
  resolveMediaStreamFile,
  resolvePreviewTargetPath
} from './local-read-path'

const BRIDGED = '\\\\wsl.localhost\\Ubuntu\\home\\alex\\file'

beforeEach(() => {
  bridge.mockReset()
  bridge.mockImplementation(() => BRIDGED)
})

// Regression for hermes-agent 123823: the media protocol handler decodes the
// request pathname itself (parseMediaProtocolTarget in media-protocol.ts), so
// the resolveLocalFile boundary must NOT decode or strip leading slashes again.
// The pre-fix wiring ran decodeURIComponent + strip on the already-decoded
// path, turning `/home/...` into a cwd-relative `home/...` that ENOENTs into
// the handler's silent 404, and threw URIError on filenames with a literal `%`.
test('resolveMediaStreamFile (hermes-media:// resolveLocalFile) bridges the already-decoded path unchanged', async () => {
  const result = await resolveMediaStreamFile('/home/alex/My Clips/clip.mp4')

  assert.equal(bridge.mock.calls.length, 1)
  assert.equal(bridge.mock.calls[0][0], '/home/alex/My Clips/clip.mp4')
  assert.equal(result, BRIDGED)
})

test('resolveMediaStreamFile keeps percent-sign bytes in filenames intact', async () => {
  // A filename containing a literal `%` (e.g. "100% clip.mp4") arrives
  // decoded; a second decodeURIComponent would throw URIError.
  await resolveMediaStreamFile('/home/alex/100% clip.mp4')

  assert.equal(bridge.mock.calls.length, 1)
  assert.equal(bridge.mock.calls[0][0], '/home/alex/100% clip.mp4')
})

test('resolveMediaStreamFile tolerates nullish input', async () => {
  const result = await resolveMediaStreamFile(undefined as unknown as string)

  assert.equal(bridge.mock.calls.length, 1)
  assert.equal(bridge.mock.calls[0][0], '')
  assert.equal(result, BRIDGED)
})

test('resolveIpcFileReadPath coerces a nullish path to an empty string before bridging', async () => {
  await resolveIpcFileReadPath(null)

  assert.equal(bridge.mock.calls.length, 1)
  assert.equal(bridge.mock.calls[0][0], '')
})

test('resolvePreviewTargetPath (previewFileTarget) expands and bridges a plain backend target', async () => {
  const expandUserPath = vi.fn((value: string) => value.replace('~', '/home/alex'))

  const result = await resolvePreviewTargetPath('~/docs/readme.md', expandUserPath)

  assert.equal(expandUserPath.mock.calls.length, 1)
  assert.equal(expandUserPath.mock.calls[0][0], '~/docs/readme.md')
  assert.equal(bridge.mock.calls.length, 1)
  assert.equal(bridge.mock.calls[0][0], '/home/alex/docs/readme.md')
  assert.equal(result, BRIDGED)
})

test('resolvePreviewTargetPath passes file: URLs through the bridge without expanding', async () => {
  const expandUserPath = vi.fn((value: string) => value)

  await resolvePreviewTargetPath('file:///home/alex/report.html', expandUserPath)

  assert.equal(expandUserPath.mock.calls.length, 0)
  assert.equal(bridge.mock.calls.length, 1)
  assert.equal(bridge.mock.calls[0][0], 'file:///home/alex/report.html')
})

test('readBridged counts a refused WSL share or /root read as a missing file, and nothing else (#174094)', async () => {
  const codeOf = async (path: string, code: string) => {
    const refuse = async () => {
      throw Object.assign(new Error(code), { code })
    }

    return readBridged(path, refuse).catch(error => error.code)
  }

  const wslRoot = '\\\\wsl.localhost\\Ubuntu\\root\\clip.mp4'

  assert.equal(await readBridged(wslRoot, async path => path), wslRoot)
  assert.equal(await codeOf(wslRoot, 'EPERM'), 'ENOENT')
  assert.equal(await codeOf('\\\\wsl$\\Gone\\workspace\\clip.mp4', 'UNKNOWN'), 'ENOENT')
  assert.equal(await codeOf('/root/clip.mp4', 'EACCES'), 'ENOENT')
  assert.equal(await codeOf(wslRoot, 'sensitive-file'), 'sensitive-file')
  assert.equal(await codeOf('/srv/clip.mp4', 'EACCES'), 'EACCES')
  assert.equal(await codeOf('C:\\clips\\clip.mp4', 'EPERM'), 'EPERM')
  assert.equal(await codeOf('\\\\nas\\share\\clip.mp4', 'EACCES'), 'EACCES')
})
