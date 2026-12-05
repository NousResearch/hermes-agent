import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'
import path from 'node:path'

import { test } from 'vitest'

import { pathForRegistryBackendRequest } from './connection-config'
import type { PumpDeps } from './gateway-file-download'
import {
  downloadTempPath,
  filenameFromContentDisposition,
  gatewayFilePath,
  gatewayFileRequestPaths,
  isNotFoundError,
  nativeGatewayPath,
  parseDataUrlToBuffer,
  pumpStreamToFile,
  resolveGatewayFileBackend,
  saveDialogFilters,
  writeBufferToFile
} from './gateway-file-download'

// A Readable-like response driven manually in tests.
class FakeResponse extends EventEmitter {
  paused = false
  resumed = false
  destroyed = false

  pause() {
    this.paused = true
  }

  resume() {
    this.resumed = true
  }

  destroy() {
    this.destroyed = true
  }
}

// A write stream that records writes and lets tests control backpressure.
class FakeWriteStream extends EventEmitter {
  chunks: Buffer[] = []
  ended = false
  destroyed = false
  private writeReturns: boolean[]

  constructor(writeReturns: boolean[] = [], { opens = true }: { opens?: boolean } = {}) {
    super()
    this.writeReturns = writeReturns

    // Like fs.WriteStream: 'open' fires once the exclusive create succeeded.
    // `opens: false` models a create that fails before any file exists.
    if (opens) {
      queueMicrotask(() => this.emit('open'))
    }
  }

  write(chunk: Buffer): boolean {
    this.chunks.push(chunk)

    return this.writeReturns.length ? this.writeReturns.shift()! : true
  }

  end(cb: () => void) {
    this.ended = true
    cb()
  }

  // Like fs.WriteStream: the descriptor is released asynchronously and 'close'
  // fires afterwards.
  destroy() {
    this.destroyed = true
    queueMicrotask(() => this.emit('close'))
  }
}

// Deps recorder shared by the pumpStreamToFile tests: captures every path the
// pump opens, renames, or unlinks so each test can assert the destination itself
// was never touched before the body finished.
function recordingDeps(ws: FakeWriteStream, { renameError }: { renameError?: Error } = {}) {
  const opened: string[] = []
  const renamed: Array<[string, string]> = []
  const unlinked: string[] = []

  const deps: PumpDeps = {
    createWriteStream: (p: string) => {
      opened.push(p)

      return ws as never
    },
    rename: async (from: string, to: string) => {
      if (renameError) {
        throw renameError
      }

      renamed.push([from, to])
    },
    unlink: async (p: string) => {
      unlinked.push(p)
    }
  }

  return { deps, opened, renamed, unlinked }
}

// Separator-agnostic: path.join emits backslashes on Windows, so the expectation
// is "short hidden .part name, same directory as the destination", not a
// literal POSIX string.
const TEMP_BASENAME = /^\.hermes-download-[0-9a-f]{8}\.part$/

// path.join normalizes separators (``/tmp`` -> ``\\tmp`` on Windows) while the
// literal destination strings in these tests do not, so compare normalized forms.
function assertTempPathBeside(tempPath: string, destPath: string) {
  assert.equal(
    path.normalize(path.dirname(tempPath)),
    path.normalize(path.dirname(destPath)),
    'temp file must sit beside the destination'
  )
  assert.match(path.basename(tempPath), TEMP_BASENAME)
}

test('downloadTempPath stays beside the destination with a short, random per-call name', () => {
  const a = downloadTempPath('/tmp/out.bin')
  const b = downloadTempPath('/tmp/out.bin')

  assertTempPathBeside(a, '/tmp/out.bin')
  assertTempPathBeside(b, '/tmp/out.bin')
  assert.notEqual(a, b, 'two concurrent saves into the same directory must not share a temp file')

  // The temp name must not grow with the user's filename: a destination near the
  // filesystem's name limit still gets a temp file that fits beside it.
  const longName = `/downloads/${'x'.repeat(250)}.bin`

  assert.equal(path.normalize(path.dirname(downloadTempPath(longName))), path.normalize(path.dirname(longName)))
  assert.ok(path.basename(downloadTempPath(longName)).length < 40)
})

test('pumpStreamToFile waits for the descriptor to close before renaming when the stream supports close()', async () => {
  const res = new FakeResponse()
  const order: string[] = []

  class ClosingWriteStream extends FakeWriteStream {
    close(cb: (err?: Error | null) => void) {
      order.push('close')
      // Like fs.WriteStream: end the stream, release the fd, then call back.
      this.ended = true
      setTimeout(() => cb(), 0)
    }
  }

  const ws = new ClosingWriteStream()
  const { deps, renamed } = recordingDeps(ws)

  deps.rename = async (from, to) => {
    order.push('rename')
    renamed.push([from, to])
  }

  const promise = pumpStreamToFile(res as never, '/tmp/out.bin', deps)

  res.emit('data', Buffer.from('abc'))
  res.emit('end')

  await promise

  assert.deepEqual(order, ['close', 'rename'])
  assert.equal(renamed.length, 1)
  assert.equal(renamed[0][1], '/tmp/out.bin')
})

test('pumpStreamToFile applies backpressure: pauses on a full buffer and resumes on drain', async () => {
  const res = new FakeResponse()
  const ws = new FakeWriteStream([false]) // first write signals "buffer full"
  const { deps } = recordingDeps(ws)

  const promise = pumpStreamToFile(res as never, '/tmp/out.bin', deps)

  res.emit('data', Buffer.from('big-chunk'))
  assert.equal(res.paused, true, 'source should be paused when write() returns false')
  assert.equal(res.resumed, false)

  ws.emit('drain')
  assert.equal(res.resumed, true, 'source should resume after the write stream drains')

  res.emit('end')
  await promise
})

test('pumpStreamToFile removes only the temp file and rejects on a write error', async () => {
  const res = new FakeResponse()
  const ws = new FakeWriteStream()
  const { deps, opened, renamed, unlinked } = recordingDeps(ws)

  const promise = pumpStreamToFile(res as never, '/tmp/out.bin', deps)

  res.emit('data', Buffer.from('abc'))
  ws.emit('error', new Error('ENOSPC: disk full'))

  await assert.rejects(promise, /disk full/)
  assert.deepEqual(unlinked, [opened[0]])
  assertTempPathBeside(unlinked[0], '/tmp/out.bin')
  assert.deepEqual(renamed, [], 'a failed body must never be moved onto the destination')
  assert.equal(res.destroyed, true, 'source should be torn down on write failure')
})

test('pumpStreamToFile waits for the write stream to close before unlinking the temp file', async () => {
  const res = new FakeResponse()
  const order: string[] = []

  class SlowCloseWriteStream extends FakeWriteStream {
    destroy() {
      this.destroyed = true
      order.push('destroy')
      // Release the fd later than a microtask: cleanup must still wait for it.
      setTimeout(() => {
        order.push('close')
        this.emit('close')
      }, 5)
    }
  }

  const ws = new SlowCloseWriteStream()
  const { deps, opened, unlinked } = recordingDeps(ws)

  deps.unlink = async (p: string) => {
    order.push('unlink')
    unlinked.push(p)
  }

  const promise = pumpStreamToFile(res as never, '/tmp/out.bin', deps)

  res.emit('data', Buffer.from('abc'))
  res.emit('error', new Error('socket hang up'))

  await assert.rejects(promise, /socket hang up/)
  assert.deepEqual(order, ['destroy', 'close', 'unlink'])
  assert.deepEqual(unlinked, [opened[0]])
})

test('writeBufferToFile leaves the destination untouched when the write fails after open', async () => {
  // fs.WriteStream surfaces a write failure before 'finish', never after, so
  // the fake errors from write() itself.
  class FailingWriteStream extends FakeWriteStream {
    write(chunk: Buffer): boolean {
      super.write(chunk)
      this.emit('error', new Error('ENOSPC: disk full'))

      return true
    }
  }

  const ws = new FailingWriteStream()
  const { deps, opened, renamed, unlinked } = recordingDeps(ws)

  await assert.rejects(writeBufferToFile(Buffer.from('whole body'), '/tmp/out.bin', deps), /disk full/)
  assert.ok(!opened.includes('/tmp/out.bin'))
  assert.deepEqual(unlinked, [opened[0]], 'only the owned temp file is removed')
  assert.deepEqual(renamed, [])
})

test('parseDataUrlToBuffer decodes base64 payloads', () => {
  const buffer = parseDataUrlToBuffer('data:text/markdown;base64,IyByZXBvcnQ=')

  assert.equal(buffer.toString('utf8'), '# report')
})

test('parseDataUrlToBuffer decodes percent-encoded (non-base64) payloads', () => {
  const buffer = parseDataUrlToBuffer('data:text/plain,hello%20world')

  assert.equal(buffer.toString('utf8'), 'hello world')
})

test('parseDataUrlToBuffer throws on a malformed data URL', () => {
  assert.throws(() => parseDataUrlToBuffer('not-a-data-url'), /Malformed data URL/)
})

test('filenameFromContentDisposition prefers filename* and reduces to a basename', () => {
  assert.equal(
    filenameFromContentDisposition("attachment; filename*=UTF-8''report%20with%20spaces.pdf"),
    'report with spaces.pdf'
  )
  assert.equal(filenameFromContentDisposition('attachment; filename="report.md"'), 'report.md')
  // A traversal attempt in the header cannot escape the chosen directory.
  assert.equal(filenameFromContentDisposition('attachment; filename="../../etc/passwd"'), 'passwd')
  assert.equal(filenameFromContentDisposition(''), '')
  assert.equal(filenameFromContentDisposition(undefined), '')
})

test('gatewayFilePath preserves bare paths and file:// URLs for gateway-native conversion', () => {
  assert.equal(gatewayFilePath('/Users/me/report.md'), '/Users/me/report.md')
  assert.equal(gatewayFilePath('file:///Users/me/a%20b.md'), 'file:///Users/me/a%20b.md')
  assert.equal(gatewayFilePath(''), '')
  assert.equal(gatewayFilePath(null), '')
})

test('nativeGatewayPath maps the slash-prefixed drive form a MEDIA card delivers', () => {
  // The reported bug: a card for `MEDIA:C:\Users\fabio\Downloads\report.zip`
  // renders to `#media:%2FC%3A%5CUsers%5Cfabio%5CDownloads%5Creport.zip`, so the
  // Download button sent the gateway `/C:/Users/...` and it answered 404.
  assert.equal(
    nativeGatewayPath('/C:/Users/fabio/Downloads/report.zip', 'win32'),
    'C:\\Users\\fabio\\Downloads\\report.zip'
  )
  assert.equal(nativeGatewayPath('/C:/Users/me/notes.md', 'win32'), 'C:\\Users\\me\\notes.md')
  assert.equal(nativeGatewayPath('C:/Users/me/notes.md', 'win32'), 'C:\\Users\\me\\notes.md')
  assert.equal(nativeGatewayPath('C:\\Users\\me\\notes.md', 'win32'), 'C:\\Users\\me\\notes.md')
  // Mixed spellings from one delivery still land on one native path.
  assert.equal(nativeGatewayPath('/C:\\Users/me\\notes.md', 'win32'), 'C:\\Users\\me\\notes.md')
})

test('nativeGatewayPath leaves POSIX, MSYS and file: spellings alone', () => {
  const posix = [
    '/home/hermes/report.md',
    // MSYS drive mounts are NOT native Windows paths — the gateway 404s either
    // way, but rewriting `/c/Users/...` into `c:\Users\...` would be worse.
    '/c/Users/me/notes.md',
    '~/notes.md',
    'relative/notes.md',
    'file:///C:/Users/me/a%20b.md'
  ]

  for (const candidate of posix) {
    assert.equal(nativeGatewayPath(candidate, 'win32'), candidate)
  }

  // A POSIX client handling its own POSIX gateway keeps everything as sent.
  assert.equal(nativeGatewayPath('/home/hermes/report.md', 'linux'), '/home/hermes/report.md')
  assert.equal(nativeGatewayPath('/C:/Users/me/x', 'darwin'), '/C:/Users/me/x')
})

test('nativeGatewayPath hands the gateway a path its own resolver maps to the same file', () => {
  // Contract with the gateway's `/api/fs` resolver: it resolves a bare drive
  // path as absolute, but treats a leading-slash drive form as a rooted path
  // with no drive and appends it to its process cwd. Pin the equivalence the
  // desktop depends on without booting the gateway.
  const delivered = '/C:/Users/fabio/Downloads/BP-PedidosAbertos-BluePrism-download.zip'
  const native = nativeGatewayPath(delivered, 'win32')

  assert.equal(native, 'C:\\Users\\fabio\\Downloads\\BP-PedidosAbertos-BluePrism-download.zip')
  // Both sides go through the Windows resolver: the injected platform is
  // `win32`, while the bare `path` import is POSIX on the Linux CI lane and
  // would resolve the backslash string against that host's cwd instead.
  assert.equal(
    path.win32.resolve(native),
    path.win32.resolve('C:/Users/fabio/Downloads/BP-PedidosAbertos-BluePrism-download.zip')
  )
  // The old spelling is what made the gateway append it to its own cwd instead.
  assert.notEqual(path.win32.resolve(native), path.win32.resolve('C:/Users/fabio/hermes-agent', delivered))
})

test('nativeGatewayPath is a no-op for empty input', () => {
  assert.equal(nativeGatewayPath('', 'win32'), '')
  assert.equal(nativeGatewayPath('   ', 'win32'), '')
})

test('gatewayFileRequestPaths keeps streaming and fallback requests on the same registered backend', () => {
  const paths = gatewayFileRequestPaths('/srv/output/image one.png', requestPath =>
    pathForRegistryBackendRequest(requestPath, 'research', { sharedRemote: true })
  )

  assert.deepEqual(paths, {
    dataUrl: '/api/fs/read-data-url?path=%2Fsrv%2Foutput%2Fimage+one.png&profile=research',
    download: '/api/fs/download?path=%2Fsrv%2Foutput%2Fimage+one.png&profile=research'
  })
})

test('an explicit backup download route replaces the workspace route and has no data-URL twin', () => {
  const archive = '/home/u/.hermes/backups/hermes backup.zip'
  const downloadPath = `/api/ops/backup/download?archive=${encodeURIComponent(archive)}`

  const paths = gatewayFileRequestPaths(
    archive,
    requestPath => pathForRegistryBackendRequest(requestPath, 'research', { sharedRemote: true }),
    undefined,
    downloadPath
  )

  const download = new URL(paths.download, 'http://hermes.local')
  assert.equal(paths.dataUrl, undefined)
  assert.equal(download.pathname, '/api/ops/backup/download')
  assert.deepEqual(
    [...download.searchParams],
    [
      ['archive', archive],
      ['profile', 'research']
    ]
  )

  for (const rejected of [
    '/api/fs/download?path=%2Fetc%2Fpasswd',
    '/api/ops/backup/download',
    '/api/ops/backup/download?archive=a.zip&path=%2Fetc%2Fpasswd',
    'https://evil.example/api/ops/backup/download?archive=a.zip'
  ]) {
    assert.throws(
      () => gatewayFileRequestPaths(archive, requestPath => requestPath, undefined, rejected),
      /Unsupported/
    )
  }
})

test('isNotFoundError matches only HTTP 404', () => {
  const notFound: any = new Error('404: missing')

  notFound.statusCode = 404
  assert.equal(isNotFoundError(notFound), true)

  const forbidden: any = new Error('403: nope')

  forbidden.statusCode = 403
  assert.equal(isNotFoundError(forbidden), false)
  assert.equal(isNotFoundError(new Error('plain')), false)
  assert.equal(isNotFoundError(null), false)
})

test('resolveGatewayFileBackend pins registered files to their owning connection', async () => {
  const calls: string[] = []

  const route = await resolveGatewayFileBackend(
    { connectionId: '  work-ssh  ', profile: ' default ' },
    {
      ensureLegacy: async profile => {
        calls.push(`legacy:${profile}`)

        return { baseUrl: 'http://local.invalid' }
      },
      ensureRegistry: async (connectionId, profile) => {
        calls.push(`registry:${connectionId}:${profile}`)

        return { baseUrl: 'http://ssh.invalid' }
      }
    }
  )

  assert.deepEqual(calls, ['registry:work-ssh:default'])
  assert.deepEqual(route, {
    connection: { baseUrl: 'http://ssh.invalid' },
    connectionId: 'work-ssh',
    profile: 'default'
  })
})

test('resolveGatewayFileBackend preserves the legacy route when no connection owns the file', async () => {
  const calls: string[] = []

  const route = await resolveGatewayFileBackend(
    { profile: 'coder' },
    {
      ensureLegacy: async profile => {
        calls.push(`legacy:${profile}`)

        return { baseUrl: 'http://local.invalid' }
      },
      ensureRegistry: async connectionId => {
        calls.push(`registry:${connectionId}`)

        return { baseUrl: 'http://remote.invalid' }
      }
    }
  )

  assert.deepEqual(calls, ['legacy:coder'])
  assert.equal(route.connectionId, null)
  assert.equal(route.profile, 'coder')
  assert.deepEqual(route.connection, { baseUrl: 'http://local.invalid' })
})

// #92480: a .pptx saved through the gateway dialog arrived as a typeless
// "File". The name reaching the dialog was correct; the dialog had no file
// type to keep it with, so Windows had no default extension to append.
test('saveDialogFilters offers the download own type before All Files', () => {
  assert.deepEqual(saveDialogFilters('Presentation_2026-08-14.pptx'), [
    { name: 'PPTX File', extensions: ['pptx'] },
    { name: 'All Files', extensions: ['*'] }
  ])
  assert.deepEqual(saveDialogFilters('report.pdf'), [
    { name: 'PDF File', extensions: ['pdf'] },
    { name: 'All Files', extensions: ['*'] }
  ])
})

test('saveDialogFilters keeps All Files last so any name stays saveable', () => {
  // The escape hatch must survive every branch: a filter list without it turns
  // a save dialog into a rename requirement.
  for (const name of ['a.pptx', 'a.tar.gz', 'noext', '.gitignore', '', null]) {
    const filters = saveDialogFilters(name)

    assert.deepEqual(filters[filters.length - 1], { name: 'All Files', extensions: ['*'] })
  }
})

test('saveDialogFilters normalizes case and reads only the last extension', () => {
  assert.deepEqual(saveDialogFilters('SHOUTING.PDF')[0], { name: 'PDF File', extensions: ['pdf'] })
  // Not 'tar.gz': the shell appends one extension, and gz is the one the name
  // actually ends with.
  assert.deepEqual(saveDialogFilters('archive.tar.gz')[0], { name: 'GZ File', extensions: ['gz'] })
})

test('saveDialogFilters falls back to All Files when there is no usable extension', () => {
  // A dotfile has no extension in path.extname terms, and inventing one from
  // the basename would offer to save .gitignore as "GITIGNORE File".
  assert.deepEqual(saveDialogFilters('.gitignore'), [{ name: 'All Files', extensions: ['*'] }])
  assert.deepEqual(saveDialogFilters('README'), [{ name: 'All Files', extensions: ['*'] }])
  assert.deepEqual(saveDialogFilters(''), [{ name: 'All Files', extensions: ['*'] }])
  assert.deepEqual(saveDialogFilters(undefined), [{ name: 'All Files', extensions: ['*'] }])
})

test('saveDialogFilters refuses an extension it cannot vouch for', () => {
  // The name can come from a server-supplied Content-Disposition header, so the
  // extension is whitelisted rather than merely extracted. Rejection is not a
  // failure: it saves under All Files, which is today's behavior.
  assert.deepEqual(saveDialogFilters('x.' + 'a'.repeat(17)), [{ name: 'All Files', extensions: ['*'] }])
  assert.deepEqual(saveDialogFilters('x.p p t'), [{ name: 'All Files', extensions: ['*'] }])
  assert.deepEqual(saveDialogFilters('x.pp*t'), [{ name: 'All Files', extensions: ['*'] }])
  assert.deepEqual(saveDialogFilters('x.p;t'), [{ name: 'All Files', extensions: ['*'] }])
})

test('saveDialogFilters reads the basename, not a directory component', () => {
  // filenameFromContentDisposition already reduces to a basename; this makes
  // the helper safe on its own rather than only in that company.
  assert.deepEqual(saveDialogFilters('/tmp/a.pdf/report.pptx')[0], {
    name: 'PPTX File',
    extensions: ['pptx']
  })
})
