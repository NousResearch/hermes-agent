import crypto from 'node:crypto'
import fs from 'node:fs'
import http from 'node:http'
import type { AddressInfo } from 'node:net'
import os from 'node:os'
import path from 'node:path'

import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import { httpStatusError } from './api-transport'
import { createBackendJsonFetcher } from './backend-json-fetch'
import type { DesktopRemoteRoute } from './desktop-remote-route'
import {
  createLocalFileUploader,
  localFileJson,
  LocalFileUpload,
  MULTIPART_MIN_BYTES,
  requestPayload,
  sendLocalFile,
  StreamedBody,
  writePayload
} from './local-file-upload'
import { profileRequestSource } from './profile-api-redial'

const IMAGE = '/api/chat/image-upload'
const CLIP = '/api/chat/media-upload'
const BIG = MULTIPART_MIN_BYTES + 12_345

let dir: string

beforeEach(() => {
  dir = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-upload-')))
})

afterEach(() => {
  fs.rmSync(dir, { force: true, recursive: true })
})

const sha = (data: Buffer) => crypto.createHash('sha256').update(data).digest('hex')

function write(name: string, size: number) {
  const file = path.join(dir, name)
  const data = crypto.randomBytes(size)
  fs.writeFileSync(file, data)

  return { data, file }
}

interface Seen {
  body: Buffer
  headers: http.IncomingHttpHeaders
  kind: 'empty form' | 'json' | 'multipart'
}

type Answer = (seen: Seen) => { body: unknown; status: number }

const ok = { body: { mime_type: 'x/y', path: '/stored' }, status: 200 }
const streams: Answer = ({ kind }) =>
  kind === 'empty form' ? { body: { detail: 'Upload needs one file part' }, status: 400 } : ok

// A gateway from before multipart: measured on the unpatched server, a text form is a 422 and one with
// real file bytes a 500 (it cannot describe binary input in its own 422).
const jsonOnly: Answer = ({ kind }) =>
  kind === 'json'
    ? ok
    : kind === 'empty form'
      ? { body: { detail: [{ loc: ['body'], type: 'model_attributes_type' }] }, status: 422 }
      : { body: 'Internal Server Error', status: 500 }

async function gateway<T>(answer: Answer, run: (baseUrl: string, seen: Seen[]) => Promise<T>): Promise<T> {
  const seen: Seen[] = []

  const server = http.createServer(async (req, res) => {
    const chunks: Buffer[] = []

    try {
      for await (const chunk of req) {
        chunks.push(chunk)
      }
    } catch {
      return // the client gave up mid-body
    }

    const body = Buffer.concat(chunks)
    const multipart = req.headers['content-type']?.startsWith('multipart/form-data')
    const kind = !multipart ? 'json' : body.includes('filename="') ? 'multipart' : 'empty form'
    const entry: Seen = { body, headers: req.headers, kind }
    seen.push(entry)
    const { body: reply, status } = answer(entry)
    res.writeHead(status, { 'Content-Type': 'application/json' })
    res.end(JSON.stringify(reply))
  })

  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))

  try {
    return await run(`http://127.0.0.1:${(server.address() as AddressInfo).port}`, seen)
  } finally {
    server.closeAllConnections()
    await new Promise(resolve => server.close(resolve))
  }
}

/** main.ts's fetchJson around the parts under test: payload, headers, write, status error. */
function fetchJson(url: string, _token: unknown, options: { body?: unknown; method?: string; upload?: unknown }) {
  return new Promise<unknown>((resolve, reject) => {
    const { body, contentType } = requestPayload(options)

    const req = http.request(url, {
      headers: { 'Content-Type': contentType, ...(body ? { 'Content-Length': String(body.length) } : {}) },
      method: options.method
    })

    req.on('error', reject)
    req.on('response', res => {
      const chunks: Buffer[] = []
      res.on('data', chunk => chunks.push(chunk))
      res.on('end', () => {
        const text = Buffer.concat(chunks).toString()

        if ((res.statusCode ?? 0) >= 400) {
          reject(httpStatusError(res.statusCode, text))
        } else {
          resolve(JSON.parse(text))
        }
      })
    })
    writePayload(req, body)
  })
}

function uploader(baseUrl: string, overrides: { cookie?: ReturnType<typeof vi.fn>; imageMaxBytes?: number } = {}) {
  const fetchJsonForBackend = createBackendJsonFetcher({
    ensureNativeAccessToken: async () => null,
    fetchJson: fetchJson as never,
    fetchJsonViaOauthSession: (overrides.cookie ?? vi.fn()) as never
  })

  const log = vi.fn()

  const upload = createLocalFileUploader({
    destination: () => baseUrl,
    imageMaxBytes: () => overrides.imageMaxBytes ?? 16 * 1024 * 1024,
    log,
    mimeTypeForPath: file =>
      file.endsWith('.png') ? 'image/png' : file.endsWith('.mp4') ? 'video/mp4' : 'application/octet-stream',
    send: request =>
      fetchJsonForBackend(
        { authMode: overrides.cookie ? 'oauth' : undefined, baseUrl, token: 't' },
        request.path as string,
        {
          method: request.method as string,
          upload: request.upload
        }
      )
  })

  return { log, upload: (request: Record<string, unknown>) => upload(null, request) }
}

function multipartFile({ body, headers }: Seen) {
  const boundary = /boundary=(.+)$/.exec(headers['content-type']!)![1]
  const start = body.indexOf('\r\n\r\n') + 4
  const end = body.length - `\r\n--${boundary}--\r\n`.length
  expect(body.subarray(end).toString()).toBe(`\r\n--${boundary}--\r\n`)

  return { data: body.subarray(start, end), head: body.subarray(0, start).toString() }
}

test.each([
  [IMAGE, 'shot.png', 'image/png'],
  [CLIP, 'clip.mp4', 'video/mp4']
])('%s streams the file itself to a gateway that takes it', async (route, name, mime) => {
  const { data, file } = write(name, BIG)

  await gateway(streams, async (baseUrl, seen) => {
    expect(await uploader(baseUrl).upload({ filePath: file, filename: name, path: route })).toEqual(ok.body)
    expect(seen.map(entry => entry.kind)).toEqual(['empty form', 'multipart'])
    const sent = multipartFile(seen[1])
    expect(sha(sent.data)).toBe(sha(data))
    expect(sent.head).toContain(`filename="${name}"\r\nContent-Type: ${mime}`)
    expect(Number(seen[1].headers['content-length'])).toBe(seen[1].body.length)
  })
})

test('an older gateway gets the base64 JSON, and never the file as multipart', async () => {
  const { data, file } = write('shot.png', BIG)

  await gateway(jsonOnly, async (baseUrl, seen) => {
    expect(await uploader(baseUrl).upload({ filePath: file, filename: 'shot.png', path: IMAGE })).toEqual(ok.body)
    expect(seen.map(entry => entry.kind)).toEqual(['empty form', 'json'])
    expect(seen[1].headers['content-type']).toBe('application/json')
    expect(JSON.parse(seen[1].body.toString())).toEqual({
      data_url: `data:image/png;base64,${data.toString('base64')}`,
      filename: 'shot.png'
    })
  })
})

test.each([415, 422])('a multipart upload refused with %i is sent again as JSON', async status => {
  const { file } = write('clip.mp4', BIG)
  const refuses: Answer = seen => (seen.kind === 'multipart' ? { body: { detail: 'no' }, status } : streams(seen))

  await gateway(refuses, async (baseUrl, seen) => {
    await uploader(baseUrl).upload({ filePath: file, filename: 'clip.mp4', path: CLIP })
    expect(seen.map(entry => entry.kind)).toEqual(['empty form', 'multipart', 'json'])
  })
})

test('a refusal of the file itself is reported, not sent again', async () => {
  const { file } = write('shot.png', BIG)

  const refuses: Answer = seen =>
    seen.kind === 'multipart' ? { body: { detail: 'Unsupported image type' }, status: 400 } : streams(seen)

  await gateway(refuses, async (baseUrl, seen) => {
    const { log, upload } = uploader(baseUrl)
    await expect(upload({ filePath: file, filename: 'shot.png', path: IMAGE })).rejects.toThrow(
      '400: {"detail":"Unsupported image type"}'
    )
    expect(seen).toHaveLength(2)
    expect(log).toHaveBeenCalledWith(expect.stringContaining('POST /api/chat/image-upload'))
  })
})

test('an upload that is not signed in stops at the empty form', async () => {
  const { file } = write('shot.png', BIG)

  await gateway(
    () => ({ body: { detail: 'Unauthorized' }, status: 401 }),
    async (baseUrl, seen) => {
      await expect(
        uploader(baseUrl).upload({ filePath: file, filename: 'shot.png', path: IMAGE })
      ).rejects.toMatchObject({ statusCode: 401 })
      expect(seen.map(entry => entry.kind)).toEqual(['empty form'])
    }
  )
})

test('a small file goes straight out as JSON', async () => {
  const { file } = write('dot.png', 68)

  await gateway(streams, async (baseUrl, seen) => {
    await uploader(baseUrl).upload({ filePath: file, filename: 'dot.png', path: IMAGE })
    expect(seen.map(entry => entry.kind)).toEqual(['json'])
  })
})

test('a cookie-session gateway still gets its upload, as the JSON body it always got', async () => {
  const { data, file } = write('shot.png', BIG)
  const cookie = vi.fn(async () => ok.body)

  await uploader('http://gateway.invalid', { cookie }).upload({ filePath: file, filename: 'shot.png', path: IMAGE })

  expect(cookie).toHaveBeenCalledExactlyOnceWith(
    `http://gateway.invalid${IMAGE}`,
    expect.objectContaining({
      body: { data_url: `data:image/png;base64,${data.toString('base64')}`, filename: 'shot.png' },
      method: 'POST'
    })
  )
})

test.each([0, 1, 2, 3, 196_607, 196_608, 196_609, 400_001])(
  'streamed JSON of %i bytes equals JSON.stringify',
  async size => {
    const { data, file } = write('a.png', size)
    const filename = 'Über "größe"\\\n\u2028.png'
    const handle = await fs.promises.open(file)

    try {
      const upload = new LocalFileUpload(handle, size, 'image/png', filename)
      const parts: Buffer[] = []
      let length = 0

      await sendLocalFile(upload, async (body: StreamedBody) => {
        length = body.length

        for await (const chunk of body.chunks()) {
          parts.push(chunk)
        }
      })

      const want = { data_url: `data:image/png;base64,${data.toString('base64')}`, filename }
      expect(Buffer.concat(parts).equals(Buffer.from(JSON.stringify(want)))).toBe(true)
      expect(length).toBe(Buffer.concat(parts).length)
      expect(await localFileJson(upload)).toEqual(want)
    } finally {
      await handle.close()
    }
  }
)

test('a file cut short while it streams fails the upload instead of sending other bytes', async () => {
  const { file } = write('clip.mp4', 4 * BIG)

  const cuts: Answer = seen => {
    if (seen.kind === 'empty form') {
      fs.truncateSync(file, 1000)
    }

    return streams(seen)
  }

  await gateway(cuts, async (baseUrl, seen) => {
    await expect(uploader(baseUrl).upload({ filePath: file, filename: 'clip.mp4', path: CLIP })).rejects.toThrow(
      'changed while it was being uploaded'
    )
    expect(seen.map(entry => entry.kind)).toEqual(['empty form'])
  })
})

test('an answer before the end of the file is read, and the rest is not sent', async () => {
  const { file } = write('clip.mp4', 48 * 1024 * 1024)
  let received = 0

  const server = http.createServer((req, res) => {
    req.on('data', chunk => {
      received += chunk.length
      // Answered at once; the unread rest stays in the socket.
      req.pause()

      if (!res.headersSent) {
        res.writeHead(413, { 'Content-Type': 'application/json' })
        res.end('{"detail":"Clip is too large; cap is 64 MB"}')
      }
    })
  })

  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))
  const handle = await fs.promises.open(file)

  try {
    const body = requestPayload({
      upload: new StreamedBody('x/y', 48 * 1024 * 1024, () => handle.createReadStream({ autoClose: false }))
    })
    const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}/`
    await expect(fetchJson(url, null, { method: 'POST', upload: body.body })).rejects.toThrow(
      '413: {"detail":"Clip is too large; cap is 64 MB"}'
    )
    expect(received).toBeLessThan(1024 * 1024)
  } finally {
    await handle.close()
    server.closeAllConnections()
    await new Promise(resolve => server.close(resolve))
  }
})

test('the renderer can only send files it could already read, and only to the chat routes', async () => {
  const send = vi.fn()
  const upload = createLocalFileUploader({
    destination: () => 'local',
    imageMaxBytes: () => 1000,
    log: vi.fn(),
    mimeTypeForPath: () => 'image/png',
    send
  })
  const { file } = write('shot.png', 500)
  const big = write('big.png', 1001).file
  const secret = path.join(dir, '.ssh', 'id_rsa')
  fs.mkdirSync(path.dirname(secret))
  fs.writeFileSync(secret, 'key')
  fs.writeFileSync(path.join(dir, '.env'), 'KEY=1')
  const link = path.join(dir, 'link.png')
  fs.symlinkSync(secret, link)

  const refused = [
    { filePath: file, path: '/api/files/upload-stream' },
    { filePath: file, path: `${IMAGE}?x=1` },
    { filePath: file, path: '/api/plugins/evil/upload' },
    { filePath: file },
    { filePath: '', path: IMAGE },
    { filePath: `${file}\0.png`, path: IMAGE },
    { filePath: dir, path: IMAGE },
    { filePath: path.join(dir, 'missing.png'), path: IMAGE },
    { filePath: secret, path: IMAGE },
    { filePath: secret, path: CLIP },
    { filePath: link, path: IMAGE },
    { filePath: path.join(dir, '.env'), path: CLIP },
    { filePath: big, path: IMAGE }
  ]

  for (const request of refused) {
    await expect(upload(null, { filename: 'a.png', ...request }), JSON.stringify(request)).rejects.toThrow()
  }

  expect(send).not.toHaveBeenCalled()

  // Only the named fields travel on: a renderer cannot smuggle a method, body or header along.
  await upload(null, {
    body: 'x',
    connectionId: 'c',
    filePath: file,
    filename: 'a.png',
    headers: {},
    method: 'DELETE',
    path: IMAGE,
    profile: 'p'
  })
  expect(send).toHaveBeenCalledExactlyOnceWith({
    connectionId: 'c',
    method: 'POST',
    passive: undefined,
    path: IMAGE,
    profile: 'p',
    upload: expect.any(LocalFileUpload)
  })
})

/** An upload with no connection id, dialed the way main does: the primary is read when the request is sent. */
async function uploadWhileSwitching(when: 'dialing' | 'never' | 'opening', connectionId?: string) {
  const { data, file } = write('shot.png', BIG)

  return gateway(streams, (first, firstSeen) =>
    gateway(streams, async (second, secondSeen) => {
      let primary = first
      const switchPrimary = () => {
        primary = second
      }

      const fetchJsonForBackend = createBackendJsonFetcher({
        ensureNativeAccessToken: async () => null,
        fetchJson: fetchJson as never,
        fetchJsonViaOauthSession: vi.fn() as never
      })

      const upload = createLocalFileUploader({
        destination: (profile, route) =>
          profileRequestSource(
            profile,
            route,
            () => ({ primaryProfile: 'default', primaryRemoteActive: true }),
            () => ({ authMode: 'token', kind: 'remote', source: 'settings', url: primary }) as DesktopRemoteRoute
          ),
        imageMaxBytes: () => 16 * 1024 * 1024,
        log: vi.fn(),
        mimeTypeForPath: () => 'image/png',
        send: async request => {
          if (when === 'dialing') {
            switchPrimary()
          }

          await Promise.resolve()

          return fetchJsonForBackend({ baseUrl: connectionId ? first : primary, token: 't' }, request.path as string, {
            method: 'POST',
            upload: request.upload
          })
        }
      })

      const open = fs.promises.open.bind(fs.promises)

      const opening = vi.spyOn(fs.promises, 'open').mockImplementation(async (...args) => {
        if (when === 'opening') {
          switchPrimary()
        }

        return open(...args)
      })

      try {
        const request = { connectionId, filePath: file, filename: 'shot.png', path: IMAGE, profile: 'work' }
        const result = await upload(null, request).catch((error: Error) => error.message)

        return { data, first: firstSeen, result, second: secondSeen }
      } finally {
        opening.mockRestore()
      }
    })
  )
}

test.each(['opening', 'dialing'] as const)(
  'a primary switched while %s refuses an unpinned upload before any byte leaves',
  async when => {
    const { first, result, second } = await uploadWhileSwitching(when)

    expect([...first, ...second]).toEqual([])
    expect(result).toBe('Submission destination changed; retry from the original session')
  }
)

test('an unpinned upload still streams to an unchanged primary, and a pinned one ignores the switch', async () => {
  for (const { data, first, result, second } of [
    await uploadWhileSwitching('never'),
    await uploadWhileSwitching('opening', 'c1')
  ]) {
    expect(result).toEqual(ok.body)
    expect(first.map(entry => entry.kind)).toEqual(['empty form', 'multipart'])
    expect(sha(multipartFile(first[1]).data)).toBe(sha(data))
    expect(second).toEqual([])
  }
})

test('a renderer in-memory upload keeps its multipart framing', () => {
  const bytes = crypto.randomBytes(100)
  const { body, contentType } = requestPayload({
    upload: { bytes: new Uint8Array(bytes).buffer, contentType: 'text/plain', filename: 'a"\r\nb.txt' }
  })
  const boundary = /boundary=(.+)$/.exec(contentType)![1]

  expect(
    (body as Buffer).equals(
      Buffer.concat([
        Buffer.from(
          `--${boundary}\r\nContent-Disposition: form-data; name="file"; filename="a___b.txt"\r\nContent-Type: text/plain\r\n\r\n`
        ),
        bytes,
        Buffer.from(`\r\n--${boundary}--\r\n`)
      ])
    )
  ).toBe(true)
})
