import { randomBytes } from 'node:crypto'
import type { FileHandle } from 'node:fs/promises'
import type { ClientRequest } from 'node:http'
import { extname } from 'node:path'
import { Readable } from 'node:stream'

import { CHAT_IMAGE_MIME_BY_EXTENSION } from '../../shared/src/chat-image'

import { readJsonErrorBody, readStatusCode } from './api-transport'
import { formatApiRequestFailure } from './desktop-log-line'
import { ATTACHMENT_UPLOAD_DEFAULT_MAX_BYTES, openFileForIpc, resolveRequestedPathForIpc } from './hardening'
import { resolveIpcFileReadPath } from './local-read-path'

/** A request body main writes chunk by chunk, so the file is never held whole. */
export class StreamedBody {
  constructor(
    readonly contentType: string,
    readonly length: number,
    readonly chunks: () => AsyncIterable<Buffer>
  ) {}
}

/** A local file main checked and opened for upload; whoever opened it closes it. */
export class LocalFileUpload {
  constructor(
    readonly handle: FileHandle,
    readonly size: number,
    readonly mimeType: string,
    readonly filename: string,
    /** Throws once the backend this upload was meant for is no longer the one it would reach. */
    readonly assertDestination: () => void = () => {}
  ) {}
}

interface BytesUpload {
  bytes: ArrayBuffer
  contentType?: string
  filename?: string
}

/** Below this, asking the gateway whether it streams costs more than base64's extra third. */
export const MULTIPART_MIN_BYTES = 512 * 1024

/** What a gateway that streams uploads answers an empty form (hermes_cli/web_upload_limit.py). */
const EMPTY_FORM_ANSWER = 'Upload needs one file part'

// A multiple of 3: the base64 of each chunk then joins without padding in the middle.
const CHUNK_BYTES = 192 * 1024

async function* fileChunks({ filename, handle, size }: LocalFileUpload): AsyncGenerator<Buffer> {
  for (let position = 0; position < size; ) {
    const chunk = Buffer.allocUnsafe(Math.min(CHUNK_BYTES, size - position))

    for (let filled = 0; filled < chunk.length; ) {
      const { bytesRead } = await handle.read(chunk, filled, chunk.length - filled, position + filled)

      if (!bytesRead) {
        throw new Error(`${filename} changed while it was being uploaded.`)
      }

      filled += bytesRead
    }

    position += chunk.length
    yield chunk
  }
}

/** The single-file multipart/form-data framing FastAPI `UploadFile` endpoints read. */
function multipartFrame(filename: unknown, mimeType: unknown) {
  const boundary = `----hermes-${randomBytes(12).toString('hex')}`
  const name = String(filename || 'file').replace(/["\r\n]/g, '_')

  return {
    contentType: `multipart/form-data; boundary=${boundary}`,
    empty: Buffer.from(`--${boundary}--\r\n`),
    head: Buffer.from(
      `--${boundary}\r\n` +
        `Content-Disposition: form-data; name="file"; filename="${name}"\r\n` +
        `Content-Type: ${mimeType || 'application/octet-stream'}\r\n\r\n`
    ),
    tail: Buffer.from(`\r\n--${boundary}--\r\n`)
  }
}

function multipartFileBody(file: LocalFileUpload): StreamedBody {
  const { contentType, head, tail } = multipartFrame(file.filename, file.mimeType)

  return new StreamedBody(contentType, head.length + file.size + tail.length, async function* () {
    yield head
    yield* fileChunks(file)
    yield tail
  })
}

/** The bytes `JSON.stringify({ data_url, filename })` gives, without building that string. */
function jsonFileBody(file: LocalFileUpload): StreamedBody {
  const head = Buffer.from(`{"data_url":${JSON.stringify(`data:${file.mimeType};base64,`).slice(0, -1)}`)
  const tail = Buffer.from(`","filename":${JSON.stringify(file.filename)}}`)
  const length = head.length + 4 * Math.ceil(file.size / 3) + tail.length

  return new StreamedBody('application/json', length, async function* () {
    yield head

    for await (const chunk of fileChunks(file)) {
      yield Buffer.from(chunk.toString('base64'), 'latin1')
    }

    yield tail
  })
}

/** The same JSON body as an object, for the cookie transport, which only sends whole bodies. */
export async function localFileJson(file: LocalFileUpload): Promise<{ data_url: string; filename: string }> {
  const chunks: Buffer[] = []

  for await (const chunk of fileChunks(file)) {
    chunks.push(chunk)
  }

  return { data_url: `data:${file.mimeType};base64,${Buffer.concat(chunks).toString('base64')}`, filename: file.filename }
}

/** Whether the route takes the file itself, asked with an empty form. An older gateway answers that
 *  with 422; a real file it would read whole before failing with a 500. */
async function takesMultipart(send: (body: StreamedBody) => Promise<unknown>): Promise<boolean> {
  const { contentType, empty } = multipartFrame('', '')

  try {
    await send(
      new StreamedBody(contentType, empty.length, async function* () {
        yield empty
      })
    )
  } catch (error) {
    const status = readStatusCode(error)

    // No answer, or not signed in: the file would fare no better.
    if (Number.isNaN(status) || status === 401 || status === 403) {
      throw error
    }

    return status === 400 && readJsonErrorBody(error)?.detail === EMPTY_FORM_ANSWER
  }

  return false
}

/** Upload *file* as multipart when the gateway takes it, else as the base64 JSON every gateway takes. */
export async function sendLocalFile<T>(file: LocalFileUpload, send: (body: StreamedBody) => Promise<T>): Promise<T> {
  if (file.size >= MULTIPART_MIN_BYTES && (await takesMultipart(send))) {
    try {
      return await send(multipartFileBody(file))
    } catch (error) {
      if (![415, 422].includes(readStatusCode(error))) {
        throw error
      }
    }
  }

  return send(jsonFileBody(file))
}

/** One `fetchJson` body: JSON, a renderer's in-memory multipart upload, or a streamed file. */
export function requestPayload(options: { body?: unknown; upload?: unknown }): {
  body?: Buffer | StreamedBody
  contentType: string
} {
  if (options.upload instanceof StreamedBody) {
    return { body: options.upload, contentType: options.upload.contentType }
  }

  if (options.upload) {
    const { bytes, contentType: mimeType, filename } = options.upload as BytesUpload
    const { contentType, head, tail } = multipartFrame(filename, mimeType)

    return { body: Buffer.concat([head, Buffer.from(bytes), tail]), contentType }
  }

  return {
    body: options.body === undefined ? undefined : Buffer.from(JSON.stringify(options.body)),
    contentType: 'application/json'
  }
}

/** Write *body* and end *req*. A failed read reaches *req*'s own `error` listeners. When the gateway
 *  answers before the end (a 413), the answer is read and the rest of the file is dropped. */
export function writePayload(req: ClientRequest, body: Buffer | StreamedBody | undefined): void {
  if (!(body instanceof StreamedBody)) {
    if (body) {
      req.write(body)
    }

    req.end()

    return
  }

  req.once('response', response => {
    response.once('end', () => {
      if (!req.writableFinished) {
        req.destroy()
      }
    })
  })

  // Not stream.pipeline: it aborts a request, which replaces the read's error with "socket hang up".
  const source = Readable.from(body.chunks(), { objectMode: false })

  source.once('error', error => req.destroy(error))
  req.once('close', () => source.destroy())
  source.pipe(req)
}

/** The only routes a renderer may have main upload a file to, with the reader whose checks apply. */
const UPLOAD_ROUTES = new Map([
  ['/api/chat/image-upload', 'File preview'],
  ['/api/chat/media-upload', 'Attachment upload']
])

interface LocalFileUploaderDeps {
  /** The backend a request without a `connectionId` goes to right now. */
  destination: (profile: null | string, path: string) => string | undefined
  /** Settings → Chat's cap on local images read for a chat. */
  imageMaxBytes: () => number
  log: (line: string) => void
  mimeTypeForPath: (filePath: string) => string
  /** `hermes:api`'s own dispatch, so the upload is routed and signed like any other request. */
  send: (request: Record<string, unknown>) => Promise<unknown>
}

/**
 * The `hermes:uploadLocalFile` handler. The renderer could already read this file with
 * `hermes:readFileDataUrl(ForAttach)` and post it: the same path checks, sensitive-file blocks and
 * size caps apply here, and it may only go to the two chat staging routes. Without a `connectionId`
 * the primary decides the backend, so a switch while the file opens or the backend is dialed refuses
 * the upload instead of sending the file to the new one.
 */
export function createLocalFileUploader({ destination, imageMaxBytes, log, mimeTypeForPath, send }: LocalFileUploaderDeps) {
  return async (_event: unknown, request: Record<string, unknown>): Promise<unknown> => {
    const route = String(request?.path)
    const purpose = UPLOAD_ROUTES.get(route)

    if (!purpose) {
      throw new Error('Local files can only be uploaded to a chat.')
    }

    const { connectionId, passive, profile } = request
    const current = () => (connectionId ? undefined : destination((profile as string) || null, route))
    const intended = current()

    const assertDestination = () => {
      if (current() !== intended) {
        throw new Error('Submission destination changed; retry from the original session')
      }
    }

    const filePath = await resolveIpcFileReadPath(request.filePath)
    const maxBytes = route === '/api/chat/image-upload' ? imageMaxBytes() : ATTACHMENT_UPLOAD_DEFAULT_MAX_BYTES
    const resolved = resolveRequestedPathForIpc(filePath, { purpose })
    const mimeType = CHAT_IMAGE_MIME_BY_EXTENSION[extname(resolved).toLowerCase()] ?? mimeTypeForPath(resolved)
    const { handle, size } = await openFileForIpc(filePath, { maxBytes, purpose })
    const api = { connectionId, method: 'POST', passive, path: route, profile }

    try {
      const upload = new LocalFileUpload(handle, size, mimeType, String(request.filename || 'file'), assertDestination)

      return await send({ ...api, upload })
    } catch (error) {
      log(formatApiRequestFailure(api, error))
      throw error
    } finally {
      await handle.close()
    }
  }
}
