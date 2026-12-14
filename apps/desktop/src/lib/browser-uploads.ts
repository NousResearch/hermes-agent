import type { HermesApiRequest, HermesSelectPathsOptions, HermesStagedUpload, HermesStageTarget } from '@/global'
import { translateNow } from '@/i18n'
import { isSendableImagePath } from '@/lib/attachment-image-formats'
import { blobToDataUrl } from '@/lib/base64'
import { type BrowserBootstrap, browserFetch, endpointUrl } from '@/lib/browser-transport'
import { droppedMediaKind } from '@/lib/media-attachments'
import { notify, readableError } from '@/store/notifications'

const STAGED_UPLOAD_CACHE_LIMIT = 256

/** The largest file the browser stages on the host, and the largest image it can send: sending reads
 *  a staged image back through /api/fs/read-data-url. Mirrors WEBAPP_ATTACHMENT_MAX_BYTES
 *  (hermes_constants.py), the cap on both. */
export const BROWSER_UPLOAD_MAX_BYTES = 16 * 1024 * 1024

/** The largest audio file or video the browser stages (/api/chat/media-upload, CHAT_MEDIA_MAX_BYTES
 *  in hermes_cli/web_upload_limit.py). The send queues the staged path, so no read-back cap applies. */
export const BROWSER_MEDIA_UPLOAD_MAX_BYTES = 64 * 1024 * 1024

const IMAGE_MIME_BY_EXTENSION: Record<string, string> = {
  '.bmp': 'image/bmp',
  '.gif': 'image/gif',
  '.jpeg': 'image/jpeg',
  '.jpg': 'image/jpeg',
  '.png': 'image/png',
  '.tif': 'image/tiff',
  '.tiff': 'image/tiff',
  '.webp': 'image/webp'
}

// Image types the composer attaches but the browser cannot stage: /api/chat/image-upload
// takes only the raster formats it can sniff, and the send reads an image chip
// back from that host path. A blob: URL here would become a chip whose Send fails.
const UNSENDABLE_IMAGE_EXTENSIONS = new Set(['.ico', '.svg'])

export const IMAGE_EXTENSION_BY_MIME: Record<string, string> = Object.fromEntries(
  Object.entries(IMAGE_MIME_BY_EXTENSION).map(([extension, mime]) => [mime, extension])
)

function normalizedExtension(value: string): string {
  const clean = String(value || '').trim().toLowerCase()

  if (!clean) {return ''}

  return clean.startsWith('.') ? clean : `.${clean}`
}

// Chips retain their own descriptors. Bound the string-path compatibility
// caches without consuming lookups shared by multiple attachment occurrences.
function rememberBounded<K, V>(cache: Map<K, V>, key: K, value: V): void {
  cache.set(key, value)

  if (cache.size > STAGED_UPLOAD_CACHE_LIMIT) {
    const oldest = cache.keys().next().value

    if (oldest !== undefined) {
      cache.delete(oldest)
    }
  }
}

// Keep HTML as inert attribute data until the external loader sends it to the preview
// route. A blob/srcdoc would inherit the app CSP; a data URL hits Chromium's 2 MiB
// navigation limit. The preview's inner srcdoc needs an explicit base for #anchors.
// Insert it inside the authored head (or after the doctype) to retain attributes and mode.
const SRCDOC_BASE = '<base href="about:srcdoc">'
const LEADING_DOCTYPE = /^\s*<!doctype[^>]*>/i
const BASE_ELEMENT = /<base[\s/>]/i
const START_TAG_REST = String.raw`(?=[\s/>])(?:"[^"]*"|'[^']*'|[^'">])*>`
const HEAD_START = new RegExp(`<head${START_TAG_REST}`, 'i')
const HTML_START = new RegExp(`<html${START_TAG_REST}`, 'i')

function withSrcdocBase(page: string): string {
  if (BASE_ELEMENT.test(page)) {
    return page
  }

  const anchor = HEAD_START.exec(page) ?? HTML_START.exec(page) ?? LEADING_DOCTYPE.exec(page)
  const at = anchor ? anchor.index + anchor[0].length : 0

  return page.slice(0, at) + SRCDOC_BASE + page.slice(at)
}

function sandboxedHtmlBlob(bytes: Uint8Array, assetsBasePath: string): Blob {
  const srcdoc = withSrcdocBase(new TextDecoder('utf-8').decode(bytes))
    .replace(/&/g, '&amp;')
    .replace(/"/g, '&quot;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')

  const wrapper = [
    '<!doctype html>',
    '<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
    '<style>html,body,iframe{box-sizing:border-box;width:100%;height:100%;margin:0;border:0}</style>',
    '</head><body>',
    `<iframe sandbox="allow-scripts" referrerpolicy="no-referrer" data-preview-html="${srcdoc}" src="${endpointUrl('/assets/webapp-preview.html', assetsBasePath).href}"></iframe>`,
    `<script src="${endpointUrl('/assets/webapp-preview.js', assetsBasePath).href}"></script>`,
    '</body></html>'
  ].join('')

  return new Blob([wrapper], { type: 'text/html;charset=utf-8' })
}

interface StageResponse {
  detail?: unknown
  mime_type?: string
  path?: string
  staged_upload?: HermesStagedUpload
}

/** A proxy's own error page (nginx's 413, a 502/504) is HTML, not the server's JSON. */
function stageResponse(text: string): StageResponse {
  try {
    const value: unknown = JSON.parse(text)

    return value && typeof value === 'object' ? (value as StageResponse) : {}
  } catch {
    return {}
  }
}

function uploadFailure(status: number, detail: unknown): string {
  if (typeof detail === 'string' && detail) {return detail}

  return status === 413
    ? 'File upload failed (413): the file is larger than the server or a proxy in front of it accepts'
    : `File upload failed (${status})`
}

type OnStaged = (path: string, name: string, staged?: HermesStagedUpload, mediaMime?: string) => void

/** A clip goes to /api/chat/media-upload (base64 JSON, as image-upload), not the 16 MiB file route. */
async function stageBrowserMedia(
  bootstrap: BrowserBootstrap,
  file: File,
  profile: null | string,
  onStaged: OnStaged
): Promise<string> {
  if (file.size > BROWSER_MEDIA_UPLOAD_MAX_BYTES) {
    throw new Error(
      `The clip is larger than ${BROWSER_MEDIA_UPLOAD_MAX_BYTES / (1024 * 1024)} MiB, the largest audio or video the browser can attach.`
    )
  }

  const { response, text } = await browserFetch(bootstrap, {
    body: JSON.stringify({ data_url: await blobToDataUrl(file), filename: file.name || 'clip' }),
    headers: { 'Content-Type': 'application/json' },
    method: 'POST',
    path: '/api/chat/media-upload',
    profile,
    timeoutMs: 180_000
  })

  const payload = stageResponse(text)

  if (!response.ok || !payload.path) {
    throw new Error(uploadFailure(response.status, payload.detail))
  }

  onStaged(payload.path, file.name, undefined, payload.mime_type)

  return payload.path
}

async function stageBrowserFile(
  bootstrap: BrowserBootstrap,
  file: File,
  profile: null | string,
  onStaged: OnStaged
): Promise<string> {
  if (droppedMediaKind(file, file.name)) {
    return stageBrowserMedia(bootstrap, file, profile, onStaged)
  }

  // The server refuses a larger file anyway, with a 413 that doesn't name the limit: say it here.
  // The reason leaves out the name, which a drop warning adds: a long name would push the reason
  // past readableError's length cap and lose the limit.
  if (file.size > BROWSER_UPLOAD_MAX_BYTES) {
    throw new Error(
      `The file is larger than ${BROWSER_UPLOAD_MAX_BYTES / (1024 * 1024)} MiB, the largest file the browser can attach.`
    )
  }

  const form = new FormData()
  form.append('file', file, file.name || 'attachment')

  const { response, text } = await browserFetch(bootstrap, {
    body: form,
    method: 'POST',
    path: '/api/chat/file-upload',
    profile
  })

  const payload = stageResponse(text)

  if (!response.ok || !payload.path) {
    throw new Error(uploadFailure(response.status, payload.detail))
  }

  onStaged(payload.path, file.name, payload.staged_upload)

  return payload.path
}

function selectBrowserFiles(
  bootstrap: BrowserBootstrap,
  options: HermesSelectPathsOptions | undefined,
  fallbackProfile: null | string,
  onStaged: OnStaged,
  resolveStageRide?: (connectionId: null | string | undefined) => Promise<BrowserBootstrap>
): Promise<string[]> {
  if (options?.directories) {return Promise.resolve([])}

  const { promise, reject, resolve } = Promise.withResolvers<string[]>()
  const input = document.createElement('input')
  input.type = 'file'
  input.multiple = Boolean(options?.multiple)
  input.style.display = 'none'

  const extensions = (options?.filters || []).flatMap(filter => filter.extensions || [])

  if (extensions.length) {
    input.accept = extensions.map(extension => `.${extension.replace(/^\./, '')}`).join(',')
  }

  const finish = () => input.remove()
  input.addEventListener(
    'cancel',
    () => {
      finish()
      resolve([])
    },
    { once: true }
  )
  input.addEventListener(
    'change',
    () => {
      // Snapshot the FileList before removing the input: detaching it clears
      // the live list, and staging is asynchronous.
      const files = Array.from(input.files || [])
      finish()

      // Per-file destinations come from the options captured when the picker opened. A named
      // owner relay that cannot be resolved (the connection was removed while the picker was
      // open) fails those files like a refused upload.
      const promoteImages = options?.promoteImages === true
      const isPromotedImage = (file: File) => promoteImages && isSendableImagePath(file.name)
      const ownerConnectionId = String(options?.connectionId || '').trim()
      const ownerProfile = String(options?.profile || '').trim() || fallbackProfile || null
      // Resolve the owner's relay once, and only when a file will ride it, so an all-image
      // promoting pick never leaves its rejection unhandled.
      const hasOwnerFile = files.some(file => !isPromotedImage(file))
      const ownerRide = hasOwnerFile && ownerConnectionId && resolveStageRide ? resolveStageRide(ownerConnectionId) : null

      // A multi-select is one user action, so one refused file (over the
      // upload cap, a proxy 413, a read error) must not discard its valid
      // siblings. Stage every file, keep the successes, and name each
      // failure in its own non-blocking notice. A batch where nothing
      // staged still rejects, so the caller's single error toast stays.
      void Promise.allSettled(
        files.map(async file => {
          if (isPromotedImage(file)) {
            return stageBrowserFile(bootstrap, file, fallbackProfile, onStaged)
          }

          if (ownerRide) {
            return stageBrowserFile(await ownerRide, file, ownerProfile, onStaged)
          }

          return stageBrowserFile(bootstrap, file, ownerProfile, onStaged)
        })
      ).then(results => {
        const paths: string[] = []
        const failures: { error: unknown; name: string }[] = []

        results.forEach((result, index) => {
          if (result.status === 'fulfilled') {
            paths.push(result.value)
          } else {
            failures.push({ error: result.reason, name: files[index]?.name || 'file' })
          }
        })

        if (failures.length > 0 && paths.length === 0) {
          reject(failures[0]!.error)

          return
        }

        for (const failure of failures) {
          const reason = readableError(failure.error, '').message || 'upload failed'

          notify({
            kind: 'error',
            title: translateNow('desktop.attachFailed'),
            message: `Could not attach ${failure.name}: ${reason}`
          })
        }

        resolve(paths)
      })
    },
    { once: true }
  )
  document.body.append(input)
  input.click()

  return promise
}

interface BrowserUploadsOptions {
  api: <T>(request: HermesApiRequest) => Promise<T>
  bootstrap: BrowserBootstrap
  /** The serving gateway's base path. The preview wrapper runs on this origin, so its own scripts
   *  come from here even when *bootstrap* is a relayed gateway's. */
  assetsBasePath: string
  currentProfile: () => string | null
  /** Blob URLs handed to the page; the installer revokes them on unload. */
  objectUrls: Set<string>
  /** Only sandbox-wrapped HTML is eligible for the preview opener. */
  previewUrls: Set<string>
  /** Resolves the bootstrap a staged file rides for its named target connection. Absent: staged
   *  files only reach the serving gateway. */
  stageBootstrapFor?: (connectionId: null | string | undefined) => Promise<BrowserBootstrap>
}

/** Browser bytes become server-side files the agent can read: images, drops, pastes, picks. */
export function createBrowserUploadsBridge({
  api,
  bootstrap,
  assetsBasePath,
  currentProfile,
  objectUrls,
  previewUrls,
  stageBootstrapFor
}: BrowserUploadsOptions): Pick<
  Window['hermesDesktop'],
  'getStagedFileDisplayName' | 'getStagedFileForAttach' | 'getStagedMediaMime' | 'saveImageBuffer' | 'savePastedText' | 'selectPaths' | 'stageFileForAttach'
> {
  const displayNames = new Map<string, string>()
  const stagedUploads = new Map<string, HermesStagedUpload>()
  const stagedMediaMimes = new Map<string, string>()

  const rememberStaged: OnStaged = (path, name, staged, mediaMime) => {
    // A clip staged by /api/chat/media-upload is already where the session reads it: the send
    // admits it by path and MIME instead of reading it back through the 16 MiB file read.
    if (mediaMime) {
      rememberBounded(stagedMediaMimes, path, mediaMime)
    }

    // Keep the existing string-path bridge for pickers and drops. Composer chips
    // carry this small source descriptor so draft cloning and retries retain it.
    if (staged?.path === path) {
      rememberBounded(stagedUploads, path, staged)
    }

    rememberBounded(displayNames, path, name)
  }

  // Use the ambient connection when no routing target was supplied, or no resolver is installed.
  // Unknown saved connections fail staging.
  const stageRide = async (connectionId: null | string | undefined): Promise<BrowserBootstrap> =>
    connectionId?.trim() && stageBootstrapFor ? stageBootstrapFor(connectionId) : bootstrap

  const stageWithTarget = async (file: File, target: HermesStageTarget | undefined): Promise<string> => {
    const profile = target?.profile?.trim() || currentProfile()
    const ride = await stageRide(target?.connectionId)

    return stageBrowserFile(ride, file, profile, rememberStaged)
  }

  const saveBuffer = async (data: ArrayBuffer | Uint8Array, ext: string) => {
    const source = data instanceof Uint8Array ? data : new Uint8Array(data)
    const bytes = new Uint8Array(source.byteLength)
    bytes.set(source)

    const extension = normalizedExtension(ext)
    const imageMime = IMAGE_MIME_BY_EXTENSION[extension]

    if (UNSENDABLE_IMAGE_EXTENSIONS.has(extension)) {
      throw new Error("SVG and ICO images can't be attached in the browser. Attach a PNG, JPEG, GIF, WebP or BMP instead.")
    }

    // /api/chat/image-upload stores images up to 25 MiB, but the send reads the staged image back
    // with the 16 MiB file-read cap: refuse a larger one here, before it shows as attached.
    if (imageMime && bytes.byteLength > BROWSER_UPLOAD_MAX_BYTES) {
      throw new Error(
        `The image is larger than ${BROWSER_UPLOAD_MAX_BYTES / (1024 * 1024)} MiB, the largest image the browser can send.`
      )
    }

    if (imageMime) {
      // Route by the profile active at the paste, not after the encode.
      const profile = currentProfile()
      const dataUrl = await blobToDataUrl(new Blob([bytes], { type: imageMime }))

      const uploaded = await api<{ path?: string }>({
        body: {
          data_url: dataUrl,
          filename: `desktop-upload${extension}`
        },
        method: 'POST',
        path: '/api/chat/image-upload',
        profile
      })

      return uploaded.path || ''
    }

    const isHtml = extension === '.htm' || extension === '.html'

    const blob = isHtml
      ? sandboxedHtmlBlob(bytes, assetsBasePath)
      : new Blob([bytes.buffer], { type: 'application/octet-stream' })

    const url = URL.createObjectURL(blob)
    objectUrls.add(url)

    if (isHtml) { previewUrls.add(url) }

    return url
  }

  return {
    getStagedFileDisplayName: (path: string) => displayNames.get(path),
    getStagedMediaMime: (path: string) => stagedMediaMimes.get(path),
    getStagedFileForAttach: (path: string) => stagedUploads.get(path),
    saveImageBuffer: saveBuffer,
    savePastedText: (text: string, target?: HermesStageTarget) =>
      stageWithTarget(new File([text], 'pasted.txt', { type: 'text/plain' }), target),
    selectPaths: options => selectBrowserFiles(bootstrap, options, currentProfile(), rememberStaged, stageRide),
    stageFileForAttach: (file: File, target?: HermesStageTarget) => stageWithTarget(file, target)
  }
}
