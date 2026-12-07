import { fileUrlToNativePath, pathToFileUrl } from '@hermes/shared'
import DOMPurify from 'dompurify'

import {
  type DesktopFsSessionScope,
  isDesktopFsRemoteMode,
  readDesktopFileDataUrl,
  readDesktopFileText
} from '@/lib/desktop-fs'
import { isWindowsAbsolutePath } from '@/lib/path-compare'
import { classifyLocalPreviewFile, fileBasename } from '@/lib/preview-file-target'
import type { PreviewTarget } from '@/store/preview'

// Mirrors `_FS_DATA_URL_MAX_BYTES` in the backend filesystem endpoint.
const REMOTE_HTML_PREVIEW_MAX_BYTES = 16 * 1024 * 1024
const REMOTE_HTML_PREVIEW_MAX_BASE64_BYTES = Math.ceil(REMOTE_HTML_PREVIEW_MAX_BYTES / 3) * 4

// Collapses `.`/`..` so a note's `../other.md` lands on the sibling, not on a
// path the fs bridge rejects. Never climbs above the root of `base`.
function joinPath(base: string, rel: string) {
  if (!base) {
    return rel
  }

  const normalizedBase = base.replace(/\\/g, '/')
  const root = normalizedBase.match(/^(?:\/\/|(?:[A-Za-z]:)?\/)/)?.[0] ?? ''
  const parts = normalizedBase.slice(root.length).split('/').filter(Boolean)

  for (const part of rel.replace(/\\/g, '/').split('/')) {
    if (!part || part === '.') {
      continue
    }

    if (part === '..') {
      parts.pop()

      continue
    }

    parts.push(part)
  }

  return `${root}${parts.join('/')}`
}

/** Loopback hosts — "this machine". The one address family an agent's dev
 *  server lives on, and the one whose meaning changes with WHICH machine loads
 *  it (a remote gateway's `localhost` is not ours). */
const LOOPBACK_HOST_RE = /^(localhost|127(?:\.\d{1,3}){3}|0\.0\.0\.0|::1)$/

export function isLoopbackPreviewUrl(value: string): boolean {
  try {
    const url = new URL(value)

    if (url.protocol !== 'http:' && url.protocol !== 'https:') {
      return false
    }

    return LOOPBACK_HOST_RE.test(
      url.hostname
        .toLowerCase()
        .replace(/^\[|\]$/g, '')
        .replace(/\.$/, '')
    )
  } catch {
    return false
  }
}

export function validatedRemoteHtmlDataUrl(value: string): string | null {
  const prefix = 'data:text/html;base64,'

  if (!value.startsWith(prefix)) {
    return null
  }

  const payload = value.slice(prefix.length)

  if (payload.length > REMOTE_HTML_PREVIEW_MAX_BASE64_BYTES || payload.length % 4 !== 0) {
    return null
  }

  try {
    const decoded = atob(payload)

    return decoded.length <= REMOTE_HTML_PREVIEW_MAX_BYTES && btoa(decoded) === payload ? value : null
  } catch {
    return null
  }
}

export interface RemoteHtmlPreview {
  /** Sanitized document HTML, or `null` when the data URL failed validation. */
  html: string | null
  /** True when the source HTML carried `<script>` elements that DOMPurify
   * stripped for the remote sandbox — charts and tabs built from them won't run. */
  scriptsStripped: boolean
}

export function remoteHtmlPreviewDocument(dataUrl: string): RemoteHtmlPreview {
  const validated = validatedRemoteHtmlDataUrl(dataUrl)

  if (!validated) {
    return { html: null, scriptsStripped: false }
  }

  const csp = `default-src 'none'; base-uri 'none'; form-action 'none'; img-src data:; media-src data:; font-src data:; style-src 'unsafe-inline'`

  const html = new TextDecoder().decode(
    Uint8Array.from(atob(validated.slice(validated.indexOf(',') + 1)), char => char.charCodeAt(0))
  )

  // Report stripped scripts before DOMPurify removes them, so the preview pane
  // can warn that interactive parts of a remote HTML page won't run.
  const scriptsStripped = /<script\b/i.test(html)

  const document = new DOMParser().parseFromString(
    DOMPurify.sanitize(html, {
      WHOLE_DOCUMENT: true,
      FORBID_TAGS: ['script', 'template', 'iframe', 'frame', 'object', 'embed'],
      FORBID_ATTR: ['href', 'xlink:href', 'action', 'formaction', 'target']
    }),
    'text/html'
  )

  document.querySelectorAll('meta[http-equiv]').forEach(element => {
    if (element.getAttribute('http-equiv')?.toLowerCase() === 'refresh') {
      element.remove()
    }
  })
  document.querySelectorAll('*').forEach(element => {
    for (const attribute of Array.from(element.attributes)) {
      if (attribute.localName === 'href' || attribute.localName === 'ping') {
        element.removeAttributeNode(attribute)
      }
    }
  })
  const policy = document.createElement('meta')
  policy.httpEquiv = 'Content-Security-Policy'
  policy.content = csp
  document.head.prepend(policy)

  return { html: `<!doctype html>${document.documentElement.outerHTML}`, scriptsStripped }
}

export async function openPreviewTargetInBrowser(target: PreviewTarget): Promise<void> {
  const bridge = window.hermesDesktop

  if (!bridge?.openPreviewInBrowser) {
    throw new Error('Desktop preview browser bridge is unavailable')
  }

  const dataUrl = target.dataUrl && validatedRemoteHtmlDataUrl(target.dataUrl)

  if (!dataUrl) {
    if (target.transient) {
      throw new Error('Remote HTML preview could not be loaded')
    }

    await bridge.openPreviewInBrowser(target.url)

    return
  }

  if (!bridge.saveImageBuffer) {
    throw new Error('Desktop preview buffer bridge is unavailable')
  }

  // saveImageBuffer refuses zero bytes, so an empty remote document is staged as a blank page.
  const decoded = atob(dataUrl.slice(dataUrl.indexOf(',') + 1)) || '<!doctype html>'
  const bytes = Uint8Array.from(decoded, char => char.charCodeAt(0))
  const filePath = await bridge.saveImageBuffer(bytes, '.html')

  if (!filePath) {
    throw new Error('Could not stage remote HTML preview')
  }

  await bridge.openPreviewInBrowser(pathToFileUrl(filePath))
}

export function localPreviewTarget(rawTarget: string, cwd?: string | null): PreviewTarget | null {
  const raw = rawTarget.trim().replace(/^`|`$/g, '')

  if (!raw) {
    return null
  }

  if (/^https?:\/\//i.test(raw)) {
    return { kind: 'url', label: fileBasename(raw), source: raw, url: raw }
  }

  let path = raw

  if (/^file:\/\//i.test(raw)) {
    // A URL that does not parse, or encodes a separator, keeps its text undecoded.
    path = fileUrlToNativePath(raw) ?? raw.replace(/^file:\/\//i, '')
  } else if (!raw.startsWith('/') && !isWindowsAbsolutePath(raw) && cwd) {
    path = joinPath(cwd, raw)
  }

  const classified = classifyLocalPreviewFile(path)

  return {
    kind: 'file',
    label: classified.label,
    language: classified.language,
    path,
    // Renderer fallback can't stat/sniff without reading; assume text unless
    // image/html/pdf extension says otherwise. LocalFilePreview still guards
    // binary/large files when readFileText/readFileDataUrl returns metadata.
    previewKind: classified.previewKind,
    source: raw,
    url: pathToFileUrl(path)
  }
}

export async function prepareRemoteHtmlTarget(
  target: PreviewTarget,
  scope?: DesktopFsSessionScope
): Promise<PreviewTarget> {
  try {
    const dataUrl = validatedRemoteHtmlDataUrl(await readDesktopFileDataUrl(target.path || target.source, scope))

    return dataUrl
      ? { ...target, dataUrl, renderMode: undefined, transient: undefined }
      : { ...target, dataUrl: undefined, renderMode: 'source', transient: true }
  } catch {
    return { ...target, dataUrl: undefined, renderMode: 'source', transient: true }
  }
}

async function enrichPreviewTarget(target: PreviewTarget | null, scope?: DesktopFsSessionScope): Promise<PreviewTarget | null> {
  if (
    !isDesktopFsRemoteMode() ||
    !target ||
    target.kind !== 'file' ||
    target.previewKind === 'image' ||
    target.previewKind === 'pdf'
  ) {
    return target
  }

  if (target.previewKind === 'html') {
    return prepareRemoteHtmlTarget(target, scope)
  }

  try {
    const result = await readDesktopFileText(target.path || target.source, scope)

    return {
      ...target,
      binary: result.binary,
      byteSize: result.byteSize,
      language: result.language || target.language,
      large: (result.byteSize ?? 0) > 512 * 1024,
      mimeType: result.mimeType
    }
  } catch {
    return target
  }
}

export async function normalizeOrLocalPreviewTarget(
  rawTarget: string,
  cwd?: string | null,
  scope?: DesktopFsSessionScope
): Promise<PreviewTarget | null> {
  try {
    const normalized = await window.hermesDesktop?.normalizePreviewTarget?.(rawTarget, cwd || undefined)

    if (normalized) {
      // Directories and dead links arrive as typed non-previewable results
      // (#101683). Locally they must not fall through to the renderer's blind
      // classification below, which would fabricate a text tab for a path
      // that cannot be previewed. A remote backend's paths are not on this
      // machine, so remote mode keeps the fabricated fallback the gateway
      // read resolves later.
      if (normalized.previewKind === 'directory' || normalized.previewKind === 'missing') {
        return isDesktopFsRemoteMode() ? enrichPreviewTarget(localPreviewTarget(rawTarget, cwd), scope) : null
      }

      return enrichPreviewTarget(normalized, scope)
    }

    // The main process resolved the target against the real filesystem and
    // found nothing openable (`null`); an absent bridge yields `undefined` from
    // the optional call above instead. In local mode the main process's answer
    // is authoritative — the fallback below can only fabricate a broken
    // preview tab (#101683). Remote-backend paths, and a dev server without
    // the bridge, keep it.
    if (!isDesktopFsRemoteMode() && normalized === null) {
      return null
    }
  } catch {
    // Running Electron may still have the old HTML-only preview IPC. Fall
    // through to renderer-side local classification so text/images still open.
  }

  return enrichPreviewTarget(localPreviewTarget(rawTarget, cwd), scope)
}
