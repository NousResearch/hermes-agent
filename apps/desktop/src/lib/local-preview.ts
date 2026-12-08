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

const HTML_NAMESPACE = 'http://www.w3.org/1999/xhtml'
const STYLE_MARKUP_PROBE = /<[/\w!]/
const CSS_IDENT_CHAR = /[A-Za-z0-9_-]/
const CSS_WS_CHAR = /[ \t\n\r\f]/
const FORBIDDEN_STYLE_ANCESTORS = new Set([
  'iframe',
  'noembed',
  'noframes',
  'noscript',
  'plaintext',
  'script',
  'template',
  'textarea',
  'title',
  'xmp'
])

const remoteHtmlPurifiers = new WeakMap<object, ReturnType<typeof DOMPurify>>()

function scanCssString(css: string, start: number): { end: number; text: string } {
  const quote = css[start]
  const len = css.length
  let out = quote
  let i = start + 1

  while (i < len) {
    const ch = css[i]

    if (ch === '\\' && i + 1 < len) {
      const next = css[i + 1]

      if (next === '<') {
        out += '\\3c '
        i += 2
        continue
      }

      if (next === '\r' && css[i + 2] === '\n') {
        out += '\\\r\n'
        i += 3
        continue
      }

      out += css.slice(i, i + 2)
      i += 2
      continue
    }

    if (ch === quote || ch === '\n' || ch === '\r' || ch === '\f') {
      out += ch
      i += 1
      break
    }

    out += ch === '<' ? '\\3c ' : ch
    i += 1
  }

  return { end: i, text: out }
}

function scanUnquotedCssUrl(css: string, start: number): { end: number; text: string } | null {
  const len = css.length
  let i = start + 4

  while (i < len && CSS_WS_CHAR.test(css[i])) {
    i += 1
  }

  if (i >= len || css[i] === '"' || css[i] === "'") {
    return null
  }

  let out = css.slice(start, i)

  while (i < len) {
    const ch = css[i]

    if (ch === '\\' && i + 1 < len) {
      out += css[i + 1] === '<' ? '\\3c ' : css.slice(i, i + 2)
      i += 2
      continue
    }

    if (ch === ')' || ch === '\n' || ch === '\r' || ch === '\f') {
      out += ch
      i += 1
      break
    }

    out += ch === '<' ? '\\3c ' : ch
    i += 1
  }

  return { end: i, text: out }
}

function scanCssComment(css: string, start: number): { end: number; text: string } {
  const end = css.indexOf('*/', start + 2)
  const commentEnd = end === -1 ? css.length : end + 2
  const comment = css.slice(start, commentEnd)

  return { end: commentEnd, text: STYLE_MARKUP_PROBE.test(comment) ? '/**/' : comment }
}

function isUnquotedUrlStart(css: string, index: number): boolean {
  const ch = css[index]

  if (ch !== 'u' && ch !== 'U') {
    return false
  }

  return css.slice(index, index + 4).toLowerCase() === 'url(' && (index === 0 || !CSS_IDENT_CHAR.test(css[index - 1]))
}

function scanSpecialCssToken(css: string, index: number): { end: number; text: string } | null {
  const ch = css[index]

  if (ch === '/' && css[index + 1] === '*') {
    return scanCssComment(css, index)
  }

  if (ch === '"' || ch === "'") {
    return scanCssString(css, index)
  }

  if (ch === '\\' && index + 1 < css.length) {
    return { end: index + 2, text: css[index + 1] === '<' ? '\\3c ' : css.slice(index, index + 2) }
  }

  if (isUnquotedUrlStart(css, index)) {
    return scanUnquotedCssUrl(css, index)
  }

  if (ch === '<' && css.startsWith('<!--', index)) {
    return { end: index + 4, text: '/**/' }
  }

  return null
}

function neutralizeStyleMarkupTokens(css: string): string {
  if (!STYLE_MARKUP_PROBE.test(css)) {
    return css
  }

  const len = css.length
  let out = ''
  let i = 0
  let parenDepth = 0

  while (i < len) {
    const token = scanSpecialCssToken(css, i)

    if (token) {
      out += token.text
      i = token.end
      continue
    }

    const ch = css[i]

    if (ch === '(') {
      parenDepth += 1
    } else if (ch === ')' && parenDepth > 0) {
      parenDepth -= 1
    } else if (ch === '<' && parenDepth > 0 && /\w/.test(css[i + 1] ?? '')) {
      out += '< '
      i += 1
      continue
    }

    out += ch
    i += 1
  }

  return out
}

interface StyleDomGetters {
  getLocalName: (element: Element) => string
  getNamespaceURI: (element: Element) => string | null
  getNodeType: (node: Node) => number
  getParentNode: (node: Node) => ParentNode | null
}

function createStyleDomGetters(win: Window & typeof globalThis): StyleDomGetters | null {
  const parentNodeGetter = Object.getOwnPropertyDescriptor(win.Node.prototype, 'parentNode')?.get
  const nodeTypeGetter = Object.getOwnPropertyDescriptor(win.Node.prototype, 'nodeType')?.get
  const namespaceURIGetter = Object.getOwnPropertyDescriptor(win.Element.prototype, 'namespaceURI')?.get
  const localNameGetter = Object.getOwnPropertyDescriptor(win.Element.prototype, 'localName')?.get

  if (!parentNodeGetter || !nodeTypeGetter || !namespaceURIGetter || !localNameGetter) {
    return null
  }

  return {
    getLocalName: element => localNameGetter.call(element) as string,
    getNamespaceURI: element => namespaceURIGetter.call(element) as string | null,
    getNodeType: node => nodeTypeGetter.call(node) as number,
    getParentNode: node => parentNodeGetter.call(node) as ParentNode | null
  }
}

function hasForbiddenStyleAncestor(node: Node, getters: StyleDomGetters): boolean {
  for (let parent = getters.getParentNode(node); parent; parent = getters.getParentNode(parent)) {
    if (getters.getNodeType(parent) !== 1) {
      continue
    }

    const element = parent as Element

    if (
      getters.getNamespaceURI(element) !== HTML_NAMESPACE ||
      FORBIDDEN_STYLE_ANCESTORS.has(getters.getLocalName(element))
    ) {
      return true
    }
  }

  return false
}

function hasOnlyTextChildren(element: Element, getters: StyleDomGetters): boolean {
  if (element.firstElementChild !== null) {
    return false
  }

  for (const child of Array.from(element.childNodes)) {
    if (getters.getNodeType(child) !== 3) {
      return false
    }
  }

  return true
}

// DOMPurify drops any <style> whose text matches /<[/\w!]/ under default SAFE_FOR_XML;
// neutralize valid CSS tokens in HTML <style> blocks before its check so stylesheets survive.
function getRemoteHtmlPurifier(): ReturnType<typeof DOMPurify> {
  const existing = remoteHtmlPurifiers.get(window)

  if (existing) {
    return existing
  }

  const purifier = DOMPurify(window)
  const getters = createStyleDomGetters(window)

  if (getters) {
    purifier.addHook('uponSanitizeElement', (currentNode, hookEvent) => {
      if (
        hookEvent.tagName !== 'style' ||
        getters.getNodeType(currentNode) !== 1 ||
        getters.getNamespaceURI(currentNode as Element) !== HTML_NAMESPACE
      ) {
        return
      }

      const element = currentNode as Element

      if (!hasOnlyTextChildren(element, getters) || hasForbiddenStyleAncestor(element, getters)) {
        return
      }

      const raw = element.textContent

      if (typeof raw !== 'string') {
        return
      }

      const rewritten = neutralizeStyleMarkupTokens(raw)

      if (rewritten !== raw) {
        if (element.childNodes.length === 1 && element.firstChild && getters.getNodeType(element.firstChild) === 3) {
          ;(element.firstChild as Text).data = rewritten
        } else {
          element.textContent = rewritten
        }
      }
    })
  }

  remoteHtmlPurifiers.set(window, purifier)

  return purifier
}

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

export function remoteHtmlPreviewDocument(dataUrl: string): string | null {
  const validated = validatedRemoteHtmlDataUrl(dataUrl)

  if (!validated) {
    return null
  }

  const csp = `default-src 'none'; base-uri 'none'; form-action 'none'; img-src data:; media-src data:; font-src data:; style-src 'unsafe-inline'`

  const html = new TextDecoder().decode(
    Uint8Array.from(atob(validated.slice(validated.indexOf(',') + 1)), char => char.charCodeAt(0))
  )

  const document = new DOMParser().parseFromString(
    getRemoteHtmlPurifier().sanitize(html, {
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

  return `<!doctype html>${document.documentElement.outerHTML}`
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
