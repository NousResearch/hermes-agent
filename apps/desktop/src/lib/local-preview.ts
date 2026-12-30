import { fileUrlToNativePath, lineReference, pathToFileUrl, withoutLineReference } from '@hermes/shared'
import DOMPurify from 'dompurify'

import { resolveAgentHostPath } from '@/lib/agent-path'
import {
  desktopFsSessionOwner,
  type DesktopFsSessionScope,
  isDesktopFsRemoteMode,
  readDesktopFileDataUrl,
  readDesktopFileText
} from '@/lib/desktop-fs'
import { isWindowsAbsolutePath } from '@/lib/path-compare'
import { classifyLocalPreviewFile, fileBasename } from '@/lib/preview-file-target'
import { chatRunsElsewhere } from '@/lib/profile-override'
import type { PreviewTarget } from '@/store/preview'

// Mirrors `_FS_HTML_DATA_URL_MAX_BYTES` in the backend filesystem endpoint (supports large HTML artifacts with embedded images).
const REMOTE_HTML_PREVIEW_MAX_BYTES = 64 * 1024 * 1024
const REMOTE_HTML_PREVIEW_MAX_BASE64_BYTES = Math.ceil(REMOTE_HTML_PREVIEW_MAX_BYTES / 3) * 4
const TEXT_PREVIEW_MAX_BYTES = 8 * 1024 * 1024

const HTML_NAMESPACE = 'http://www.w3.org/1999/xhtml'
const STYLE_MARKUP_PROBE = /<[/\w!]/
const CSS_IDENT_CHAR = /[A-Za-z0-9_-]/
const CSS_HEX_CHAR = /[0-9a-fA-F]/
const CSS_WS_CHAR = /[ \t\n\r\f]/
const CSS_RANGE_OPERAND_END = /[A-Za-z0-9_%)]/
const CSS_RANGE_FN_TOKEN = /^[A-Za-z_-][A-Za-z0-9_-]*\(/
const CSS_RANGE_VALUE_TOKEN =
  /^[+-]?(?:(?:\d+(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?(?:[A-Za-z%][A-Za-z0-9_-]*)?|[A-Za-z_-][A-Za-z0-9_-]*)/i
const CSS_RATIO_NUMBER_TOKEN = /^\+?(?:\d+(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?/i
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

function consumeBadCssUrl(css: string, start: number, from: number): { end: number; text: string } {
  const len = css.length
  let i = from

  while (i < len) {
    const ch = css[i]

    if (ch === '\\' && i + 1 < len) {
      i += 2
      continue
    }

    i += 1

    if (ch === ')') {
      break
    }
  }

  return { end: i, text: css.slice(start, i) }
}

function isInvalidUnquotedUrlChar(ch: string): boolean {
  const code = ch.charCodeAt(0)

  return ch === '"' || ch === "'" || ch === '(' || code <= 0x1f || code === 0x7f
}

function scanCssEscape(css: string, start: number): { end: number; text: string } | null {
  const next = css[start + 1]

  if (next === undefined || next === '\n' || next === '\r' || next === '\f') {
    return null
  }

  if (!CSS_HEX_CHAR.test(next)) {
    return { end: start + 2, text: next === '<' ? '\\3c ' : css.slice(start, start + 2) }
  }

  let end = start + 2
  const hexLimit = Math.min(css.length, start + 7)

  while (end < hexLimit && CSS_HEX_CHAR.test(css[end])) {
    end += 1
  }

  if (css[end] === '\r' && css[end + 1] === '\n') {
    end += 2
  } else if (end < css.length && CSS_WS_CHAR.test(css[end])) {
    end += 1
  }

  return { end, text: css.slice(start, end) }
}

function finishUnquotedCssUrl(css: string, start: number, out: string, from: number): { end: number; text: string } {
  const len = css.length
  let i = from

  while (i < len && CSS_WS_CHAR.test(css[i])) {
    i += 1
  }

  if (i < len && css[i] === ')') {
    return { end: i + 1, text: `${out}${css.slice(from, i + 1)}` }
  }

  return consumeBadCssUrl(css, start, i)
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

    if (ch === ')') {
      return { end: i + 1, text: `${out})` }
    }

    if (CSS_WS_CHAR.test(ch)) {
      return finishUnquotedCssUrl(css, start, out, i)
    }

    if (isInvalidUnquotedUrlChar(ch)) {
      return consumeBadCssUrl(css, start, i)
    }

    if (ch === '\\') {
      const escaped = scanCssEscape(css, i)

      if (!escaped) {
        return consumeBadCssUrl(css, start, i)
      }

      out += escaped.text
      i = escaped.end
      continue
    }

    out += ch === '<' ? '\\3c ' : ch
    i += 1
  }

  return consumeBadCssUrl(css, start, i)
}

function hasRangeOperandBefore(output: string): boolean {
  let i = output.length

  while (i > 0) {
    if (CSS_WS_CHAR.test(output[i - 1])) {
      i -= 1
      continue
    }

    if (i >= 4 && output[i - 2] === '*' && output[i - 1] === '/') {
      const open = output.lastIndexOf('/*', i - 4)

      if (open !== -1) {
        i = open
        continue
      }
    }

    return CSS_RANGE_OPERAND_END.test(output[i - 1])
  }

  return false
}

function matchRangeAtRuleEnd(css: string, index: number): number | null {
  if (css[index] !== '@' || (index > 0 && CSS_IDENT_CHAR.test(css[index - 1]))) {
    return null
  }

  for (const keyword of ['@media', '@container', '@import']) {
    const end = index + keyword.length

    if (css.slice(index, end).toLowerCase() !== keyword) {
      continue
    }

    const next = css[end]

    if (next !== undefined && (CSS_WS_CHAR.test(next) || next === '(' || next === '/' || next === '"' || next === "'")) {
      return end
    }
  }

  return null
}

function isRangeComparisonRightStart(css: string, ltIndex: number): boolean {
  const next = css[ltIndex + 1]

  if (next === undefined) {
    return false
  }

  return /\w/.test(next) || (next === '/' && css[ltIndex + 2] === '*')
}

function skipCssWsAndComments(css: string, from: number): number | null {
  const len = css.length
  let i = from

  while (i < len) {
    if (CSS_WS_CHAR.test(css[i])) {
      i += 1
      continue
    }

    if (css[i] === '/' && css[i + 1] === '*') {
      const close = css.indexOf('*/', i + 2)

      if (close === -1) {
        return null
      }

      i = close + 2
      continue
    }

    break
  }

  return i
}

function consumeRangeFunctionCallEnd(css: string, from: number): number | null {
  const match = CSS_RANGE_FN_TOKEN.exec(css.slice(from))

  if (!match) {
    return null
  }

  let i = from + match[0].length
  let depth = 1

  while (i < css.length && depth > 0) {
    const ch = css[i]

    if (ch === '/' && css[i + 1] === '*') {
      const close = css.indexOf('*/', i + 2)

      if (close === -1) {
        return null
      }

      i = close + 2
      continue
    }

    if (ch === '<' || ch === '>') {
      return null
    }

    if (ch === '(') {
      depth += 1
    } else if (ch === ')') {
      depth -= 1
    }

    i += 1
  }

  return depth === 0 ? i : null
}

function consumeRangeRatioDenominatorEnd(css: string, from: number): number | null {
  const afterSlash = skipCssWsAndComments(css, from)

  if (afterSlash === null) {
    return null
  }

  const fnEnd = consumeRangeFunctionCallEnd(css, afterSlash)

  if (fnEnd !== null) {
    return fnEnd
  }

  const denom = CSS_RATIO_NUMBER_TOKEN.exec(css.slice(afterSlash))

  return denom ? afterSlash + denom[0].length : null
}

function consumeRangeOperandEnd(css: string, from: number): number | null {
  const fnEnd = consumeRangeFunctionCallEnd(css, from)
  let end: number
  let allowsRatio: boolean

  if (fnEnd !== null) {
    end = fnEnd
    allowsRatio = true
  } else {
    const token = CSS_RANGE_VALUE_TOKEN.exec(css.slice(from))

    if (!token) {
      return null
    }

    end = from + token[0].length
    allowsRatio = CSS_RATIO_NUMBER_TOKEN.exec(token[0])?.[0] === token[0]
  }

  if (allowsRatio) {
    const afterToken = skipCssWsAndComments(css, end)

    if (afterToken !== null && css[afterToken] === '/') {
      const denomEnd = consumeRangeRatioDenominatorEnd(css, afterToken + 1)

      if (denomEnd !== null) {
        end = denomEnd
      }
    }
  }

  return end
}

function hasValidRangeRightOperand(css: string, ltIndex: number): boolean {
  if (!isRangeComparisonRightStart(css, ltIndex)) {
    return false
  }

  const operandStart = skipCssWsAndComments(css, ltIndex + 1)

  if (operandStart === null) {
    return false
  }

  const operandEnd = consumeRangeOperandEnd(css, operandStart)

  if (operandEnd === null) {
    return false
  }

  const afterOperand = skipCssWsAndComments(css, operandEnd)

  if (afterOperand === null) {
    return false
  }

  const boundary = css[afterOperand]

  return boundary === ')' || (boundary === '<' && !css.startsWith('<!--', afterOperand))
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
  const parenIsRange: boolean[] = []
  let out = ''
  let i = 0
  let inRangeAtRule = false
  let atRuleParenIndex = -1

  while (i < len) {
    const token = scanSpecialCssToken(css, i)

    if (token) {
      out += token.text
      i = token.end
      continue
    }

    const atRuleEnd = matchRangeAtRuleEnd(css, i)

    if (atRuleEnd !== null) {
      inRangeAtRule = true
      atRuleParenIndex = atRuleEnd
      out += css.slice(i, atRuleEnd)
      i = atRuleEnd
      continue
    }

    const ch = css[i]

    if (ch === '{' || ch === ';') {
      inRangeAtRule = false
      atRuleParenIndex = -1
      parenIsRange.length = 0
    } else if (ch === '(') {
      parenIsRange.push(inRangeAtRule && (i === atRuleParenIndex || i === 0 || !CSS_IDENT_CHAR.test(css[i - 1])))
    } else if (ch === ')') {
      parenIsRange.pop()
    } else if (
      ch === '<' &&
      inRangeAtRule &&
      parenIsRange[parenIsRange.length - 1] === true &&
      hasRangeOperandBefore(out) &&
      hasValidRangeRightOperand(css, i)
    ) {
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

const BASE64_ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'

function isBase64DataCode(code: number): boolean {
  return (
    (code >= 65 && code <= 90) || // A-Z
    (code >= 97 && code <= 122) || // a-z
    (code >= 48 && code <= 57) || // 0-9
    code === 43 || // +
    code === 47 // /
  )
}

/** Constant-space canonical RFC 4648 base64 check (avoids V8 regex stack overflow and `atob`/`btoa` copies up to 64 MiB). */
function isCanonicalRemoteHtmlBase64(payload: string): boolean {
  const len = payload.length

  if (len > REMOTE_HTML_PREVIEW_MAX_BASE64_BYTES || len % 4 !== 0) {
    return false
  }

  if (len === 0) {
    return true
  }

  const pad = payload.charCodeAt(len - 1) === 61 ? (payload.charCodeAt(len - 2) === 61 ? 2 : 1) : 0
  const dataEnd = len - pad

  for (let i = 0; i < dataEnd; i += 1) {
    if (!isBase64DataCode(payload.charCodeAt(i))) {
      return false
    }
  }

  if (pad > 0) {
    const sextet = BASE64_ALPHABET.indexOf(payload[dataEnd - 1])
    const zeroMask = pad === 2 ? 0x0f : 0x03

    if (sextet < 0 || (sextet & zeroMask) !== 0) {
      return false
    }
  }

  return (len / 4) * 3 - pad <= REMOTE_HTML_PREVIEW_MAX_BYTES
}

function decodeBase64Bytes(payload: string): Uint8Array {
  const decoded = atob(payload)
  const bytes = new Uint8Array(decoded.length)

  for (let i = 0; i < decoded.length; i += 1) {
    bytes[i] = decoded.charCodeAt(i)
  }

  return bytes
}

export function validatedRemoteHtmlDataUrl(value: string): string | null {
  const prefix = 'data:text/html;base64,'

  if (!value.startsWith(prefix)) {
    return null
  }

  return isCanonicalRemoteHtmlBase64(value.slice(prefix.length)) ? value : null
}

export function decodeRemoteHtml(dataUrl: string): string | null {
  const validated = validatedRemoteHtmlDataUrl(dataUrl)

  if (!validated) {
    return null
  }

  return new TextDecoder().decode(decodeBase64Bytes(validated.slice(validated.indexOf(',') + 1)))
}

/** Keep the existing static sanitizer for plain reports. This check is only a
 * rendering hint: the isolation boundary must hold for any input. */
export function composeRemotePreview(html: string | null) {
  if (html === null) {
    return null
  }

  if (!/<script[\s/>]|\son[a-z]+\s*=/i.test(html)) {
    return { document: sanitizeRemoteHtml(html), scripts: false }
  }

  // Apply policy in a trusted, opaque shell. Its frame-src also constrains
  // navigation of the child itself, which sandbox alone would not block.
  // Setting srcdoc as a DOM attribute keeps every byte of untrusted markup
  // out of the shell's parser, even for malformed documents and end tags.
  const child = document.createElement('iframe')
  child.setAttribute('sandbox', 'allow-scripts')
  child.referrerPolicy = 'no-referrer'
  child.title = 'HTML'
  child.srcdoc = html
  // An unqualified #fragment in srcdoc would otherwise resolve to the app URL.
  const policy = [
    "default-src 'none'; frame-src 'none'; base-uri about:; form-action 'none'",
    "script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; media-src data: blob:; font-src data:"
  ].join('; ')
  const shell = [
    `<!doctype html><meta http-equiv="Content-Security-Policy" content="${policy}">`,
    '<meta name="referrer" content="no-referrer"><base href="about:srcdoc">',
    '<style>html,body,iframe{display:block;width:100%;height:100%;margin:0;border:0}</style>',
    child.outerHTML
  ].join('')

  return { document: shell, scripts: true }
}

export function sanitizeRemoteHtml(html: string): string {
  const csp = `default-src 'none'; base-uri 'none'; form-action 'none'; img-src data:; media-src data:; font-src data:; style-src 'unsafe-inline'`

  // RETURN_DOM avoids serializing a 64 MB document string only to re-parse it via DOMParser.
  const root = getRemoteHtmlPurifier().sanitize(html, {
    WHOLE_DOCUMENT: true,
    RETURN_DOM: true,
    FORBID_TAGS: ['script', 'template', 'iframe', 'frame', 'object', 'embed'],
    FORBID_ATTR: ['href', 'xlink:href', 'action', 'formaction', 'target']
  }) as HTMLElement

  const owner = root.ownerDocument
  root.querySelectorAll('meta[http-equiv]').forEach(element => {
    if (element.getAttribute('http-equiv')?.toLowerCase() === 'refresh') {
      element.remove()
    }
  })
  root.querySelectorAll('*').forEach(element => {
    for (const attribute of Array.from(element.attributes)) {
      if (attribute.localName === 'href' || attribute.localName === 'ping') {
        element.removeAttributeNode(attribute)
      }
    }
  })
  const policy = owner.createElement('meta')
  policy.httpEquiv = 'Content-Security-Policy'
  policy.content = csp
  let head = root.querySelector('head')

  if (!head) {
    head = owner.createElement('head')
    root.prepend(head)
  }

  head.prepend(policy)

  return `<!doctype html>${root.outerHTML}`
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
  const rawBytes = decodeBase64Bytes(dataUrl.slice(dataUrl.indexOf(',') + 1))
  const bytes = rawBytes.length > 0 ? rawBytes : new TextEncoder().encode('<!doctype html>')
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
  } else if (!/^(?:\/|~[\\/])/.test(raw) && !isWindowsAbsolutePath(raw) && cwd) {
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

async function enrichPreviewTarget(
  target: PreviewTarget | null,
  scope?: DesktopFsSessionScope,
  onGateway = isDesktopFsRemoteMode(scope)
): Promise<PreviewTarget | null> {
  if (
    !onGateway ||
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
      large: (result.byteSize ?? 0) > TEXT_PREVIEW_MAX_BYTES,
      mimeType: result.mimeType
    }
  } catch {
    return target
  }
}

// A docker agent's container path misses on this disk; retry once with its host path (#143098). Only reads use
// that path: saves keep the chat's own (`agentFile`), and `source` is how the file card finds its open preview.
async function agentHostPreviewTarget(
  rawTarget: string,
  scope?: DesktopFsSessionScope
): Promise<PreviewTarget | null> {
  let path = rawTarget.trim()
  let hostPath = await resolveAgentHostPath(path, scope)
  const file = hostPath ? null : withoutLineReference(path)

  if (file) {
    path = file
    hostPath = await resolveAgentHostPath(file, scope)
  }

  const target = hostPath ? await window.hermesDesktop?.normalizePreviewTarget?.(hostPath) : null

  return target
    ? {
        ...target,
        agentFile: { owner: desktopFsSessionOwner(scope), path, sessionId: scope?.sessionId },
        source: rawTarget
      }
    : null
}

/** A path the gateway will read, unseen from here: `main.py:42` names `main.py`. */
function remotePreviewTarget(rawTarget: string, cwd?: string | null): PreviewTarget | null {
  const file = /^https?:/i.test(rawTarget) ? null : withoutLineReference(rawTarget)

  return localPreviewTarget(file ?? rawTarget, cwd)
}

/** `target`, opened at the line its link names. A file whose own name ends that way has no line, and
 *  only a source view has lines to show, so rendered HTML gives way to it. */
function atLinkedLine(target: PreviewTarget | null, rawTarget: string): PreviewTarget | null {
  const raw = rawTarget.trim()
  const reference = target?.kind === 'file' ? lineReference(raw) : null

  if (!target || !reference || target.path?.endsWith(raw.slice(reference.path.length))) {
    return target
  }

  const { end, start } = reference
  const html = target.previewKind === 'html'

  return { ...target, line: { end, start }, ...(html && { renderMode: 'source' as const }) }
}

export async function normalizeOrLocalPreviewTarget(
  rawTarget: string,
  cwd?: string | null,
  scope?: DesktopFsSessionScope,
  options?: { includeLocalDirectory?: boolean }
): Promise<PreviewTarget | null> {
  return atLinkedLine(await resolvePreviewTarget(rawTarget, cwd, scope, options), rawTarget)
}

async function resolvePreviewTarget(
  rawTarget: string,
  cwd?: string | null,
  scope?: DesktopFsSessionScope,
  options?: { includeLocalDirectory?: boolean }
): Promise<PreviewTarget | null> {
  // From a window on this computer, another machine's chat names files this disk either lacks or
  // holds a different file for: its own gateway answers for them.
  if (!isDesktopFsRemoteMode() && (isDesktopFsRemoteMode(scope) || (await chatRunsElsewhere(scope)))) {
    const target = remotePreviewTarget(rawTarget, cwd)

    if (target?.kind === 'file') {
      return enrichPreviewTarget(target, scope, true)
    }
  }

  try {
    const normalized = await window.hermesDesktop?.normalizePreviewTarget?.(rawTarget, cwd || undefined)

    if (normalized) {
      // Directories and dead links arrive as typed non-previewable results
      // (#101683). Locally they must not fall through to the renderer's blind
      // classification below, which would fabricate a text tab for a path
      // that cannot be previewed. A remote backend's paths are not on this
      // machine, so remote mode keeps the fabricated fallback the gateway
      // read resolves later.
      if (options?.includeLocalDirectory && normalized.previewKind === 'directory' && !isDesktopFsRemoteMode()) {
        return normalized
      }

      if (normalized.previewKind === 'directory' || normalized.previewKind === 'missing') {
        if (isDesktopFsRemoteMode()) {
          return enrichPreviewTarget(remotePreviewTarget(rawTarget, cwd), scope)
        }

        return normalized.previewKind === 'missing' ? agentHostPreviewTarget(rawTarget, scope) : null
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
      return agentHostPreviewTarget(rawTarget, scope)
    }
  } catch {
    // Running Electron may still have the old HTML-only preview IPC. Fall
    // through to renderer-side local classification so text/images still open.
  }

  return enrichPreviewTarget(remotePreviewTarget(rawTarget, cwd), scope)
}
