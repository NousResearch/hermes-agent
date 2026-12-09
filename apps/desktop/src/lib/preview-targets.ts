import { fileUrlToNativePath } from '@hermes/shared'

import { isWindowsAbsolutePath } from '@/lib/path-compare'

const PREVIEW_MARKDOWN_RE = /\[Preview:[^\]]+\]\((?<href>#preview[:/][^)]+)\)/gi

export const MAX_FILE_LINK_TARGET_LENGTH = 4096

export function hasAsciiControlChar(value: string): boolean {
  for (let index = 0; index < value.length; index += 1) {
    const code = value.charCodeAt(index)

    if (code <= 0x1f || code === 0x7f) {
      return true
    }
  }

  return false
}

export const REMOTE_UNC_OR_MIXED_PREFIX_RE = /^(?:[\\/]{2}|[\\/](?:%(?:25)?(?:2f|5c)))/i

/** Trim only ASCII spaces so leading non-ASCII whitespace/BOM (`\u00a0`,
 *  `\ufeff`) is not silently discarded before invisible-char prefix checks. */
export function trimAsciiSpaces(value: string): string {
  return value.replace(/^ +| +$/g, '')
}

function isLeadingIgnorableUrlChar(char: string, code: number): boolean {
  return (
    code <= 0x20 ||
    code === 0x00ad ||
    code === 0x061c ||
    code === 0x180e ||
    (code >= 0x200b && code <= 0x200f) ||
    (code >= 0x202a && code <= 0x202e) ||
    (code >= 0x2060 && code <= 0x2069) ||
    code === 0xfeff ||
    /\s/.test(char)
  )
}

// Match WHATWG URL preprocessing: strip ASCII tab/CR/LF anywhere and trim
// leading C0 controls, whitespace (including NBSP), and invisible/bidi format
// characters before checking URL or UNC/protocol-relative prefixes.
export function normalizeUrlForPrefixCheck(value: string): string {
  const stripped = value.replace(/[\t\n\r]/g, '')
  let start = 0

  while (start < stripped.length) {
    const code = stripped.charCodeAt(start)

    if (isLeadingIgnorableUrlChar(stripped[start], code)) {
      start += 1
    } else {
      break
    }
  }

  return start === 0 ? stripped : stripped.slice(start)
}

/** True when `raw` starts with a UNC/protocol-relative/encoded-separator prefix
 *  (`//`, `\\`, `/\`, `\/`, `/%2f`, `/%5c`) directly or after WHATWG
 *  dot-segment resolution (`/.//evil`, `/..//evil`, `/docs/..//evil`). */
export function hasAmbiguousRootedPrefix(raw: string): boolean {
  const normalized = normalizeUrlForPrefixCheck(raw)

  if (REMOTE_UNC_OR_MIXED_PREFIX_RE.test(normalized)) {
    return true
  }

  if (normalized.startsWith('/') || normalized.startsWith('\\')) {
    try {
      const resolvedPathname = new URL(normalized, 'http://example.com').pathname

      if (REMOTE_UNC_OR_MIXED_PREFIX_RE.test(resolvedPathname)) {
        return true
      }
    } catch {
      return true
    }
  }

  return false
}

// Known file extensions that identify a workspace-relative Markdown link target
// (`docs/guide.md`, `./notes.txt`, `src/app.tsx`) as a file rather than a web
// route or version label (`pricing`, `release.v2`), and preserve literal `#`
// filenames whose full basename already ends in a known extension
// (`/home/u/notes.txt#backup.txt`). Covers documents, media, archives,
// config/data, and the source languages the preview rail highlights.
export const KNOWN_FILE_LINK_EXTENSIONS = new Set([
  '7z',
  'avi',
  'bash',
  'bat',
  'bmp',
  'bz2',
  'c',
  'cfg',
  'cjs',
  'cmd',
  'conf',
  'cpp',
  'cs',
  'css',
  'csv',
  'cts',
  'cxx',
  'diff',
  'doc',
  'docx',
  'epub',
  'fish',
  'flac',
  'gif',
  'go',
  'gql',
  'graphql',
  'gz',
  'h',
  'hcl',
  'hpp',
  'htm',
  'html',
  'ini',
  'java',
  'jpeg',
  'jpg',
  'js',
  'json',
  'jsonc',
  'jsonl',
  'jsx',
  'kt',
  'kts',
  'less',
  'log',
  'lua',
  'm4a',
  'markdown',
  'md',
  'mdown',
  'mdx',
  'mjs',
  'mkd',
  'mkv',
  'mov',
  'mp3',
  'mp4',
  'mts',
  'odp',
  'ods',
  'odt',
  'ogg',
  'opus',
  'patch',
  'pdf',
  'php',
  'png',
  'ppt',
  'pptx',
  'proto',
  'ps1',
  'py',
  'pyi',
  'rb',
  'rs',
  'rtf',
  'scala',
  'scss',
  'sh',
  'sql',
  'svelte',
  'svg',
  'swift',
  'tar',
  'tex',
  'tf',
  'tgz',
  'toml',
  'ts',
  'tsv',
  'tsx',
  'txt',
  'vue',
  'wav',
  'webm',
  'webp',
  'xls',
  'xlsx',
  'xml',
  'xz',
  'yaml',
  'yml',
  'zig',
  'zip',
  'zsh'
])

export function stripPreviewTargets(text: string): string {
  return text.replace(PREVIEW_MARKDOWN_RE, '')
}

export function extractPreviewTargets(text: string): string[] {
  const targets: string[] = []
  const seen = new Set<string>()

  for (const match of text.matchAll(PREVIEW_MARKDOWN_RE)) {
    const target = previewTargetFromMarkdownHref(match.groups?.href)

    if (target && !seen.has(target)) {
      seen.add(target)
      targets.push(target)
    }
  }

  return targets
}

export function previewMarkdownHref(target: string): string {
  return `#preview/${encodeURIComponent(target).replace(/\(/g, '%28').replace(/\)/g, '%29')}`
}

function hasKnownFileExtension(segment: string): boolean {
  const dot = segment.lastIndexOf('.')

  if (dot <= 0 || dot === segment.length - 1) {
    return false
  }

  return KNOWN_FILE_LINK_EXTENSIONS.has(segment.slice(dot + 1).toLowerCase())
}

function isAsciiLetter(code: number): boolean {
  return (code >= 0x41 && code <= 0x5a) || (code >= 0x61 && code <= 0x7a)
}

function isAsciiDigit(code: number): boolean {
  return code >= 0x30 && code <= 0x39
}

function isPathSeparator(code: number): boolean {
  return code === 0x2f || code === 0x5c
}

function isLiteralFilenameHash(target: string, segStart: number, hashIndex: number): boolean {
  return (
    target.indexOf('/', hashIndex + 1) === -1 &&
    target.indexOf('\\', hashIndex + 1) === -1 &&
    hasKnownFileExtension(target.slice(segStart))
  )
}

/**
 * Strip a trailing `#fragment` from a Markdown file link destination
 * (`docs/project-status.md#todo` → `docs/project-status.md`,
 * `docs/guide.md#part/one` → `docs/guide.md`) when the filename segment before
 * `#` already ends with a known file extension, while preserving literal `#`
 * characters inside directory or file names (`report #1.md`,
 * `/notes #2/guide.md`, `/home/u/notes.txt#backup.txt`,
 * `notes.xyz#backup.xyz`). Encode ambiguous literal hashes in filenames as
 * `%23`.
 */
export function stripFileLinkFragment(target: string): string {
  if (/^file:/i.test(target)) {
    const hashIndex = target.indexOf('#')

    return hashIndex === -1 ? target : target.slice(0, hashIndex)
  }

  let segStart = 0
  let lastDot = -1
  let extLen = -1
  let extHasLetter = false

  for (let index = 0; index < target.length; index += 1) {
    const code = target.charCodeAt(index)

    if (isPathSeparator(code)) {
      segStart = index + 1
      lastDot = -1
      extLen = -1
      extHasLetter = false
    } else if (code === 0x23) {
      if (
        lastDot > segStart &&
        extLen >= 1 &&
        extLen <= 10 &&
        extHasLetter &&
        KNOWN_FILE_LINK_EXTENSIONS.has(target.slice(lastDot + 1, index).toLowerCase())
      ) {
        // For native (non-file://) paths with no slash after `#`, keep the
        // literal path intact when the full filename itself ends with a known
        // file extension (e.g. `/home/u/notes.txt#backup.txt`).
        return isLiteralFilenameHash(target, segStart, index) ? target : target.slice(0, index)
      }

      extLen = -1
      extHasLetter = false
    } else if (code === 0x2e) {
      lastDot = index > segStart ? index : -1
      extLen = index > segStart ? 0 : -1
      extHasLetter = false
    } else if (extLen >= 0) {
      if (isAsciiLetter(code)) {
        extLen += 1
        extHasLetter = true
      } else if (isAsciiDigit(code)) {
        extLen += 1
      } else {
        extLen = -1
        extHasLetter = false
      }
    }
  }

  return target
}

export function previewTargetFromMarkdownHref(href?: string): string | null {
  if (!href?.startsWith('#preview:') && !href?.startsWith('#preview/')) {
    return null
  }

  try {
    return decodeURIComponent(href.slice('#preview'.length + 1))
  } catch {
    return null
  }
}

export function previewName(target: string): string {
  // `new URL('C:\\...')` would read the drive letter as a URL scheme.
  if (isWindowsAbsolutePath(target)) {
    return target.split(/[\\/]/).filter(Boolean).pop() || target
  }

  try {
    const url = new URL(target)

    if (url.protocol === 'file:') {
      // A URL that does not decode, or encodes a separator, is labelled by its raw path.
      return (fileUrlToNativePath(target) ?? url.pathname).split(/[\\/]/).filter(Boolean).pop() || target
    }

    const file = url.pathname.split('/').filter(Boolean).pop()

    return file || url.host
  } catch {
    return target.split(/[\\/]/).filter(Boolean).pop() || target
  }
}

/** File identity only: do not resolve symlinks, guess home, or fold path case. */
export function previewArtifactKey(target: string, cwd: string): string {
  let path = target.trim()

  if (/^https?:\/\//i.test(path)) {
    return path
  }

  if (/^file:\/\//i.test(path)) {
    const filePath = fileUrlToNativePath(path)

    if (filePath === null) {
      return path
    }

    path = filePath
  }

  const windows = /^[a-z]:[\\/]/i.test(path) || path.startsWith('\\\\')

  if (windows) {
    path = path.replace(/\\/g, '/')
  }

  if (!/^(?:\/|~\/|[a-z]:\/)/i.test(path) && cwd) {
    path = `${cwd.replace(/\/$/, '')}/${path.replace(/^\.\//, '')}`
  }

  if (/^[a-z]:[\\/]/i.test(path) || path.startsWith('\\\\')) {
    path = path.replace(/\\/g, '/')
  }

  return path.replace(/\/\.\//g, '/')
}

export function previewDisplayLabel(target: string): string {
  const escaped = previewName(target).replace(/[[\]\\]/g, '\\$&')

  return `Preview: ${escaped}`
}
