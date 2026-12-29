import { normalize } from '@/lib/text'

const VALID_LANGUAGE_RE = /^[a-z0-9][a-z0-9+#-]*$/i
const NON_CODE_FENCE_LANGUAGES = new Set(['', 'text', 'plain', 'plaintext', 'md', 'markdown'])
const DIAGRAM_LANGUAGES = new Set(['', 'text', 'txt', 'plain', 'plaintext', 'ascii', 'console'])

function isBarRow(line: string): boolean {
  const blocks = /[▀-▟■▪]{2,}/u.test(line)
  const hashes = /\S\s+#{3,}(?:\s|$)/.test(line) && /\d/.test(line)
  const progress = /^(downloading|uploading|installing|progress)\b|(?:it|[KMGT]i?B)\/s\b|%\s*\|/i

  return (blocks || hashes) && !progress.test(line)
}

/** Plain text alone is too broad: logs and configuration examples use the same fences. */
export function isTextDiagram(language: string | undefined, body: string): boolean {
  if (!DIAGRAM_LANGUAGES.has(language?.trim().toLowerCase() ?? '')) {
    return false
  }

  let bars = 0
  let connectors = 0
  let labels = 0
  let borders = 0
  let cells = false

  for (const raw of body.split('\n')) {
    const line = raw.trim()

    if (/[\p{L}\p{N}]/u.test(line)) {
      labels++
      if (isBarRow(line)) {
        bars++
      }
    }

    if (/^[↓▼⇓\s]+$/.test(line)) {
      connectors += line.replace(/\s/g, '').length
    } else if (/^[│\s]*[├└]─+/.test(line)) {
      connectors++
    }
    if (/^[┌└╭╰╔╚+][─━═-]{2,}/.test(line)) {
      borders++
    }
    cells ||= /^[│┃║|].+[│┃║|]$/.test(line)

    if (bars >= 2 || (connectors >= 2 && labels >= 2) || (borders >= 2 && cells)) {
      return true
    }
  }

  return false
}

const COMMON_CODE_LANGUAGES = new Set([
  'bash',
  'c',
  'cpp',
  'css',
  'diff',
  'go',
  'html',
  'java',
  'javascript',
  'js',
  'json',
  'jsx',
  'markdown',
  'md',
  'php',
  'python',
  'py',
  'ruby',
  'rust',
  'rs',
  'sh',
  'sql',
  'swift',
  'tsx',
  'ts',
  'typescript',
  'xml',
  'yaml',
  'yml'
])

export function sanitizeLanguageTag(tag: string): string {
  const trimmed = tag.trim()
  const first = trimmed.split(/\s/, 1)[0] || ''

  return VALID_LANGUAGE_RE.test(first) && first.length <= 16 ? first.toLowerCase() : ''
}

// Sanitized language tag → codicon glyph. Anything not listed falls back to
// the generic `code` glyph, which matches what the tool-row icons use.
const CODICON_BY_LANGUAGE: Record<string, string> = {
  bash: 'terminal',
  cmd: 'terminal',
  console: 'terminal',
  fish: 'terminal',
  powershell: 'terminal',
  ps1: 'terminal',
  sh: 'terminal',
  shell: 'terminal',
  zsh: 'terminal',

  md: 'markdown',
  markdown: 'markdown',

  json: 'json',
  json5: 'json',

  ini: 'settings-gear',
  toml: 'settings-gear',
  yaml: 'settings-gear',
  yml: 'settings-gear',
  dotenv: 'settings-gear',
  env: 'settings-gear',

  graphql: 'database',
  gql: 'database',
  mysql: 'database',
  postgres: 'database',
  postgresql: 'database',
  sql: 'database',
  sqlite: 'database',

  diff: 'diff',
  patch: 'diff',

  css: 'symbol-color',
  less: 'symbol-color',
  sass: 'symbol-color',
  scss: 'symbol-color',
  svg: 'symbol-color',

  regex: 'regex',
  regexp: 'regex',

  curl: 'globe',
  http: 'globe',

  docker: 'package',
  dockerfile: 'package',

  mermaid: 'graph'
}

export function codiconForLanguage(language: string | undefined): string {
  return CODICON_BY_LANGUAGE[sanitizeLanguageTag(language || '')] || 'code'
}

// File extension → language tag, so a filename can resolve to the same icon a
// fenced code block of that language would get. Only extensions that map to a
// non-generic codicon need an entry; everything else falls through to `code`.
const LANGUAGE_BY_EXTENSION: Record<string, string> = {
  bash: 'bash',
  cfg: 'ini',
  conf: 'ini',
  css: 'css',
  dockerfile: 'dockerfile',
  env: 'env',
  gql: 'graphql',
  graphql: 'graphql',
  ini: 'ini',
  json: 'json',
  json5: 'json',
  less: 'less',
  markdown: 'markdown',
  md: 'markdown',
  mdx: 'markdown',
  mmd: 'mermaid',
  ps1: 'powershell',
  psql: 'sql',
  sass: 'sass',
  scss: 'scss',
  sh: 'bash',
  sql: 'sql',
  svg: 'svg',
  toml: 'toml',
  yaml: 'yaml',
  yml: 'yml',
  zsh: 'zsh'
}

// Pick an icon for a file path by its extension (or bare name like
// `Dockerfile`), reusing the language→codicon map so file-edit rows and code
// blocks share one visual vocabulary. Unknown / generic code files get `code`.
export function codiconForFilename(path: string | undefined): string {
  const token = filenameExtToken(path)
  const language = LANGUAGE_BY_EXTENSION[token] || token

  return codiconForLanguage(language)
}

// Last path segment's extension (or the bare lowercased name for `Dockerfile`,
// `Makefile`, …). Shared by the icon and highlighter-language resolvers.
function filenameExtToken(path: string | undefined): string {
  const base = normalize((path || '').replace(/\\/g, '/').split('/').pop())
  const dot = base.lastIndexOf('.')

  return dot > 0 ? base.slice(dot + 1) : base
}

// File extension → highlighter language id, for syntax-highlighting diffs in
// the editing tool's own language. Unknown extensions return '' so callers fall
// back to the plain color-only diff renderer.
const SHIKI_LANGUAGE_BY_EXTENSION: Record<string, string> = {
  astro: 'astro',
  bash: 'bash',
  c: 'c',
  cc: 'cpp',
  cfg: 'ini',
  cjs: 'javascript',
  clj: 'clojure',
  cpp: 'cpp',
  cs: 'csharp',
  css: 'css',
  cxx: 'cpp',
  dart: 'dart',
  dockerfile: 'docker',
  ex: 'elixir',
  exs: 'elixir',
  fish: 'fish',
  go: 'go',
  gql: 'graphql',
  graphql: 'graphql',
  h: 'c',
  hpp: 'cpp',
  hs: 'haskell',
  htm: 'html',
  html: 'html',
  ini: 'ini',
  java: 'java',
  jl: 'julia',
  js: 'javascript',
  json: 'json',
  json5: 'json5',
  jsonc: 'jsonc',
  jsx: 'jsx',
  kt: 'kotlin',
  kts: 'kotlin',
  less: 'less',
  lua: 'lua',
  makefile: 'make',
  markdown: 'markdown',
  md: 'markdown',
  mdx: 'mdx',
  mjs: 'javascript',
  ml: 'ocaml',
  mts: 'typescript',
  nix: 'nix',
  php: 'php',
  pl: 'perl',
  proto: 'proto',
  ps1: 'powershell',
  py: 'python',
  pyi: 'python',
  r: 'r',
  rb: 'ruby',
  rs: 'rust',
  sass: 'sass',
  scala: 'scala',
  scss: 'scss',
  sh: 'bash',
  sql: 'sql',
  svelte: 'svelte',
  swift: 'swift',
  tf: 'terraform',
  toml: 'toml',
  ts: 'typescript',
  tsx: 'tsx',
  vue: 'vue',
  xml: 'xml',
  yaml: 'yaml',
  yml: 'yaml',
  zig: 'zig',
  zsh: 'bash'
}

export function shikiLanguageForFilename(path: string | undefined): string {
  return SHIKI_LANGUAGE_BY_EXTENSION[filenameExtToken(path)] || ''
}

/** Prose files (`.txt`, Markdown, anything without a grammar) soft-wrap in the
 *  file preview and its editor; code keeps its line shape and scrolls sideways. */
export function wrapsLongLines(language: string): boolean {
  return ['', 'markdown', 'mdx', 'text'].includes(language)
}

const PROSE_LINE_START_RE = /^[A-Za-z0-9"'`*-]/

const CODE_SIGNAL_RE = [
  /(^|\s)(const|let|var|function|class|import|export|return|if|for|while|switch)\b/gim,
  /=>|==|===|!=|!==|\{|\}|;|<\/?[a-z][^>]*>/gi,
  /^\s*(#include|SELECT|INSERT|UPDATE|DELETE|CREATE|DROP)\b/gim
]

const BULLET_LINE_RE = /^\s*[-*]\s+\S+/gm

// These run on every flush of a growing fence, and each caller only compares a
// count with a small threshold. So count up to that threshold and stop: real
// code settles within its first lines instead of after a full-body scan.
function countUpTo(limit: number, body: string, pattern: RegExp): number {
  let count = 0
  pattern.lastIndex = 0

  while (count < limit && pattern.test(body)) {
    count += 1
  }

  return count
}

function codeSignalsUpTo(limit: number, body: string): number {
  return CODE_SIGNAL_RE.reduce((total, pattern) => total + countUpTo(limit - total, body, pattern), 0)
}

function hasProseLines(needed: number, body: string): boolean {
  let count = 0

  for (let start = 0; start < body.length && count < needed; ) {
    const newline = body.indexOf('\n', start)
    const end = newline === -1 ? body.length : newline

    if (PROSE_LINE_START_RE.test(body.slice(start, end).trimStart())) {
      count += 1
    }

    start = end + 1
  }

  return count >= needed
}

const hasBulletLines = (needed: number, body: string): boolean =>
  countUpTo(needed, body, BULLET_LINE_RE) === needed

const hasUrlLine = (body: string): boolean => /^\s*https?:\/\/\S+\s*$/im.test(body)

const hasMarkdown = (body: string): boolean => /\*\*[^*]+\*\*/.test(body) || /`[^`\n]+`/.test(body)

// A sentence-ending punctuation mark followed by whitespace or end-of-line.
// Real wrapped prose has these; config/structured listings almost never do.
const SENTENCE_PUNCTUATION_RE = /[.!?](?:\s|$)/
// `Key: value` / `Key = value` — a settings/directive line with an explicit
// separator. Unambiguous config shape.
const CONFIG_SEPARATOR_LINE_RE = /^[A-Za-z0-9_][\w.-]*\s*[:=]\s*\S/
// A bare identifier that could be a config key (`Host`, `Port`, `HostName`,
// `API_KEY`). Used only for the short `Key value` directive form below.
const CONFIG_KEY_RE = /^[A-Za-z0-9_][\w.-]*$/

// True when a single line looks like a config directive rather than prose.
// Either an explicit `Key: value` / `Key = value`, or a short whitespace
// directive of 2-3 tokens led by an identifier (`Host example`, `Port 22`,
// `HostName 10.0.0.1`). The token cap is what separates it from prose — a
// real sentence line has more words than a config directive, so a
// punctuation-less prose fragment like `the quick brown fox jumps` (5 tokens)
// is NOT treated as config.
function isConfigDirectiveLine(line: string): boolean {
  const trimmed = line.trim()

  if (CONFIG_SEPARATOR_LINE_RE.test(trimmed)) {
    return true
  }

  const tokens = trimmed.split(/\s+/)

  return tokens.length >= 2 && tokens.length <= 3 && CONFIG_KEY_RE.test(tokens[0])
}

/**
 * True when a fenced block looks like structured / config / tabular text
 * rather than wrapped prose. Such blocks (SSH config, .env dumps, INI-style
 * settings, key/value listings) trip the prose heuristics' "3+ plain lines,
 * no JS/SQL tokens" rule and get their fence stripped — rendering as a flat
 * paragraph instead of a code block. This veto keeps them fenced.
 *
 * Two signals, biased toward keeping the fence when ambiguous:
 *   - ANY indented continuation line (leading whitespace before content):
 *     prose is not indented line-by-line, but config stanzas are
 *     (`Host x` / `    HostName y`).
 *   - No sentence-ending punctuation AND a majority of lines are
 *     `Key value` / `Key: value` directives (see isConfigDirectiveLine).
 */
export function isLikelyStructuredText(body: string): boolean {
  const lines = scanLines(body)

  if (lines.total < 2) {
    return false
  }

  if (lines.indented) {
    return true
  }

  return !lines.sentence && lines.config >= Math.max(2, Math.ceil(lines.total * 0.6))
}

/** What isLikelyStructuredText needs to know about the non-blank lines of a body. */
interface LineScan {
  config: number
  indented: boolean
  sentence: boolean
  total: number
}

function addLines(body: string, from: number, to: number, scan: LineScan): LineScan {
  const next = { ...scan }

  for (let start = from; start < to; ) {
    const newline = body.indexOf('\n', start)
    const end = newline === -1 ? to : newline
    const line = body.slice(start, end)
    const trimmed = line.trim()

    if (trimmed) {
      next.total += 1
      next.indented ||= /^\s/.test(line)
      next.sentence ||= SENTENCE_PUNCTUATION_RE.test(trimmed)
      next.config += isConfigDirectiveLine(trimmed) ? 1 : 0
    }

    start = end + 1
  }

  return next
}

// The scan of each recent body's complete lines. A streamed fence only grows, so
// the next flush resumes here and reads just the new lines. Keyed purely on
// content; a few entries cover the fences that stream at once.
const LINE_SCANS_MAX = 4
const lineScans: { complete: string; scan: LineScan }[] = []
const NO_LINES: LineScan = { config: 0, indented: false, sentence: false, total: 0 }

function scanLines(body: string): LineScan {
  const completeLength = body.lastIndexOf('\n') + 1
  // Slices compare as whole buffers; startsWith walks a 32 KB fence by character.
  const known = lineScans.findIndex(({ complete }) => body.slice(0, complete.length) === complete)
  const from = known === -1 ? { complete: '', scan: NO_LINES } : lineScans.splice(known, 1)[0]
  const scan = addLines(body, from.complete.length, completeLength, from.scan)

  if (completeLength > 0) {
    lineScans.push({ complete: body.slice(0, completeLength), scan })

    if (lineScans.length > LINE_SCANS_MAX) {
      lineScans.shift()
    }
  }

  return addLines(body, completeLength, body.length, scan)
}

export function isLikelyProseFence(info: string, body: string): boolean {
  const trimmedInfo = info.trim()
  const rawInfo = trimmedInfo.toLowerCase()
  const language = sanitizeLanguageTag(info)
  const infoToken = trimmedInfo.split(/\s+/, 1)[0] || ''
  const hasInfoTail = Boolean(trimmedInfo) && trimmedInfo !== infoToken

  if (/^[-*+]\s/.test(rawInfo) || /^https?:\/\//.test(rawInfo)) {
    return true
  }

  const plainText = NON_CODE_FENCE_LANGUAGES.has(language)

  // A bare code tag (```ts) is a code fence whatever its body says.
  if (!hasInfoTail && !plainText) {
    return false
  }

  const trimmed = body.trim()

  if (!trimmed) {
    return false
  }

  if (
    hasInfoTail &&
    (hasProseLines(2, trimmed) || hasBulletLines(1, trimmed) || hasUrlLine(trimmed)) &&
    codeSignalsUpTo(3, trimmed) <= 2
  ) {
    return true
  }

  // Config / key-value / indented listings are not prose — keep their fence
  // so an SSH config, .env, or INI block renders as a code block instead of
  // being unwrapped into a paragraph.
  if (!plainText || isLikelyStructuredText(body)) {
    return false
  }

  const signals = codeSignalsUpTo(3, trimmed)

  return (
    (signals === 0 && hasProseLines(3, trimmed)) ||
    (signals <= 2 && hasBulletLines(2, trimmed) && hasMarkdown(trimmed))
  )
}

export function isLikelyProseCodeBlock(language: string | undefined, code: string | undefined): boolean {
  const cleanLanguage = sanitizeLanguageTag(language || '')
  const body = code || ''
  const trimmed = body.trim()

  if (!trimmed) {
    return false
  }

  // A bullet list with markdown emphasis is prose even when it happens to be
  // structured; the config veto below is only meant to protect config/kv
  // listings, so let the bullet-prose case win first.
  if (hasBulletLines(1, trimmed) && (hasMarkdown(trimmed) || hasProseLines(2, trimmed))) {
    return codeSignalsUpTo(3, trimmed) < 3
  }

  const plainText = NON_CODE_FENCE_LANGUAGES.has(cleanLanguage)

  // Config / key-value / indented listings are code, not prose — never
  // unwrap them (SSH config, .env, INI, key/value tables).
  if ((!plainText && COMMON_CODE_LANGUAGES.has(cleanLanguage)) || isLikelyStructuredText(body)) {
    return false
  }

  return plainText
    ? hasProseLines(3, trimmed) && codeSignalsUpTo(1, trimmed) === 0
    : hasProseLines(2, trimmed) && codeSignalsUpTo(2, trimmed) <= 1
}
