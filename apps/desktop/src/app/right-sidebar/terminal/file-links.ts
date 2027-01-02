import type { IBufferCell, ILink, ILinkProvider, IMarker, Terminal } from '@xterm/xterm'

import { isDesktopFsRemoteMode } from '@/lib/desktop-fs'
import { normalizeOrLocalPreviewTarget } from '@/lib/local-preview'
import { openPreview } from '@/store/preview'

import { isTerminalLinkActivation } from './links'

// File paths printed by compilers, test runners, `git status`, `ls`, tracebacks
// (`src/app.ts:12:3`, `./build/out.log`, `~/notes.md`, `/etc/hosts`) become
// ⌘/Ctrl-click links into the preview pane, the same gesture as a URL. A token
// is underlined only once the main process confirms that exact path exists on
// this machine, so version strings and prose never light up.

const MAX_LINE_LENGTH = 2000
const MAX_CANDIDATES_PER_LINE = 10
const MAX_PATH_LENGTH = 1024
const CACHE_LIMIT = 500
const CACHE_TTL_MS = 10_000

const PATH_CHAR = String.raw`[^\s"'\x60<>()[\]{}|,;]`
// Runs of non-space path characters; a shell-escaped space (`my\ file.ts`)
// stays inside the run, and so does an apostrophe inside a word (`Bob's.md`). Quotes, brackets and trailing punctuation are trimmed
// rather than linked, so `"x.py",` and `(src/a.ts)` still yield their path.
const TOKEN_RE = new RegExp(String.raw`(?:\\ (?=${PATH_CHAR})|(?<=\w)'(?=\w)|${PATH_CHAR})+`, 'g')
// A quoted run (`"docs/Bob's Notes.md"`, `"docs/a,b.md"`) is parsed up to its
// matching quote as one path or none: its pieces are never offered. A single
// quote inside a word is an apostrophe, not an opening quote. A backslash pair
// (`\"`) inside double quotes is consumed whole, so it never ends the run early.
const QUOTED_RE = /(?<!\\)"((?:[^"\\\n]|\\[^\n])*)"|(?<![\w\\])'([^'\n]*)'(?!\w)/g
// `:12`, `:12:3`, `:12-20` and GitHub-style `#L12` / `#L12-L20` location suffixes.
const LOCATION_SUFFIX_RE = /(?::\d+(?::\d+)?(?:-\d+(?::\d+)?)?|#L\d+(?:C\d+)?(?:-L?\d+(?:C\d+)?)?):?$/
const TRAILING_PUNCT_RE = /[.:!?]+$/
// `.` and `..` are path segments, not sentence punctuation (`./dir/..`).
const DOT_SEGMENT_RE = /(?:^|[\\/])\.\.?$/
const ABSOLUTE_RE = /^(?:~(?:[\\/]|$)|\/|[A-Za-z]:[\\/]|\\\\)/

export interface PathCandidate {
  /** 0-based offset where the clickable range starts (suffix included). */
  start: number
  /** Exclusive end offset of the clickable range. */
  end: number
  /** The path to look up: location suffix removed, escaped spaces decoded. */
  path: string
}

/** Path-shaped tokens in one terminal line. Pure: existence is checked later. */
export function pathCandidates(line: string): PathCandidate[] {
  if (!line || line.length > MAX_LINE_LENGTH) {
    return []
  }

  const out: PathCandidate[] = []
  const quoted: Array<[number, number]> = []

  for (const match of line.matchAll(QUOTED_RE)) {
    const start = match.index ?? 0
    const inner = match[1] ?? match[2]
    const path = inner.replace(LOCATION_SUFFIX_RE, '')

    quoted.push([start, start + match[0].length])

    // A run holding an escaped quote is not decoded: it yields no link, and none of its pieces.
    if (inner === inner.trim() && !inner.includes('\\"') && looksLikePath(path, true)) {
      out.push({ end: start + 1 + inner.length, path, start: start + 1 })
    }
  }

  for (const match of line.matchAll(TOKEN_RE)) {
    let token = match[0]
    const start = match.index ?? 0

    // A URL belongs to the web-links provider.
    if (/^[a-z][a-z0-9+.-]*:\/\//i.test(token)) {
      continue
    }

    token = token.replace(/[:!?]+$/, '')
    token = DOT_SEGMENT_RE.test(token) ? token : token.replace(TRAILING_PUNCT_RE, '')
    const end = start + token.length

    if (quoted.some(([from, to]) => start < to && end > from)) {
      continue
    }

    const printed = token.replace(LOCATION_SUFFIX_RE, '')
    const escaped = printed.includes('\\ ')
    const path = escaped ? printed.replaceAll('\\ ', ' ') : printed

    // An escaped space joins a path (`dir/my\ file`) or a dotted name (`my\ notes.md`).
    if (!looksLikePath(path, escaped)) {
      continue
    }

    out.push({ end, path, start })
  }

  return out.sort((a, b) => a.start - b.start).slice(0, MAX_CANDIDATES_PER_LINE)
}

function looksLikePath(path: string, spaced = false): boolean {
  if (!path || path.length > MAX_PATH_LENGTH || /^[-+]/.test(path)) {
    return false
  }

  // A separator (`src/a`, `./a`, `~/a`, `/a`, `C:\a`) or a dotted file name
  // (`README.md`, `.env`); bare words and numbers are never paths here.
  if (/[\\/]/.test(path)) {
    return /[\w.~]/.test(path)
  }

  // Stem and extension each carry a letter, so `0.5s` and `v1.2.3` stay text.
  const dot = path.lastIndexOf('.')
  const stem = path.slice(0, dot)
  const ext = path.slice(dot + 1)
  const name = spaced ? /^\.?[\w-][\w. ',-]*\.[A-Za-z0-9]{1,10}$/ : /^\.?[\w-][\w.-]*\.[A-Za-z0-9]{1,10}$/

  return name.test(path) && /[A-Za-z]/.test(ext) && (stem === '' || /[A-Za-z_]/.test(stem))
}

interface Resolution {
  at: number
  path: string | null
}

const cache = new Map<string, Resolution>()

function cacheGet(key: string): Resolution | undefined {
  const hit = cache.get(key)

  if (hit && Date.now() - hit.at < CACHE_TTL_MS) {
    return hit
  }

  cache.delete(key)

  return undefined
}

function cacheSet(key: string, value: Resolution) {
  cache.delete(key)
  cache.set(key, value)

  if (cache.size > CACHE_LIMIT) {
    cache.delete(cache.keys().next().value as string)
  }
}

// Hover asks only whether this exact path exists: no content read, no search
// elsewhere for the same name. Classification waits for the click.
async function resolveOnHost(path: string, cwd: string): Promise<Resolution> {
  const key = `${cwd}\0${path}`
  const hit = cacheGet(key)

  if (hit) {
    return hit
  }

  let resolved: Resolution = { at: Date.now(), path: null }

  try {
    const found = await window.hermesDesktop?.pathKind?.(path, cwd || undefined)

    if (found?.path) {
      resolved = { at: Date.now(), path: found.path }
    }
  } catch {
    // Refused by the IPC path guard: not a link.
  }

  cacheSet(key, resolved)

  return resolved
}

const MAX_WRAPPED_ROWS = 12

interface Cell {
  /** 1-based xterm column of the cell holding this code unit. */
  x: number
  /** 1-based buffer row. */
  y: number
  width: number
}

interface LogicalLine {
  /** One entry per code unit of `text`: where it sits on screen. */
  cells: Cell[]
  /** The row limit cut the line before / after the rows read. */
  clippedEnd: boolean
  clippedStart: boolean
  text: string
}

/** The soft-wrapped line containing buffer row `row` (0-based), read cell by
 *  cell so a path wrapped mid-name still matches and wide characters (`界`)
 *  keep every later offset on its real column. */
function logicalLine(term: Terminal, row: number): LogicalLine {
  const buffer = term.buffer.active
  let first = row

  while (first > 0 && row - first < MAX_WRAPPED_ROWS && buffer.getLine(first)?.isWrapped) {
    first--
  }

  let last = row

  while (last - first < MAX_WRAPPED_ROWS && buffer.getLine(last + 1)?.isWrapped) {
    last++
  }

  const cells: Cell[] = []
  let text = ''
  let scratch: IBufferCell | undefined

  for (let index = first; index <= last; index++) {
    const line = buffer.getLine(index)
    let end = line?.length ?? 0

    // A wide character that did not fit leaves exactly the row's last cell
    // unwritten before it wraps: that one cell is padding, not a printed space.
    // Any other blank gap (an app cleared the row's end) stays a gap.
    if (line && index < last && end > 0 && !line.getCell(end - 1, scratch)?.getChars()) {
      end -= buffer.getLine(index + 1)?.getCell(0, scratch)?.getWidth() === 2 ? 1 : 0
    }

    for (let x = 0; line && x < end; x++) {
      scratch = line.getCell(x, scratch)
      const width = scratch?.getWidth() ?? 1

      // The right half of a wide character carries no text of its own.
      if (!scratch || width === 0) {
        continue
      }

      const chars = scratch.getChars() || ' '
      text += chars

      for (let unit = 0; unit < chars.length; unit++) {
        cells.push({ width, x: x + 1, y: index + 1 })
      }
    }
  }

  return {
    cells,
    clippedEnd: Boolean(buffer.getLine(last + 1)?.isWrapped),
    clippedStart: Boolean(buffer.getLine(first)?.isWrapped),
    text
  }
}

// A click opens what the printed path names at that moment: resolved again,
// exactly, against the directory the row came from. A path whose target moved
// (a symlink repointed, a file deleted) is never swapped for the hover's answer
// or for the preview resolver's near-name retries (`%20` as a space).
async function openPrinted(path: string, base: string) {
  const now = await window.hermesDesktop?.pathKind?.(path, base || undefined).catch(() => null)

  if (!now?.path) {
    return
  }

  // Shows an existing folder in the file manager; never recreates a missing one.
  if (now.kind === 'directory') {
    await window.hermesDesktop?.revealPath?.(now.path)

    return
  }

  // The preview resolver trims and retries names; open it only for this exact file.
  const target = await normalizeOrLocalPreviewTarget(now.path)

  if (target?.path === now.path) {
    openPreview(target)
  }
}

export interface TerminalFileLinkOptions {
  /** False when the printed paths live on another machine (SSH shell, remote backend). */
  isLocal: () => boolean
  /** The shell's cwd read now, unthrottled; null when this platform can't tell. */
  liveCwd?: () => Promise<null | string | undefined>
}

export interface TerminalFileLinks {
  dispose: () => void
  /** The shell's cwd changed at the cursor. Relative paths link only on rows
   *  printed since, where that cwd is the one that produced them. */
  noteCwd: (cwd: string) => void
}

/** Registers the file-path link provider on `term`. */
export function registerTerminalFileLinks(term: Terminal, options: TerminalFileLinkOptions): TerminalFileLinks {
  let cwd = ''
  let since: IMarker | undefined
  // 1 when `since` sits on the last row before the cwd's own rows, else 0.
  let sinceOffset = 0

  // Rows before the latest cwd change came from an earlier directory (or from a
  // `cd x && ls` whose change was seen only after its output): no relative links.
  const cwdForRow = (row: number): string => {
    if (!cwd || !since || term.buffer.active.type !== 'normal') {
      return ''
    }

    // A marker trimmed off the top of the scrollback means every row left is newer.
    const boundary = since.isDisposed ? 0 : since.line + sinceOffset

    return boundary >= 0 && row >= boundary ? cwd : ''
  }

  const provider: ILinkProvider = {
    provideLinks(y, callback) {
      if (!window.hermesDesktop?.pathKind || isDesktopFsRemoteMode() || !options.isLocal()) {
        callback(undefined)

        return
      }

      const line = logicalLine(term, y - 1)
      const { cells, text } = line
      const printedEnd = text.trimEnd().length

      const pending = pathCandidates(text).flatMap(candidate => {
        // A candidate at a cut edge may be a fragment of a longer path.
        if ((line.clippedStart && candidate.start === 0) || (line.clippedEnd && candidate.end >= printedEnd)) {
          return []
        }

        // xterm asks once per row; answer only for links that touch this row.
        if (cells[candidate.start].y > y || y > cells[candidate.end - 1].y) {
          return []
        }

        const absolute = ABSOLUTE_RE.test(candidate.path)
        const base = absolute ? '' : cwdForRow(cells[candidate.start].y - 1)

        return absolute || base ? [{ base, candidate }] : []
      })

      if (!pending.length) {
        callback(undefined)

        return
      }

      void Promise.all(pending.map(({ base, candidate }) => resolveOnHost(candidate.path, base))).then(resolutions => {
        const links: ILink[] = []

        resolutions.forEach((resolution, index) => {
          const { base, candidate } = pending[index]
          const start = cells[candidate.start]
          const end = cells[candidate.end - 1]

          if (!resolution.path) {
            return
          }

          links.push({
            activate: event => {
              if (isTerminalLinkActivation(event)) {
                void activate(base, candidate.path)
              }
            },
            range: { end: { x: end.x + end.width - 1, y: end.y }, start: { x: start.x, y: start.y } },
            text: text.slice(candidate.start, candidate.end)
          })
        })

        callback(links.length ? links : undefined)
      })
    }
  }

  const disposable = term.registerLinkProvider(provider)

  const noteCwd = (next: string) => {
    if (next === cwd) {
      return
    }

    since?.dispose()
    cwd = next
    sinceOffset = 0
    // Undefined on the alternate screen: nothing links relative until the next change.
    since = term.registerMarker(0)
  }

  // Erasing the marker's row disposes it while older rows survive above, which
  // would read as trimmed scrollback. Move it out of the erased rows first.
  const eraseHandler = term.parser.registerCsiHandler({ final: 'J' }, params => {
    const { baseY, cursorX, cursorY, type } = term.buffer.active

    if (type !== 'normal' || !since || since.isDisposed || since.line < baseY) {
      return false
    }

    if (params[0] === 0 && since.line > baseY + cursorY) {
      // Erase below: this cwd's next output starts at the cursor, or on the next
      // row when older text survives to the cursor's left.
      since.dispose()
      since = term.registerMarker(0)
      sinceOffset = cursorX > 0 ? 1 : 0
    } else if (params[0] === 2 && baseY > 0) {
      // Whole screen (Ctrl+L): every row left in the scrollback is older.
      since.dispose()
      since = term.registerMarker(-cursorY - 1)
      sinceOffset = 1
    }

    return false
  })

  // The throttled cwd probe can miss a quick `cd` before the output it printed.
  // A relative link opens only once the shell is confirmed still in the cwd it
  // resolved against. Moving the cwd marker stays the tracker's job.
  const activate = async (base: string, path: string) => {
    if (base && options.liveCwd) {
      const live = (await options.liveCwd().catch(() => null))?.trim()

      if (live !== base) {
        return
      }
    }

    await openPrinted(path, base)
  }

  return {
    dispose: () => {
      since?.dispose()
      eraseHandler.dispose()
      disposable.dispose()
    },
    noteCwd
  }
}

/** Test seam: forget cached existence answers. */
export function clearTerminalFileLinkCache() {
  cache.clear()
}
