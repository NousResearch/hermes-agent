'use client'

import { useStore } from '@nanostores/react'
import type { ThemedToken } from '@pierre/highlights'
import * as React from 'react'

import { chunkLines, type LineChunk, useFixedRowWindow } from '@/components/chat/fixed-row-window'
import { estimateWrappedLines, useMeasuredChunkWindow } from '@/components/chat/measured-chunk-window'
import { exceedsHighlightBudget, SHIKI_THEME } from '@/components/chat/shiki-highlighter'
import { ErrorBoundary } from '@/components/error-boundary'
import { useSeenOnce } from '@/hooks/use-seen-once'
import { stripDiffFileHeaders } from '@/lib/diff-headers'
import { shikiLanguageForFilename } from '@/lib/markdown-code'
import { cn } from '@/lib/utils'
import { $diffWrapLines } from '@/store/diff-wrap'

/**
 * Renders a unified diff for a tool's file edit. Two paths share one parse:
 *  - `SyntaxDiff` highlights the change *content* in the file's language,
 *    then paints the add/remove tint on each line.
 *  - `DiffLines` is the color-only fallback (no language, over budget, or while
 *    the highlighter loads).
 * Both drop git file-headers + `@@` hunk noise and the `+/-` gutter so changes
 * read by color + a 2px gutter accent, the way Cursor does.
 */
type DiffKind = 'add' | 'context' | 'remove'

export interface DiffLine {
  kind: DiffKind
  text: string
  /** 1-based line number in the old/new file (absent on the "other" side of an
   *  add/remove, and on hunk-separator blanks). Only used when line numbers are
   *  shown (the preview's full diff). */
  newNo?: number
  oldNo?: number
}

interface ParsedHunk {
  lines: Array<{ kind: DiffKind; text: string }>
  newStart: number
  oldStart: number
}

// Tint + 2px gutter accent per change kind. Text color is included for the
// plain renderer; the highlighted path omits it so syntax colors win, layering only
// the background + border.
const DIFF_KIND_TINT: Record<DiffKind, string> = {
  add: 'border-(--ui-diff-add-border) bg-(--ui-diff-add-background)',
  context: 'border-transparent',
  remove: 'border-(--ui-diff-remove-border) bg-(--ui-diff-remove-background)'
}

const DIFF_KIND_TEXT: Record<DiffKind, string> = {
  add: 'text-(--ui-diff-add-foreground)',
  context: '',
  remove: 'text-(--ui-diff-remove-foreground)'
}

const DIFF_LINE_BASE = 'block min-w-max whitespace-pre border-l-2 px-2.5 py-px'
// `wrap-anywhere` breaks a long URL or hash too, so a wrapped row never needs a sideways scroll.
const DIFF_LINE_BASE_WRAP = 'block whitespace-pre-wrap wrap-anywhere border-l-2 px-2.5 py-px'
const PREVIEW_DIFF_LINE_BASE = 'block h-5 min-w-max whitespace-pre px-2.5 leading-5'
const PREVIEW_DIFF_LINE_BASE_WRAP = 'block min-h-5 whitespace-pre-wrap wrap-anywhere px-2.5 leading-5'
const PREVIEW_CHUNK_LINES = 200
const PREVIEW_LINE_PX = 20
const PREVIEW_OVERSCAN_LINES = 400
// Wrapped rows are measured by chunk; small ones keep few rows mounted when every line is long.
const WRAPPED_CHUNK_LINES = 50
// Roughly one monospace character at the diff's size, and what padding and gutter take off a line.
// They only place the overview ticks.
const CHAR_PX = 6.7
const ROW_CHROME_PX = 60

// Bleed out of the tool-card body's `p-1.5` so tints/borders run flush to the
// card edges (rounded corners clip via the card's overflow); compact height
// with internal scroll like a code block.
// `overscroll-y-auto` so reaching the box's top/bottom hands the wheel back to
// the page (no scroll-trap); `overscroll-x-contain` keeps a trackpad's sideways
// overscroll on long code lines from firing browser back/forward navigation.
const DIFF_BOX_CLASS =
  '-mx-1.5 -mb-1.5 max-h-[12rem] max-w-none min-w-0 overflow-auto overscroll-x-contain overscroll-y-auto font-mono text-[length:calc(0.7rem*var(--conversation-meta-scale,1))] leading-relaxed text-(--ui-text-secondary)'

function diffKind(line: string): DiffKind {
  if (line.startsWith('+') && !line.startsWith('+++')) {
    return 'add'
  }

  if (line.startsWith('-') && !line.startsWith('---')) {
    return 'remove'
  }

  return 'context'
}

// Drop the leading +/-/space gutter so changes read by color alone, keeping the
// rest of the indentation intact.
function stripDiffMarker(line: string): string {
  if (diffKind(line) !== 'context' || line.startsWith(' ')) {
    return line.slice(1)
  }

  return line
}

/** Re-exported so existing importers keep working; the logic lives in the pure helper. */
export { stripDiffFileHeaders }

function parseHunks(diff: string): ParsedHunk[] {
  const hunks: ParsedHunk[] = []
  let active: null | ParsedHunk = null
  // Lines the hunk header still promises on each side. Within them the first character is the marker, so a
  // removed `---` rule is a removal, not a file header.
  let oldLeft = 0
  let newLeft = 0

  for (const line of stripDiffFileHeaders(diff).split('\n')) {
    if (line.startsWith('@@')) {
      const match = /@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@/.exec(line)

      if (!match) {
        active = null

        continue
      }

      active = { oldStart: Number(match[1]), newStart: Number(match[3]), lines: [] }
      oldLeft = Number(match[2] ?? 1)
      newLeft = Number(match[4] ?? 1)
      hunks.push(active)

      continue
    }

    if (!active || line.startsWith('\\')) {
      continue
    }

    if (line.startsWith('-') && oldLeft > 0) {
      active.lines.push({ kind: 'remove', text: line.slice(1) })
      oldLeft -= 1
    } else if (line.startsWith('+') && newLeft > 0) {
      active.lines.push({ kind: 'add', text: line.slice(1) })
      newLeft -= 1
    } else {
      active.lines.push({ kind: diffKind(line), text: stripDiffMarker(line) })
      oldLeft -= 1
      newLeft -= 1
    }
  }

  return hunks
}

// Cleaned diff → renderable lines: file-headers + `@@` hunks dropped (a blank
// separator kept between hunks), markers stripped, kind recorded. Old/new line
// numbers are tracked from each `@@ -a,b +c,d @@` header so a caller that wants
// a gutter (the preview) can render them; the blank separator carries none.
function parseDiff(diff: string): DiffLine[] {
  const hunks = parseHunks(diff)

  if (hunks.length === 0) {
    // Fallback for unexpected non-hunk payloads.
    return stripDiffFileHeaders(diff)
      .split('\n')
      .map(line => ({ kind: diffKind(line), text: stripDiffMarker(line) }))
  }

  const out: DiffLine[] = []
  let emitted = false
  let oldNo = 1
  let newNo = 1

  for (const hunk of hunks) {
    oldNo = hunk.oldStart
    newNo = hunk.newStart

    if (emitted) {
      out.push({ kind: 'context', text: '' })
    }

    for (const line of hunk.lines) {
      const entry: DiffLine = { kind: line.kind, text: line.text }

      if (line.kind === 'add') {
        entry.newNo = newNo++
      } else if (line.kind === 'remove') {
        entry.oldNo = oldNo++
      } else {
        entry.oldNo = oldNo++
        entry.newNo = newNo++
      }

      out.push(entry)
      emitted = true
    }
  }

  return out
}

// Build a full-file diff view anchored to the CURRENT file text. Every current
// line is emitted from `fullText` with its real new-file line number; hunks only
// mark those rows as added and insert deleted rows between them. That keeps the
// preview's SOURCE and DIFF views on the same line map even when git returns
// compact hunks or removed-only rows.
function parseFullFileDiff(diff: string, fullText: string): DiffLine[] {
  const hunks = parseHunks(diff)
  const fullLines = fullText.split('\n')

  if (hunks.length === 0) {
    return fullLines.map((text, index) => ({ kind: 'context', newNo: index + 1, oldNo: index + 1, text }))
  }

  const added = new Set<number>()
  const oldNoByNewNo = new Map<number, number>()
  const removalsByNewNo = new Map<number, DiffLine[]>()
  const out: DiffLine[] = []

  for (const hunk of hunks) {
    let oldNo = hunk.oldStart
    let newNo = hunk.newStart

    for (const line of hunk.lines) {
      if (line.kind === 'add') {
        added.add(newNo)
        newNo += 1
      } else if (line.kind === 'remove') {
        const anchor = Math.max(1, Math.min(newNo, fullLines.length + 1))
        const bucket = removalsByNewNo.get(anchor) ?? []

        bucket.push({ kind: 'remove', oldNo, text: line.text })
        removalsByNewNo.set(anchor, bucket)
        oldNo += 1
      } else {
        oldNoByNewNo.set(newNo, oldNo)
        oldNo += 1
        newNo += 1
      }
    }
  }

  for (let index = 0; index < fullLines.length; index += 1) {
    const newNo = index + 1
    const removals = removalsByNewNo.get(newNo)

    if (removals) {
      out.push(...removals)
    }

    out.push({
      kind: added.has(newNo) ? 'add' : 'context',
      newNo,
      oldNo: oldNoByNewNo.get(newNo),
      text: fullLines[index] ?? ''
    })
  }

  const trailingRemovals = removalsByNewNo.get(fullLines.length + 1)

  if (trailingRemovals) {
    out.push(...trailingRemovals)
  }

  return out
}

/** Exported for the lazily-loaded SyntaxDiff (syntax-diff.tsx). */
export function DiffBody({ lines, syntax, wrap }: { lines: DiffLine[]; syntax?: boolean; wrap?: boolean }) {
  const lineClass = wrap ? DIFF_LINE_BASE_WRAP : DIFF_LINE_BASE

  return (
    <>
      {lines.map((line, index) => (
        <span
          className={cn(lineClass, DIFF_KIND_TINT[line.kind], !syntax && DIFF_KIND_TEXT[line.kind])}
          data-find-row={index}
          key={`${index}-${line.text}`}
        >
          {line.text || ' '}
        </span>
      ))}
    </>
  )
}

// Token fontStyle is a bitmask: Italic=1, Bold=2, Underline=4.
function tokenStyle({ bgColor, color, fontStyle = 0 }: ThemedToken): React.CSSProperties | undefined {
  if (!color && !bgColor && !fontStyle) {
    return undefined
  }

  return {
    backgroundColor: bgColor,
    color,
    fontStyle: fontStyle & 1 ? 'italic' : undefined,
    fontWeight: fontStyle & 2 ? 700 : undefined,
    textDecorationLine: fontStyle & 4 ? 'underline' : undefined
  }
}

function useThemeName() {
  const current = () => (document.documentElement.classList.contains('dark') ? SHIKI_THEME.dark : SHIKI_THEME.light)
  const [theme, setTheme] = React.useState(current)

  React.useEffect(() => {
    const observer = new MutationObserver(() => setTheme(current()))

    observer.observe(document.documentElement, { attributeFilter: ['class'], attributes: true })

    return () => observer.disconnect()
  }, [])

  return theme
}

/** A row's text: its tokens once highlighted, the plain line until then. */
function DiffRowText({ line, tokens }: { line: DiffLine; tokens?: ThemedToken[] }) {
  if (!tokens?.length) {
    return line.text || ' '
  }

  return tokens.map((token, index) => (
    <span key={`${index}-${token.offset}`} style={tokenStyle(token)}>
      {token.content}
    </span>
  ))
}

function PreviewDiffRows({
  afterLines,
  beforeLines,
  chunks,
  tokens
}: {
  afterLines: number
  beforeLines: number
  chunks: Array<LineChunk<DiffLine>>
  tokens: ThemedToken[][] | null
}) {
  return (
    <>
      {beforeLines > 0 && <div aria-hidden style={{ height: beforeLines * PREVIEW_LINE_PX }} />}
      {chunks.map(chunk => (
        <div className="block" key={chunk.start}>
          {chunk.lines.map((line, offset) => {
            const index = chunk.start + offset

            return (
              <span
                className={cn(PREVIEW_DIFF_LINE_BASE, DIFF_KIND_TINT[line.kind])}
                data-find-row={index}
                key={`${index}-${line.text}`}
              >
                <DiffRowText line={line} tokens={tokens?.[index]} />
              </span>
            )
          })}
        </div>
      ))}
      {afterLines > 0 && <div aria-hidden style={{ height: afterLines * PREVIEW_LINE_PX }} />}
    </>
  )
}

interface TokenizedDiff {
  code: string
  language: string
  theme: string
  tokens: ThemedToken[][]
}

/** The diff's highlighted lines, or null while they load. No `language` means no highlighting. */
function useDiffTokens(lines: DiffLine[], language: string | undefined): ThemedToken[][] | null {
  const code = React.useMemo(() => lines.map(line => line.text).join('\n'), [lines])
  const theme = useThemeName()
  const [result, setResult] = React.useState<TokenizedDiff>()

  // Tokens paint only on the text, language and theme they were made for:
  // new props re-render this instance before the effect below runs.
  const tokens =
    result && result.code === code && result.language === language && result.theme === theme ? result.tokens : null

  React.useEffect(() => {
    if (!language) {
      return
    }

    let cancelled = false
    const settle = (next: ThemedToken[][]) => {
      if (!cancelled) {
        setResult({ code, language, theme, tokens: next })
      }
    }

    // Dynamic import keeps the highlighter chunk off the cold-start path —
    // this effect only runs once a highlightable diff is on screen.
    void import('./highlight-engine')
      .then(({ highlightTokens }) => settle(highlightTokens(code, language, theme)))
      .catch(() => settle([]))

    return () => {
      cancelled = true
    }
  }, [code, language, theme])

  return tokens
}

function TokenizedDiffBody({ language, lines, wrap }: { language: string; lines: DiffLine[]; wrap: boolean }) {
  const tokens = useDiffTokens(lines, language)

  if (!tokens) {
    return <DiffBody lines={lines} wrap={wrap} />
  }

  return lines.map((line, index) => (
    <span
      className={cn(wrap ? PREVIEW_DIFF_LINE_BASE_WRAP : PREVIEW_DIFF_LINE_BASE, DIFF_KIND_TINT[line.kind])}
      data-find-row={index}
      key={`${index}-${line.text}`}
    >
      <DiffRowText line={line} tokens={tokens[index]} />
    </span>
  ))
}

// Classes for one highlighted `.line`: the diff tint for its kind, so the
// syntax-highlighted output keeps add/remove backgrounds + the gutter accent.
// Exported for the lazily-loaded SyntaxDiff (syntax-diff.tsx).
export function diffLineClass(kind: DiffKind, wrap = false): string {
  return cn('line', wrap ? DIFF_LINE_BASE_WRAP : DIFF_LINE_BASE, DIFF_KIND_TINT[kind])
}

function SyntaxDiff({ language, lines, wrap }: { language: string; lines: DiffLine[]; wrap?: boolean }) {
  // The highlighter lives in a lazily-loaded module (syntax-diff.tsx) so its
  // chunk stays off the cold-start path. Until it loads, show the plain
  // colored diff — no flash.
  //
  // A rejected dynamic import (e.g. a packaged app whose renderer window is
  // pointed at the asar copy of dist/ while the chunk only exists in
  // app.asar.unpacked, #93479) throws past Suspense, which only covers the
  // pending state. Without a local boundary that throw reaches the workspace
  // ContribBoundary and blanks the whole pane instead of just this diff.
  return (
    <ErrorBoundary fallback={() => <DiffBody lines={lines} wrap={wrap} />} label="syntax-diff">
      <React.Suspense fallback={<DiffBody lines={lines} wrap={wrap} />}>
        <LazySyntaxDiff language={language} lines={lines} wrap={wrap} />
      </React.Suspense>
    </ErrorBoundary>
  )
}

const LazySyntaxDiff = React.lazy(() => import('./syntax-diff'))

interface DiffLinesProps extends Omit<React.ComponentProps<'pre'>, 'children'> {
  text: string
}

export function DiffLines({ className, text, ...props }: DiffLinesProps) {
  const lines = React.useMemo(() => parseDiff(text), [text])

  return (
    <pre className={cn(DIFF_BOX_CLASS, className)} data-slot="diff-lines" {...props}>
      <DiffBody lines={lines} />
    </pre>
  )
}

// Coalesce consecutive same-kind changed rows into runs, each placed by its
// rows' share of the diff's height (no DOM measurement; a wrapped row counts as
// the lines it is likely to take). Context rows produce no tick.
function overviewRuns(lines: DiffLine[], columns: number | undefined): { kind: 'add' | 'remove'; sizePct: number; startPct: number }[] {
  const heightOf = (line: DiffLine) => (columns ? estimateWrappedLines(line.text, columns) : 1)
  const total = lines.reduce((sum, line) => sum + heightOf(line), 0) || 1
  const runs: { kind: 'add' | 'remove'; sizePct: number; startPct: number }[] = []
  let top = 0

  for (let i = 0; i < lines.length;) {
    const kind = lines[i].kind
    const start = top

    while (i < lines.length && lines[i].kind === kind) {
      top += heightOf(lines[i])
      i += 1
    }

    if (kind !== 'context') {
      runs.push({ kind, sizePct: ((top - start) / total) * 100, startPct: (start / total) * 100 })
    }
  }

  return runs
}

// VS Code-style overview ruler: a thin strip pinned to the diff's right edge with
// a green/red tick per change. Pinned to the viewport (not the scrolled content)
// by living as an absolute sibling of the scroller inside a relative wrapper — so
// no scroll listener.
function DiffOverviewRuler({
  heightPx,
  lines,
  wrapColumns
}: {
  heightPx: number
  lines: DiffLine[]
  /** Characters that fit on one line of a wrapped view. */
  wrapColumns?: number
}) {
  const runs = React.useMemo(() => overviewRuns(lines, wrapColumns), [lines, wrapColumns])

  if (runs.length === 0) {
    return null
  }

  return (
    <div aria-hidden className="pointer-events-none absolute top-0 right-0 bottom-0 w-1.5 opacity-80">
      {/* Cap the tick field to the diff's natural height so a short diff renders
          thin, line-aligned ticks instead of stretching a few changes into gross
          full-height blocks. A long diff hits the 100% cap and compresses into a
          true overview. */}
      <div className="relative w-full" style={{ height: `min(100%, ${heightPx}px)` }}>
        {runs.map((run, index) => (
          <div
            className={cn(
              'absolute inset-x-0',
              run.kind === 'add' ? 'bg-(--ui-diff-add-border)' : 'bg-(--ui-diff-remove-border)'
            )}
            key={index}
            style={{ height: `max(0.125rem, ${run.sizePct}%)`, top: `${run.startPct}%` }}
          />
        ))}
      </div>
    </div>
  )
}

interface WindowedDiffProps {
  /** The row at the top of the pane, handed over when wrapping is switched. */
  anchorRow: React.RefObject<number>
  findRows?: readonly string[]
  lines: DiffLine[]
  showLineNumbers: boolean
  tokens: ThemedToken[][] | null
}

const GUTTER_CELL = 'w-9 pr-2 text-right leading-5 tabular-nums'

/** Unwrapped rows are all one height, so the window is plain arithmetic. With line numbers, a VS
 *  Code-style gutter (new number for context/adds) sits in a left column. */
function FixedDiff({ anchorRow, findRows, lines, showLineNumbers, tokens }: WindowedDiffProps) {
  const lineChunks = React.useMemo(() => chunkLines(lines, PREVIEW_CHUNK_LINES), [lines])

  const { afterRows, beforeRows, endChunk, onScroll, scrollerRef, startChunk } = useFixedRowWindow({
    findRows,
    overscanRows: PREVIEW_OVERSCAN_LINES,
    rowPx: PREVIEW_LINE_PX,
    rowsPerChunk: PREVIEW_CHUNK_LINES,
    totalRows: lines.length
  })

  React.useLayoutEffect(() => {
    const node = scrollerRef.current

    if (!node) {
      return
    }

    if (anchorRow.current > 0) {
      node.scrollTop = anchorRow.current * PREVIEW_LINE_PX
    }

    return () => {
      // A hidden pane reads as scrolled to the top.
      if (node.clientHeight > 0) {
        anchorRow.current = Math.round(node.scrollTop / PREVIEW_LINE_PX)
      }
    }
  }, [anchorRow, scrollerRef])

  const chunks = lineChunks.slice(startChunk, endChunk + 1)
  const rows = <PreviewDiffRows afterLines={afterRows} beforeLines={beforeRows} chunks={chunks} tokens={tokens} />

  return (
    <>
      <div
        className={cn('absolute inset-0 overflow-auto', showLineNumbers && 'pr-2.5')}
        onScroll={onScroll}
        ref={scrollerRef}
      >
        {showLineNumbers ? (
          <div className="grid min-w-max grid-cols-[auto_minmax(0,1fr)]">
            <div
              className="sticky left-0 z-1 select-none bg-(--ui-editor-surface-background) text-muted-foreground/55"
              // Masks the code scrolling horizontally beneath it, so it has to
              // stay opaque when window glass thins the field. See
              // `[data-glass-opaque]` in styles.css.
              data-glass-opaque=""
            >
              {beforeRows > 0 && <div aria-hidden style={{ height: beforeRows * PREVIEW_LINE_PX }} />}
              {chunks.map(chunk => (
                <div className="block" key={chunk.start}>
                  {chunk.lines.map((line, offset) => (
                    <div className={cn('h-5', GUTTER_CELL)} key={`${chunk.start + offset}-${line.oldNo}-${line.newNo}`}>
                      {line.newNo ?? ''}
                    </div>
                  ))}
                </div>
              ))}
              {afterRows > 0 && <div aria-hidden style={{ height: afterRows * PREVIEW_LINE_PX }} />}
            </div>
            <div className="min-w-0">{rows}</div>
          </div>
        ) : (
          <div className="min-w-0">{rows}</div>
        )}
      </div>
      <DiffOverviewRuler heightPx={lines.length * PREVIEW_LINE_PX} lines={lines} />
    </>
  )
}

// Memoized: the virtualizer renders its owner on every range change.
const WrappedDiffChunk = React.memo(function WrappedDiffChunk({
  chunk,
  showLineNumbers,
  tokens
}: Pick<WindowedDiffProps, 'showLineNumbers' | 'tokens'> & { chunk: LineChunk<DiffLine> }) {
  return chunk.lines.map((line, offset) => {
    const index = chunk.start + offset

    // One grid per line: its number stays level with the line's first row, however tall it wraps.
    return (
      <div className={cn(showLineNumbers && 'grid grid-cols-[auto_minmax(0,1fr)]')} key={index}>
        {showLineNumbers && (
          <div className={cn('select-none text-muted-foreground/55', GUTTER_CELL)}>{line.newNo ?? ''}</div>
        )}
        <span className={cn(PREVIEW_DIFF_LINE_BASE_WRAP, DIFF_KIND_TINT[line.kind])} data-find-row={index}>
          <DiffRowText line={line} tokens={tokens?.[index]} />
        </span>
      </div>
    )
  })
})

const diffRowText = (line: DiffLine) => line.text

/** Wrapped rows have any height, so chunks are measured once mounted. */
function WrappedDiff({ anchorRow, findRows, lines, showLineNumbers, tokens }: WindowedDiffProps) {
  const chunks = React.useMemo(() => chunkLines(lines, WRAPPED_CHUNK_LINES), [lines])

  const { items, measureRef, paneWidth, scrollerRef, totalPx } = useMeasuredChunkWindow({
    anchorRow,
    chunkRows: WRAPPED_CHUNK_LINES,
    chunks,
    findRows,
    overscan: 1,
    rowAttr: 'data-find-row',
    rowText: diffRowText
  })

  const wrapColumns = Math.max(20, Math.floor((paneWidth - ROW_CHROME_PX) / CHAR_PX))

  return (
    <>
      <div
        className={cn('absolute inset-0 overflow-x-hidden overflow-y-auto', showLineNumbers && 'pr-2.5')}
        data-copy-as-text=""
        ref={scrollerRef}
      >
        <div className="relative" style={{ height: totalPx }}>
          {items.map(item => (
            <div
              className="absolute inset-x-0"
              data-index={item.index}
              key={item.key}
              ref={measureRef}
              style={{ top: item.start }}
            >
              <WrappedDiffChunk chunk={chunks[item.index]!} showLineNumbers={showLineNumbers} tokens={tokens} />
            </div>
          ))}
        </div>
      </div>
      <DiffOverviewRuler heightPx={totalPx} lines={lines} wrapColumns={wrapColumns} />
    </>
  )
}

/** Mounts only the rows near the viewport, so a large diff never mounts every line (the whole diff
 *  is still tokenized once). The scroller owns scroll, so the overview ruler (an absolute sibling)
 *  stays viewport-fixed. */
function WindowedDiff({
  language,
  lines,
  showLineNumbers,
  wrap
}: Pick<WindowedDiffProps, 'lines' | 'showLineNumbers'> & { language?: string; wrap: boolean }) {
  const anchorRow = React.useRef(0)
  const tokens = useDiffTokens(lines, language)

  // Find-in-page searches every row of the full-file preview diff, not just the
  // mounted window. Same text each row renders (an empty row shows a space).
  const findRows = React.useMemo(
    () => (showLineNumbers ? lines.map(line => line.text || ' ') : undefined),
    [lines, showLineNumbers]
  )

  const View = wrap ? WrappedDiff : FixedDiff

  return (
    <View
      anchorRow={anchorRow}
      findRows={findRows}
      lines={lines}
      showLineNumbers={showLineNumbers}
      tokens={tokens}
    />
  )
}

interface FileDiffPanelProps {
  /** Override the default (tool-card) box styling — the full-height preview
   *  cancels the bleed/clamp so the diff fills its pane. */
  className?: string
  diff: string
  /** Current file text. When provided, the panel expands hunked diffs into a
   *  full-file view so unchanged lines are preserved between hunks. */
  fullText?: string
  path?: string
  /** Render an old/new line-number gutter (the full preview diff). The compact
   *  tool-card + inline review diff leave this off. */
  showLineNumbers?: boolean
  /** Window the rows (fixed-row virtualization) WITHOUT a gutter — for a large
   *  diff in a scrolling pane (the review panel), so only visible rows mount
   *  instead of highlighting every line. `showLineNumbers` implies windowing. */
  virtualized?: boolean
  /** Always wrap. Left out, the panel follows the user's shared "wrap lines" preference. */
  wrap?: true
}

export function FileDiffPanel({
  className,
  diff,
  fullText,
  path,
  showLineNumbers = false,
  virtualized = false,
  wrap: alwaysWrap
}: FileDiffPanelProps) {
  const wrapPreference = useStore($diffWrapLines)
  const wrap = alwaysWrap ?? wrapPreference

  const lines = React.useMemo(
    () => (fullText != null ? parseFullFileDiff(diff, fullText) : parseDiff(diff)),
    [diff, fullText]
  )

  const language = shikiLanguageForFilename(path)
  const highlightLanguage = language && !exceedsHighlightBudget(fullText ?? diff) ? language : undefined
  const windowed = showLineNumbers || virtualized
  // Edit-tool cards open their diff by default, so a session full of file edits
  // used to tokenize every diff in the loaded window on each switch (seconds of
  // highlighting on the click path). The compact card keeps the plain colored rows
  // until it is first on screen. Windowed panels are unchanged: they mount only
  // the visible rows but still tokenize the whole diff.
  const boxRef = React.useRef<HTMLDivElement>(null)
  const seen = useSeenOnce(boxRef, Boolean(highlightLanguage) && !windowed)
  const wrapAttr = wrap ? '' : undefined

  if (windowed) {
    return (
      <div
        className={cn(DIFF_BOX_CLASS, 'relative overflow-hidden', className)}
        data-slot="file-diff-panel"
        data-wrap-lines={wrapAttr}
      >
        <WindowedDiff language={highlightLanguage} lines={lines} showLineNumbers={showLineNumbers} wrap={wrap} />
      </div>
    )
  }

  // Compact tool cards are small/clamped, so they let the highlighter own the
  // rows (SyntaxDiff).
  return (
    <div className={cn(DIFF_BOX_CLASS, className)} data-slot="file-diff-panel" data-wrap-lines={wrapAttr} ref={boxRef}>
      {!highlightLanguage || !seen ? (
        <DiffBody lines={lines} wrap={wrap} />
      ) : fullText != null ? (
        <TokenizedDiffBody language={highlightLanguage} lines={lines} wrap={wrap} />
      ) : (
        <SyntaxDiff language={highlightLanguage} lines={lines} wrap={wrap} />
      )}
    </div>
  )
}
