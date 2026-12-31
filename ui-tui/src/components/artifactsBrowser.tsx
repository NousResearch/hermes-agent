import { Box, type Key, Text, useInput, useStdout } from '@hermes/ink'
import { useMemo, useState } from 'react'

import { useT } from '../i18n/useT.js'
import {
  type ArtifactDoc,
  type ArtifactEntry,
  isPendingReview,
  listPlanArtifacts,
  markReviewed,
  PLANS_DIR,
  readArtifact
} from '../lib/artifacts.js'
import type { Theme } from '../theme.js'

import { OverlayHint, windowItems } from './overlayControls.js'
import { chipRowProps, clampOverlayWidth } from './overlayPrimitives.js'

const VISIBLE = 10
const MIN_WIDTH = 40
const MAX_WIDTH = 100

interface ReadPos {
  /** Heading line indexes. */
  headings: number[]
  limit: number
  page: number
  top: number
}

/** Reader keys other than ↑/↓: page, step between headings, jump to the ends. */
const READ_MOVES: readonly [(input: string, key: Key) => boolean, (pos: ReadPos) => number][] = [
  [(input, key) => key.pageDown || input === ' ', p => p.top + p.page],
  [(_input, key) => key.pageUp, p => p.top - p.page],
  [input => input === ']', p => p.headings.find(l => l > p.top) ?? p.top],
  [input => input === '[', p => p.headings.findLast(l => l < p.top) ?? 0],
  [input => input === 'g', () => 0],
  [input => input === 'G', p => p.limit]
]

type View = { kind: 'list' } | { doc: ArtifactDoc; entry: ArtifactEntry; idx: number; kind: 'outline' } | Reader

interface Reader {
  doc: ArtifactDoc
  entry: ArtifactEntry
  /** Outline row to return to on Esc. */
  idx: number
  kind: 'read'
  top: number
}

/**
 * Keyboard browser for the plans `/plan` saves in this workspace: pick a plan, jump through its
 * heading outline, read from any heading. Read-only and text-only (no inline graphics), and it
 * never touches the composer, so the draft you had is still there when it closes.
 */
export function ArtifactsBrowser({ cwd, maxWidth, onClose, t }: ArtifactsBrowserProps) {
  const T = useT()
  const A = T.pickers.artifacts
  const C = T.pickers.common
  const { stdout } = useStdout()
  const width = clampOverlayWidth(Math.max(MIN_WIDTH, Math.min(MAX_WIDTH, (stdout?.columns ?? 80) - 6)), maxWidth)
  const page = Math.max(5, Math.min(20, (stdout?.rows ?? 24) - 12))

  const [entries, setEntries] = useState<ArtifactEntry[]>(() => (cwd ? listPlanArtifacts(cwd) : []))
  const [sel, setSel] = useState(0)
  const [err, setErr] = useState('')
  const [view, setView] = useState<View>({ kind: 'list' })

  const open = (entry: ArtifactEntry) => {
    const read = readArtifact(entry.path, A.diagramAsText)

    if (!read.ok) {
      setErr(read.reason === 'missing' ? A.missing(entry.name) : A.unreadable(entry.name))
      setEntries(cwd ? listPlanArtifacts(cwd) : [])
      setSel(0)

      return
    }

    setErr('')
    markReviewed(entry)
    setView(
      read.doc.headings.length
        ? { doc: read.doc, entry, idx: 0, kind: 'outline' }
        : { doc: read.doc, entry, idx: 0, kind: 'read', top: 0 }
    )
  }

  // Scroll stops at the last full page, or lower so the last heading can still sit at the top.
  const maxTop = (doc: ArtifactDoc) => Math.max(0, doc.lines.length - page, doc.headings.at(-1)?.line ?? 0)

  const onListKey = (key: Key, step: number) => {
    if (key.escape) {
      return onClose()
    }

    if (step) {
      return setSel(i => Math.max(0, Math.min(entries.length - 1, i + step)))
    }

    const entry = entries[sel]

    return key.return && entry ? open(entry) : undefined
  }

  const onOutlineKey = (outline: Extract<View, { kind: 'outline' }>, key: Key, step: number) => {
    if (key.escape) {
      return setView({ kind: 'list' })
    }

    if (step) {
      return setView({ ...outline, idx: Math.max(0, Math.min(outline.doc.headings.length - 1, outline.idx + step)) })
    }

    const heading = outline.doc.headings[outline.idx]

    return key.return && heading ? setView({ ...outline, kind: 'read', top: heading.line }) : undefined
  }

  const onReadKey = (reader: Reader, input: string, key: Key, step: number) => {
    if (key.escape) {
      return setView(reader.doc.headings.length ? { ...reader, kind: 'outline' } : { kind: 'list' })
    }

    const limit = maxTop(reader.doc)
    const move = step ? () => reader.top + step : READ_MOVES.find(([match]) => match(input, key))?.[1]
    const next = move?.({ headings: reader.doc.headings.map(h => h.line), limit, page, top: reader.top })

    if (next !== undefined) {
      setView({ ...reader, top: Math.max(0, Math.min(limit, next)) })
    }
  }

  useInput((input, key) => {
    if (input === 'q' && !key.ctrl && !key.meta) {
      return onClose()
    }

    const step = key.upArrow || input === 'k' ? -1 : key.downArrow || input === 'j' ? 1 : 0

    if (view.kind === 'list') {
      return onListKey(key, step)
    }

    return view.kind === 'outline' ? onOutlineKey(view, key, step) : onReadKey(view, input, key, step)
  })

  const header = (title: string, sub: string) => (
    <>
      <Text bold color={t.color.accent} wrap="truncate-end">
        {title}
      </Text>
      <Text color={t.color.muted} wrap="truncate-end">
        {sub}
      </Text>
    </>
  )

  const listRows = useMemo(() => windowItems(entries, sel, VISIBLE), [entries, sel])

  if (view.kind === 'list') {
    const pending = entries.filter(e => isPendingReview(e)).length

    return (
      <Box flexDirection="column" width={width}>
        {header(
          A.title,
          `${PLANS_DIR}/ · ${(entries.length === 1 ? A.countOne : A.countOther)(entries.length)}${pending ? ` · ${A.pendingCount(pending)}` : ''}`
        )}
        {listRows.offset > 0 && <Text color={t.color.muted}>{C.moreAbove(listRows.offset)}</Text>}
        {entries.length === 0 ? (
          <Text color={t.color.muted}>{A.empty}</Text>
        ) : (
          listRows.items.map((entry, i) => {
            const at = listRows.offset + i === sel

            return (
              <Text color={t.color.muted} {...chipRowProps(t, at)} key={entry.path} wrap="truncate-end">
                {at ? '▸ ' : '  '}
                {entry.name}
                {isPendingReview(entry) ? <Text color={t.color.accent}> {A.pendingBadge}</Text> : null}
              </Text>
            )
          })
        )}
        {listRows.offset + VISIBLE < entries.length && (
          <Text color={t.color.muted}>{C.moreBelow(entries.length - listRows.offset - VISIBLE)}</Text>
        )}
        {err ? <Text color={t.color.label}>{err}</Text> : null}
        <OverlayHint t={t}>{A.listHint}</OverlayHint>
      </Box>
    )
  }

  if (view.kind === 'outline') {
    const { items, offset } = windowItems(view.doc.headings, view.idx, page)

    return (
      <Box flexDirection="column" width={width}>
        {header(
          view.entry.name,
          (view.doc.headings.length === 1 ? A.headingsOne : A.headingsOther)(view.doc.headings.length)
        )}
        {offset > 0 && <Text color={t.color.muted}>{C.moreAbove(offset)}</Text>}
        {items.map((h, i) => {
          const at = offset + i === view.idx

          return (
            <Text color={t.color.muted} {...chipRowProps(t, at)} key={`${h.line}`} wrap="truncate-end">
              {at ? '▸ ' : '  '}
              {'  '.repeat(h.level - 1)}
              {h.title}
            </Text>
          )
        })}
        {offset + page < view.doc.headings.length && (
          <Text color={t.color.muted}>{C.moreBelow(view.doc.headings.length - offset - page)}</Text>
        )}
        <OverlayHint t={t}>{A.outlineHint}</OverlayHint>
      </Box>
    )
  }

  const { doc, top } = view
  const shown = doc.lines.slice(top, top + page)
  const current = doc.headings.findLast(h => h.line <= top)

  return (
    <Box flexDirection="column" width={width}>
      {header(view.entry.name, A.readPosition(top + 1, doc.lines.length) + (current ? ` · ${current.title}` : ''))}
      {shown.map((line, i) => (
        <Text
          color={doc.headings.some(h => h.line === top + i) ? t.color.accent : undefined}
          key={top + i}
          wrap="truncate-end"
        >
          {line || ' '}
        </Text>
      ))}
      {top + page < doc.lines.length && <Text color={t.color.muted}>{C.moreBelow(doc.lines.length - top - page)}</Text>}
      <OverlayHint t={t}>{A.readHint}</OverlayHint>
    </Box>
  )
}

interface ArtifactsBrowserProps {
  cwd: string | undefined
  maxWidth?: number
  onClose: () => void
  t: Theme
}
