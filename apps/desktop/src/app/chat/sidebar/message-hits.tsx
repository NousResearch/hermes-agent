import { useMemo } from 'react'

import type { SessionSearchMessageHit, SessionSearchResult } from '@/hermes'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'

/** A very common word can match hundreds of rows; the panel stays a preview and
 *  the session rows below it remain the way to browse further. */
const MAX_ROWS = 40

/** FTS operators never appear in message text, so they would only produce
 *  zero-length highlights. */
const OPERATOR_TERMS = new Set(['AND', 'OR', 'NOT'])

export interface MessageHitRow {
  hit: SessionSearchMessageHit
  sessionId: string
  sessionTitle: string
}

/** Query terms to mark inside a snippet, longest first so a quoted phrase wins
 *  over its own words. Needed because only the FTS/trigram routes wrap matches
 *  in `>>>` / `<<<`; the CJK LIKE fallback returns a plain `substr` window. */
export function highlightTerms(query: string): string[] {
  const terms = new Set<string>()

  for (const raw of query.match(/"[^"]*"|\S+/g) ?? []) {
    const term = raw.replace(/"/g, '').replace(/\*+$/, '').trim()

    if (term && !OPERATOR_TERMS.has(term.toUpperCase())) {
      terms.add(term)
    }
  }

  return [...terms].sort((a, b) => b.length - a.length)
}

/** Flattens the per-session hits the search endpoint returns into one list in
 *  session-rank order, oldest hit first inside a session. Exported for tests. */
export function collectMessageHits(results: readonly SessionSearchResult[]): MessageHitRow[] {
  const rows: MessageHitRow[] = []

  for (const result of results) {
    const hits = result.hits ?? []

    if (!hits.length) {
      continue
    }

    const sessionTitle = result.title?.trim() || ''

    for (const hit of hits) {
      if (rows.length >= MAX_ROWS) {
        return rows
      }

      if (typeof hit.message_id !== 'number' || !hit.message_id) {
        continue
      }

      rows.push({ hit, sessionId: result.session_id, sessionTitle })
    }
  }

  return rows
}

/** Appends to the previous run when the styling matches, so the output stays a
 *  short list of spans instead of one node per character. */
function pushRun(runs: { marked: boolean; text: string }[], marked: boolean, text: string): void {
  if (!text) {
    return
  }

  const last = runs.at(-1)

  if (last && last.marked === marked) {
    last.text += text

    return
  }

  runs.push({ marked, text })
}

/** FTS5 wraps each match in `>>>` / `<<<` (the backend's snippet delimiters);
 *  split them into <mark> runs, then also mark the query terms themselves so
 *  routes that return a bare `substr` window (CJK LIKE fallback, tool-role
 *  scans, detached-FTS retries) highlight too. An unterminated opener (a
 *  truncated snippet) still marks the tail. */
export function snippetRuns(snippet: string, terms: readonly string[] = []): { marked: boolean; text: string }[] {
  const runs: { marked: boolean; text: string }[] = []
  const usable = terms.filter(Boolean).map(term => term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
  const termPattern = usable.length ? new RegExp(`(${usable.join('|')})`, 'gi') : null
  let marked = false

  for (const part of snippet.split(/(>>>|<<<)/)) {
    if (part === '>>>') {
      marked = true

      continue
    }

    if (part === '<<<') {
      marked = false

      continue
    }

    if (!part) {
      continue
    }

    if (marked || !termPattern) {
      pushRun(runs, marked, part)

      continue
    }

    let cursor = 0

    for (const match of part.matchAll(termPattern)) {
      const at = match.index ?? 0
      pushRun(runs, false, part.slice(cursor, at))
      pushRun(runs, true, match[0])
      cursor = at + match[0].length
    }

    pushRun(runs, false, part.slice(cursor))
  }

  return runs
}

interface SidebarMessageHitsProps {
  onJump: (row: MessageHitRow) => void
  query: string
  results: readonly SessionSearchResult[]
}

/** Message-level results under the sidebar search field: one row per matching
 *  message, click to open its session and land on that exact message. */
export function SidebarMessageHits({ onJump, query, results }: SidebarMessageHitsProps) {
  const { t } = useI18n()
  const s = t.sidebar
  const rows = useMemo(() => collectMessageHits(results), [results])
  const terms = useMemo(() => highlightTerms(query), [query])

  if (!rows.length) {
    return null
  }

  return (
    <div className="shrink-0 px-2 pb-1">
      <div className="flex items-center justify-between px-1 pb-1">
        <span className="text-[0.6875rem] font-medium tracking-wide text-(--ui-text-tertiary) uppercase">
          {s.messageHits(rows.length)}
        </span>
      </div>
      <div className="max-h-[34vh] overflow-y-auto overscroll-contain rounded-lg border border-(--ui-stroke-secondary) bg-(--ui-bg-elevated)">
        {rows.map(row => {
          const runs = snippetRuns(row.hit.snippet.replace(/\s+/g, ' ').trim(), terms)

          return (
            <button
              className={cn(
                'flex w-full flex-col gap-0.5 border-b border-(--ui-stroke-tertiary) px-2 py-1.5 text-left last:border-b-0',
                'hover:bg-(--ui-row-hover-background) focus-visible:bg-(--ui-row-hover-background) focus-visible:outline-none'
              )}
              key={`${row.sessionId}:${row.hit.message_id}`}
              onClick={() => onJump(row)}
              type="button"
            >
              <span className="line-clamp-2 wrap-anywhere text-xs text-(--ui-text-secondary)">
                {runs.map((run, index) =>
                  run.marked ? (
                    <mark
                      className="rounded-[2px] bg-(--ui-selection-background) px-px text-(--ui-text-primary) [text-decoration:none]"
                      key={index}
                    >
                      {run.text}
                    </mark>
                  ) : (
                    run.text
                  )
                )}
              </span>
              <span className="flex min-w-0 items-center gap-1 text-[0.6875rem] text-(--ui-text-quaternary)">
                <span className="shrink-0 rounded-sm bg-(--ui-bg-tertiary) px-1 py-px text-(--ui-text-tertiary)">
                  {s.hitRole(row.hit.role ?? '')}
                </span>
                {row.sessionTitle && <span className="truncate">{row.sessionTitle}</span>}
              </span>
            </button>
          )
        })}
      </div>
    </div>
  )
}