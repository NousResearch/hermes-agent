import { getSearchQuery, replaceAll, SearchQuery, setSearchQuery } from '@codemirror/search'
import type { EditorState, Text } from '@codemirror/state'
import { EditorView } from '@codemirror/view'

import { formatMatchLabel } from '@/lib/find-in-page'

/** What the find panel holds, as the user typed it. */
export interface FindFields {
  caseSensitive: boolean
  regexp: boolean
  replace: string
  search: string
  wholeWord: boolean
}

export interface MatchCount {
  /** The scan stopped at the cap, so there are more. */
  capped: boolean
  count: number
  /** 1-based place of the selected match, 0 when the selection is not one (or lies past the cap). */
  ordinal: number
}

interface Span {
  from: number
  to: number
}

const MATCH_CAP = 10_000
const PREVIOUS_CHUNK = 10_000

export function escapeForRegExp(text: string): string {
  return text.replace(/[\\^$.*+?()[\]{}|]/g, '\\$&')
}

/** Plain text searches as an escaped expression too: the package's plain-text cursor normalizes one
 *  character at a time, about 200 ms over a 100,000-line file where the expression takes 4. */
export function toSearchQuery(fields: FindFields): SearchQuery {
  const { caseSensitive, regexp, replace, search, wholeWord } = fields

  return new SearchQuery({
    caseSensitive,
    literal: !regexp,
    regexp: true,
    replace: regexp ? replace : replace.replaceAll('$', () => '$$'),
    search: regexp ? search : escapeForRegExp(search),
    wholeWord
  })
}

const isSpan = (match: Span, span: Span) => match.from === span.from && match.to === span.to

// Both searches start on a line boundary, never mid-line: the package runs an expression with `\s` or
// `[^` over a slice of the text, and `^` would match wherever that slice begins.
function firstFrom(state: EditorState, query: SearchQuery, from: number, skip?: Span): null | Span {
  const cursor = query.getCursor(state, state.doc.lineAt(from).from)

  for (let next = cursor.next(); !next.done; next = cursor.next()) {
    if (next.value.from >= from && !(skip && isSpan(next.value, skip))) {
      return { from: next.value.from, to: next.value.to }
    }
  }

  return null
}

function lastBefore(state: EditorState, query: SearchQuery, before: number): null | Span {
  for (let size = PREVIOUS_CHUNK; ; size *= 8) {
    const start = state.doc.lineAt(Math.max(0, before - size)).from
    const cursor = query.getCursor(state, start)
    let last: null | Span = null

    for (let next = cursor.next(); !next.done && next.value.from < before; next = cursor.next()) {
      last = { from: next.value.from, to: next.value.to }
    }

    if (last || start === 0) {
      return last
    }
  }
}

function select(view: EditorView, match: Span) {
  view.dispatch({
    effects: EditorView.scrollIntoView(match.from, { y: 'nearest', yMargin: 60 }),
    selection: { anchor: match.from, head: match.to },
    userEvent: 'select.search'
  })
}

/** Select the next or previous match, wrapping around the file. An empty match (`^`, `x*`) under the
 *  caret is stepped over, so the search always moves on. */
export function stepMatch(view: EditorView, query: SearchQuery, direction: 1 | -1): void {
  if (!query.valid) {
    return
  }

  const { state } = view
  const { from, to } = state.selection.main

  const match =
    direction === 1
      ? (firstFrom(state, query, to, { from, to }) ?? firstFrom(state, query, 0))
      : (lastBefore(state, query, from) ?? lastBefore(state, query, state.doc.length + 1))

  if (match) {
    select(view, match)
  }
}

/** While typing in the find field: the match at the selection, or the next one after it. */
export function showNearestMatch(view: EditorView, query: SearchQuery): void {
  const { state } = view
  const match = query.valid && (firstFrom(state, query, state.selection.main.from) ?? firstFrom(state, query, 0))

  if (match) {
    select(view, match)
  }
}

/** Replace the selected match and go to the next one. With no match selected it only goes to one. */
export function replaceMatch(view: EditorView, fields: FindFields): void {
  const query = toSearchQuery(fields)

  if (!query.valid || view.state.readOnly) {
    return
  }

  const { from, to } = view.state.selection.main
  const length = view.state.doc.length

  // Replace all, narrowed to this one match: the package's own "replace next" searches from the
  // match on, so an expression that looks behind it would not find it again.
  const only = new SearchQuery({
    caseSensitive: query.caseSensitive,
    literal: query.literal,
    regexp: true,
    replace: query.replace,
    search: query.search,
    test: (_match, _state, start, end) => start === from && end === to,
    wholeWord: query.wholeWord
  })

  view.dispatch({ effects: setSearchQuery.of(only) })
  const replaced = replaceAll(view)
  view.dispatch({ effects: setSearchQuery.of(query) })

  if (!replaced) {
    stepMatch(view, query, 1)

    return
  }

  const end = to + view.state.doc.length - length
  const next = firstFrom(view.state, query, end) ?? firstFrom(view.state, query, 0)

  if (next) {
    select(view, next)
  } else {
    view.dispatch({ selection: { anchor: end } })
  }
}

/** Counts matches for the panel. Moving through them reuses the last scan. */
export function createMatchCounter(): (state: EditorState) => MatchCount {
  let doc: null | Text = null
  let query: null | SearchQuery = null
  let matches: Span[] = []
  let capped = false

  return state => {
    const current = getSearchQuery(state)

    if (doc !== state.doc || query !== current) {
      doc = state.doc
      query = current
      matches = []
      capped = false

      if (current.valid) {
        const cursor = current.getCursor(state)

        for (let next = cursor.next(); !next.done && !capped; next = cursor.next()) {
          capped = matches.length === MATCH_CAP

          if (!capped) {
            matches.push({ from: next.value.from, to: next.value.to })
          }
        }
      }
    }

    const { main } = state.selection

    return { capped, count: matches.length, ordinal: matches.findIndex(match => isSpan(match, main)) + 1 }
  }
}

export function matchLabel(search: string, { capped, count, ordinal }: MatchCount): string {
  if (!capped) {
    return formatMatchLabel(search, ordinal, count)
  }

  return ordinal ? `${ordinal}/${count}+` : `${count}+`
}

/** `120` or `120:8`, both counted from 1. Past the end goes to the end. Null when it is neither. */
export function parseLineTarget(doc: Text, text: string): null | number {
  const match = /^\s*(\d+)\s*(?::\s*(\d+)\s*)?$/.exec(text)

  if (!match) {
    return null
  }

  const line = doc.line(Math.min(Math.max(Number(match[1]), 1), doc.lines))

  return Math.min(line.from + Math.max(Number(match[2] ?? 1) - 1, 0), line.to)
}
