// The page reads behind a cited report: which of the chat's own `web_extract`
// calls named each listed source, and what that page's own result entry says.
// Only the outcome, when it ran and whether the source's listed quote is in
// the text the chat received leave this module; arguments beyond the address,
// page text, reasoning and every other tool never do.
//
// A read of the same address in this chat is not proof the report used it,
// so the reader shows it as "read in this chat"; only a listed quote found in
// that read's own text ties the quote to the read.

import type { ChatMessage } from '@/lib/chat-messages/types'
import type { CitationSource } from '@/lib/citation-sources'

/** `ok`: the page's own result entry has text. `failed`: the call or that
 *  entry carries an error. `pending`: no result yet. `unknown`: the stored
 *  result isn't readable here (a truncated preview), so no outcome is claimed. */
export type RetrievalStatus = 'failed' | 'ok' | 'pending' | 'unknown'

export interface Retrieval {
  /** Unix seconds the call started, when the transcript recorded it. */
  at?: number
  /** The source's listed quote appears in the text this read returned. */
  quoteFound?: boolean
  status: RetrievalStatus
}

const READ_TOOL = 'web_extract'

function parsed(value: unknown): unknown {
  if (typeof value !== 'string') {
    return value
  }

  try {
    return JSON.parse(value)
  } catch {
    return undefined
  }
}

function record(value: unknown): Record<string, unknown> | null {
  return value && typeof value === 'object' && !Array.isArray(value) ? (value as Record<string, unknown>) : null
}

/** One address per page: scheme, `www.`, fragment and a trailing slash don't
 *  make a different page; the host's port does. */
export function pageKey(raw: unknown): null | string {
  if (typeof raw !== 'string') {
    return null
  }

  try {
    const url = new URL(raw.trim())

    if (url.protocol !== 'http:' && url.protocol !== 'https:') {
      return null
    }

    return `${url.host.replace(/^www\./, '')}${url.pathname.replace(/\/+$/, '')}${url.search}`
  } catch {
    return null
  }
}

function requestedUrls(args: unknown): unknown[] {
  const fields = record(parsed(args)) ?? {}

  return Array.isArray(fields.urls) ? fields.urls : [fields.url]
}

/** The address one requested entry names: `web_extract` takes plain URLs and
 *  search-result objects carrying a string `url` (or `href`). */
function requestedAddress(entry: unknown): null | string {
  if (typeof entry === 'string') {
    return entry
  }

  // Same rule as the tool's own reader: an empty `url` falls back to `href`.
  const fields = record(entry)
  const address = fields?.url || fields?.href

  return typeof address === 'string' ? address : null
}

const squash = (text: string) => text.replace(/\s+/g, ' ').trim().toLowerCase()

interface PageOutcome {
  content?: string
  status: RetrievalStatus
}

/** The outcome of the `index`-th requested page. `web_extract` returns one
 *  entry per requested URL in request order; an entry is matched by its own
 *  address first, by position only when the counts line up AND that entry
 *  names no address of its own. An entry naming another page (a redirect, a
 *  reordered batch) is never attributed: the outcome stays `unknown`. */
function pageOutcome(part: ToolCallPart, url: string, index: number, total: number): PageOutcome {
  if (part.isError) {
    return { status: 'failed' }
  }

  if (part.result === undefined) {
    return { status: 'pending' }
  }

  const body = record(parsed(part.result))

  if (!body) {
    return { status: 'unknown' }
  }

  if (!Array.isArray(body.results)) {
    return { status: body.error || body.success === false ? 'failed' : 'unknown' }
  }

  const entries = body.results.map(record)
  const key = pageKey(url)

  const byPosition = entries.length === total ? entries[index] : null

  const entry =
    entries.find(candidate => candidate && pageKey(candidate.url) === key) ??
    (byPosition && pageKey(byPosition.url) === null ? byPosition : null)

  if (!entry) {
    return { status: 'unknown' }
  }

  const content = typeof entry.content === 'string' ? entry.content : ''

  return entry.error || !content.trim() ? { status: 'failed' } : { content, status: 'ok' }
}

interface ToolCallPart {
  args?: unknown
  isError?: boolean
  result?: unknown
  timestamp?: number
  toolName?: string
  type: string
}

type Sources = ReadonlyMap<string, CitationSource | null>

/** One read part's contribution: `[source id, retrieval]` in request order. */
type PartReads = readonly (readonly [string, Retrieval])[]

/** A part's reads, valid while the fields they were derived from are the same
 *  values. Only the small outcome is kept, never the page text. */
interface CachedPartReads {
  args: unknown
  isError: unknown
  reads: PartReads
  result: unknown
  timestamp: unknown
}

interface SourcesReads {
  byPage: Map<string, CitationSource[]>
  parts: WeakMap<ToolCallPart, CachedPartReads>
}

// Every streaming update hands the reader a new messages array, but settled
// parts keep their identity and values, so each page's text is normalized and
// searched once per sources map rather than on every update. Keyed weakly by
// the sources map and the part, so a closed report or a dropped transcript
// frees its entries.
const readsCache = new WeakMap<Sources, SourcesReads>()

function sourcesReads(sources: Sources): SourcesReads {
  let cached = readsCache.get(sources)

  if (!cached) {
    const byPage = new Map<string, CitationSource[]>()

    for (const source of sources.values()) {
      const key = source && pageKey(source.url)

      if (key) {
        byPage.set(key, [...(byPage.get(key) ?? []), source])
      }
    }

    cached = { byPage, parts: new WeakMap() }
    readsCache.set(sources, cached)
  }

  return cached
}

function partReads(part: ToolCallPart, byPage: Map<string, CitationSource[]>): PartReads {
  const reads: (readonly [string, Retrieval])[] = []
  const urls = requestedUrls(part.args)

  urls.forEach((entry, index) => {
    const url = requestedAddress(entry)
    const listed = url && byPage.get(pageKey(url) ?? '')

    if (!listed) {
      return
    }

    const outcome = pageOutcome(part, url, index, urls.length)
    const text = outcome.content && squash(outcome.content)

    for (const source of listed) {
      const quote = squash(source.excerpt?.replace(/…$/, '') ?? '')
      // A quote with no words (`"…"`) is in every page: it proves nothing.
      const quoteFound = Boolean(text && /[\p{L}\p{N}]/u.test(quote) && text.includes(quote))

      reads.push([source.id, { at: part.timestamp, status: outcome.status, ...(quoteFound && { quoteFound }) }])
    }
  })

  return reads
}

/** The reads this chat made of each listed source, keyed by source id, in
 *  transcript order. A source with no entry was never read in this chat.
 *  `sources` must not be changed after the call: its outcomes are cached. */
export function retrievalsBySource(messages: readonly ChatMessage[], sources: Sources): Map<string, Retrieval[]> {
  const { byPage, parts } = sourcesReads(sources)
  const found = new Map<string, Retrieval[]>()

  for (const message of messages) {
    for (const part of message.parts as ToolCallPart[]) {
      if (part.type !== 'tool-call' || part.toolName !== READ_TOOL) {
        continue
      }

      let cached = parts.get(part)

      // A part edited in place (a late result, an error, a retry) is read again.
      if (
        !cached ||
        cached.args !== part.args ||
        cached.result !== part.result ||
        cached.isError !== part.isError ||
        cached.timestamp !== part.timestamp
      ) {
        cached = {
          args: part.args,
          isError: part.isError,
          reads: partReads(part, byPage),
          result: part.result,
          timestamp: part.timestamp
        }
        parts.set(part, cached)
      }

      for (const [id, retrieval] of cached.reads) {
        found.set(id, [...(found.get(id) ?? []), retrieval])
      }
    }
  }

  return found
}
