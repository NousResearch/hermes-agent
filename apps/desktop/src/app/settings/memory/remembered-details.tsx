import { type ReactNode, useMemo, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { HighlightMatches } from '@/components/ui/highlight-matches'
import { SearchField } from '@/components/ui/search-field'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { Textarea } from '@/components/ui/textarea'
import { editLearningNode, getLearningNode, getStarmapGraph } from '@/hermes'
import type { ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import type { RememberedDetailsTranslations } from '@/i18n/types_memory_layers'
import { normalize } from '@/lib/text'
import type { StarmapGraph } from '@/types/hermes'

import { ListRow, Pill } from '../primitives'

export type DetailFilter = 'all' | 'environment' | 'profile' | 'unverified'

const FILTERS: readonly DetailFilter[] = ['all', 'profile', 'environment', 'unverified']

/** Characters of an entry's body a result row shows before the match has to be pulled forward. */
export const PREVIEW_CHARS = 140

export interface RememberedDetail {
  body: string
  /** Date read from the entry itself; a file save time never counts as verified. */
  dateVerified: boolean
  /** The Journey node id, so open and edit name this entry through the existing mutation path. */
  id: string
  editable: boolean
  source: 'memory' | 'profile'
  timestamp: null | number
  title: string
}

export interface DetailMatch {
  /** The match sits past the preview a row would otherwise show. */
  beyondPreview: boolean
  detail: RememberedDetail
  snippet: string
}

/** MEMORY.md / USER.md entries from the Journey graph payload, with the same node ids the star
 *  map hands to `learning.edit` (index over every card, fingerprint for identity). */
export function rememberedDetails(graph: Pick<StarmapGraph, 'memory'>): RememberedDetail[] {
  return graph.memory.map((card, i) => ({
    body: card.body,
    dateVerified: card.dateSource === 'entry' && card.timestamp != null,
    editable: Boolean(card.fingerprint?.trim()),
    id: card.fingerprint ? `memory:${card.source}:${i}:${card.fingerprint}` : `memory:${card.source}:${i}`,
    source: card.source,
    timestamp: card.timestamp ?? null,
    title: card.title
  }))
}

export function searchTerms(query: string): string[] {
  return normalize(query).split(/\s+/).filter(Boolean)
}

function inFilter(detail: RememberedDetail, filter: DetailFilter): boolean {
  if (filter === 'profile') {
    return detail.source === 'profile'
  }

  if (filter === 'environment') {
    return detail.source === 'memory'
  }

  return filter === 'unverified' ? !detail.dateVerified : true
}

function snippetFor(body: string, terms: string[]): { beyondPreview: boolean; snippet: string } {
  const flat = body.replace(/\s+/g, ' ').trim()
  const preview = flat.length > PREVIEW_CHARS ? `${flat.slice(0, PREVIEW_CHARS).trimEnd()}…` : flat
  const lower = flat.toLowerCase()
  const hits = terms.map(term => ({ at: lower.indexOf(term), term })).filter(hit => hit.at >= 0)

  // Every term already shows in the preview (or only the title matched): keep the preview.
  if (hits.length === 0 || hits.every(hit => hit.at + hit.term.length <= PREVIEW_CHARS)) {
    return { beyondPreview: false, snippet: preview }
  }

  const first = hits.find(hit => hit.at + hit.term.length > PREVIEW_CHARS) ?? hits[0]
  const start = Math.max(0, first.at - 48)
  const end = Math.min(flat.length, start + PREVIEW_CHARS)

  return {
    beyondPreview: true,
    snippet: `${start > 0 ? '…' : ''}${flat.slice(start, end).trim()}${end < flat.length ? '…' : ''}`
  }
}

/** Entries matching every search term anywhere in the title or the FULL body (not just the
 *  preview a row shows), within the chosen filter. */
export function matchDetails(details: RememberedDetail[], query: string, filter: DetailFilter): DetailMatch[] {
  const terms = searchTerms(query)

  return details.flatMap(detail => {
    if (!inFilter(detail, filter)) {
      return []
    }

    const haystack = `${detail.title}\n${detail.body}`.toLowerCase()

    if (!terms.every(term => haystack.includes(term))) {
      return []
    }

    return [{ detail, ...snippetFor(detail.body, terms) }]
  })
}

export function filterCounts(details: RememberedDetail[]): Record<DetailFilter, number> {
  return {
    all: details.length,
    environment: details.filter(d => inFilter(d, 'environment')).length,
    profile: details.filter(d => inFilter(d, 'profile')).length,
    unverified: details.filter(d => inFilter(d, 'unverified')).length
  }
}

function formatDate(timestamp: null | number): null | string {
  return timestamp == null ? null : new Date(timestamp * 1000).toLocaleDateString()
}

function DetailMeta({ d, detail }: { d: RememberedDetailsTranslations; detail: RememberedDetail }) {
  const date = formatDate(detail.timestamp)

  return (
    <span className="flex flex-wrap items-center gap-1.5 text-[0.6875rem] text-(--ui-text-tertiary)">
      <Pill tone={detail.source === 'profile' ? 'success' : 'muted'}>{d.sourceLabel[detail.source]}</Pill>
      <span>{date ? d.savedOn(date) : d.dateUnknown}</span>
      {detail.dateVerified ? null : (
        <Pill title={d.dateUnverifiedDesc} tone="warn">
          {d.dateUnverified}
        </Pill>
      )}
    </span>
  )
}

type Load = { kind: 'failed' } | { kind: 'loading' } | { details: RememberedDetail[]; kind: 'ready' }

type Entry =
  | { content: string; draft: null | string; error: null | string; id: string; kind: 'ready'; saving: boolean }
  | { error: string; id: string; kind: 'failed' }
  | { id: string; kind: 'loading' }

interface RememberedDetailsProps {
  profile?: ProfileScope
}

/** The Memory Layers shortcut row plus its search dialog. Mount it keyed by its pinned
 *  (connection, profile) scope: a profile or machine switch remounts it, which clears the search,
 *  filter, open entry and edit draft; the old instance is gone, so a response the old scope's
 *  requests deliver afterwards lands nowhere. */
export function RememberedDetails({ profile }: RememberedDetailsProps) {
  const { t } = useI18n()
  const d = t.settings.memoryLayers.details
  const [open, setOpen] = useState(false)
  const [load, setLoad] = useState<Load>({ kind: 'loading' })
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState<DetailFilter>('all')
  const [entry, setEntry] = useState<Entry | null>(null)
  const [count, setCount] = useState<null | number>(null)
  // Separate guards for the list and the open entry: a newer call of the same kind (or closing the
  // dialog; Back for the entry) supersedes it. A profile/machine switch remounts this component,
  // so the old instance's setters reach nothing.
  const listSeq = useRef(0)
  const entrySeq = useRef(0)

  const guard = (seq: { current: number }) => {
    const mine = ++seq.current

    return () => mine === seq.current
  }

  const reload = () => {
    const current = guard(listSeq)
    setLoad({ kind: 'loading' })

    getStarmapGraph(profile, { fullMemory: true })
      .then(graph => {
        if (current()) {
          const details = rememberedDetails(graph)
          setLoad({ details, kind: 'ready' })
          setCount(details.length)
        }
      })
      .catch(() => {
        if (current()) {
          setLoad({ kind: 'failed' })
        }
      })
  }

  const openEntry = (detail: RememberedDetail) => {
    const current = guard(entrySeq)
    if (!detail.editable) {
      // Older graphs only identify rows by position; a reorder could open or edit another row.
      setEntry({ content: detail.body, draft: null, error: null, id: detail.id, kind: 'ready', saving: false })
      return
    }
    setEntry({ id: detail.id, kind: 'loading' })

    getLearningNode(detail.id, profile)
      .then(node => {
        if (current()) {
          setEntry({ content: node.content, draft: null, error: null, id: detail.id, kind: 'ready', saving: false })
        }
      })
      .catch(err => {
        if (current()) {
          setEntry({ error: err instanceof Error ? err.message : String(err), id: detail.id, kind: 'failed' })
        }
      })
  }

  const save = (id: string, content: string) => {
    const current = guard(entrySeq)
    setEntry(prev => (prev?.kind === 'ready' ? { ...prev, error: null, saving: true } : prev))

    editLearningNode(id, content, profile)
      .then(res => {
        if (!res.ok) {
          throw new Error(res.message)
        }

        // The edit re-fingerprints the entry, so its old id is spent: back to the refreshed list.
        // The list refreshes even after Back or close, or it would keep offering the spent id
        // (after a switch the remounted copy is gone, so that read lands nowhere).
        if (current()) {
          setEntry(null)
        }

        reload()
      })
      .catch(err => {
        if (current()) {
          const error = err instanceof Error ? err.message : String(err)
          setEntry(prev => (prev?.kind === 'ready' ? { ...prev, error, saving: false } : prev))
        }
      })
  }

  const openDialog = () => {
    setOpen(true)
    reload()
  }

  const closeDialog = () => {
    if (entry?.kind === 'ready' && entry.saving) {
      return
    }
    // A late response for a closed dialog must not reopen an entry in it.
    listSeq.current += 1
    entrySeq.current += 1
    setOpen(false)
    setEntry(null)
  }

  const details = load.kind === 'ready' ? load.details : []
  const selected = entry ? details.find(row => row.id === entry.id) : undefined

  return (
    <>
      <ListRow
        action={
          <Button onClick={openDialog} size="xs" type="button" variant="textStrong">
            {d.open}
          </Button>
        }
        description={count == null ? d.descEmpty : d.desc(count)}
        title={d.title}
      />
      <Dialog onOpenChange={value => (value ? undefined : closeDialog())} open={open}>
        <DialogContent className="max-w-2xl" data-testid="remembered-details">
          <DialogHeader>
            <DialogTitle>{d.dialogTitle}</DialogTitle>
            <DialogDescription>{d.dialogDesc}</DialogDescription>
          </DialogHeader>
          {entry && selected ? (
            <EntryView
              d={d}
              detail={selected}
              entry={entry}
              onBack={() => {
                entrySeq.current += 1
                setEntry(null)
              }}
              onDraft={draft => setEntry(prev => (prev?.kind === 'ready' ? { ...prev, draft } : prev))}
              onSave={save}
            />
          ) : (
            <ListView
              counts={filterCounts(details)}
              d={d}
              filter={filter}
              load={load}
              onFilter={setFilter}
              onOpen={openEntry}
              onQuery={setQuery}
              onRetry={reload}
              query={query}
            />
          )}
        </DialogContent>
      </Dialog>
    </>
  )
}

interface ListViewProps {
  counts: Record<DetailFilter, number>
  d: RememberedDetailsTranslations
  filter: DetailFilter
  load: Load
  onFilter: (filter: DetailFilter) => void
  onOpen: (detail: RememberedDetail) => void
  onQuery: (query: string) => void
  onRetry: () => void
  query: string
}

function ListView({ counts, d, filter, load, onFilter, onOpen, onQuery, onRetry, query }: ListViewProps) {
  const matches = useMemo(
    () => (load.kind === 'ready' ? matchDetails(load.details, query, filter) : []),
    [load, query, filter]
  )

  const terms = searchTerms(query)

  let body: ReactNode

  if (load.kind === 'loading') {
    body = <Notice>{d.loading}</Notice>
  } else if (load.kind === 'failed') {
    body = (
      <Notice>
        {d.loadFailed}{' '}
        <Button onClick={onRetry} size="inline" type="button" variant="textStrong">
          {d.retry}
        </Button>
      </Notice>
    )
  } else if (load.details.length === 0) {
    body = <Notice>{d.empty}</Notice>
  } else if (matches.length === 0) {
    body = (
      <Notice>
        {d.noMatches}{' '}
        <Button
          onClick={() => {
            onQuery('')
            onFilter('all')
          }}
          size="inline"
          type="button"
          variant="textStrong"
        >
          {d.clearSearch}
        </Button>
      </Notice>
    )
  } else {
    body = (
      <ul className="grid gap-1" data-testid="remembered-details-results">
        {matches.map(({ beyondPreview, detail, snippet }) => (
          <li key={detail.id}>
            <button
              className="grid w-full gap-1 rounded-[4px] px-2 py-1.5 text-left hover:bg-(--chrome-action-hover) focus-visible:bg-(--chrome-action-hover) focus-visible:outline-hidden"
              data-entry-id={detail.id}
              onClick={() => onOpen(detail)}
              type="button"
            >
              <span className="truncate text-[length:var(--conversation-text-font-size)] font-medium">
                <HighlightMatches query={terms} text={detail.title} />
              </span>
              <span className="line-clamp-2 text-xs text-(--ui-text-secondary)">
                {beyondPreview ? <span className="mr-1 text-(--ui-text-tertiary)">{d.matchFurther}</span> : null}
                <HighlightMatches query={terms} text={snippet} />
              </span>
              <DetailMeta d={d} detail={detail} />
            </button>
          </li>
        ))}
      </ul>
    )
  }

  return (
    <div className="grid min-h-0 gap-3">
      <SearchField
        aria-label={d.searchPlaceholder}
        escapeClears
        onChange={onQuery}
        onClear={() => onQuery('')}
        placeholder={d.searchPlaceholder}
        value={query}
        variant="box"
      />
      <SegmentedControl
        onChange={onFilter}
        options={FILTERS.map(id => ({ id, label: `${d.filters[id]} ${counts[id]}` }))}
        sizing="content"
        value={filter}
      />
      <div className="max-h-[50vh] min-h-24 overflow-y-auto">{body}</div>
    </div>
  )
}

function Notice({ children }: { children: ReactNode }) {
  return <p className="px-2 py-6 text-center text-xs text-(--ui-text-tertiary)">{children}</p>
}

interface EntryViewProps {
  d: RememberedDetailsTranslations
  detail: RememberedDetail
  entry: Entry
  onBack: () => void
  onDraft: (draft: null | string) => void
  onSave: (id: string, content: string) => void
}

function EntryView({ d, detail, entry, onBack, onDraft, onSave }: EntryViewProps) {
  const editing = entry.kind === 'ready' && entry.draft !== null

  return (
    <div className="grid min-h-0 gap-3" data-testid="remembered-detail-entry">
      <div className="flex items-center justify-between gap-2">
        <Button
          disabled={entry.kind === 'ready' && entry.saving}
          onClick={onBack}
          size="xs"
          type="button"
          variant="ghost"
        >
          {d.back}
        </Button>
        {detail.editable && entry.kind === 'ready' && !editing ? (
          <Button onClick={() => onDraft(entry.content)} size="xs" type="button" variant="secondary">
            {d.edit}
          </Button>
        ) : null}
      </div>
      <div className="grid gap-1">
        <h3 className="text-sm font-medium break-words">{detail.title}</h3>
        <DetailMeta d={d} detail={detail} />
        {detail.dateVerified ? null : <p className="text-xs text-(--ui-text-tertiary)">{d.dateUnverifiedDesc}</p>}
      </div>
      {entry.kind === 'loading' ? <Notice>{d.loadingEntry}</Notice> : null}
      {entry.kind === 'failed' ? (
        <>
          <p className="text-xs text-destructive">{d.entryFailed}</p>
          <EntryText text={detail.body} />
        </>
      ) : null}
      {entry.kind === 'ready' && !editing ? <EntryText text={entry.content} /> : null}
      {entry.kind === 'ready' && editing ? (
        <div className="grid gap-2">
          <Textarea
            aria-label={d.edit}
            className="min-h-48 font-mono"
            disabled={entry.saving}
            onChange={e => onDraft(e.target.value)}
            value={entry.draft ?? ''}
          />
          {entry.error ? <p className="text-xs text-destructive">{entry.error}</p> : null}
          <div className="flex justify-end gap-2">
            <Button disabled={entry.saving} onClick={() => onDraft(null)} size="sm" type="button" variant="ghost">
              {d.cancel}
            </Button>
            <Button
              disabled={entry.saving || entry.draft === entry.content}
              onClick={() => onSave(entry.id, entry.draft ?? '')}
              size="sm"
              type="button"
            >
              {entry.saving ? d.saving : d.save}
            </Button>
          </div>
        </div>
      ) : null}
    </div>
  )
}

function EntryText({ text }: { text: string }) {
  return (
    <div
      className="max-h-[45vh] overflow-y-auto rounded-[4px] bg-(--ui-bg-tertiary) p-3 text-xs leading-5 whitespace-pre-wrap break-words"
      data-testid="remembered-detail-text"
    >
      {text}
    </div>
  )
}
