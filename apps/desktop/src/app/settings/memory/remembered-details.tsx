import { type ReactNode, useEffect, useMemo, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { HighlightMatches } from '@/components/ui/highlight-matches'
import { SearchField } from '@/components/ui/search-field'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { Textarea } from '@/components/ui/textarea'
import { editLearningNode, getStarmapGraph } from '@/hermes'
import type { ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import type { RememberedDetailsTranslations } from '@/i18n/types_memory_layers'
import { normalize } from '@/lib/text'
import { invalidateStarmapGraphFor, resolveStarmapOwner, type StarmapOwner, starmapOwnerKey } from '@/store/starmap'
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

/** The open entry. Its text is the full body the list already loaded, so opening needs no read. */
interface Entry {
  detail: RememberedDetail
  draft: null | string
  error: null | string
  saving: boolean
}

interface RememberedDetailsProps {
  profile?: Exclude<ProfileScope, null | string | undefined>
}

function ownerOf(profile: RememberedDetailsProps['profile']): StarmapOwner {
  return resolveStarmapOwner({ connectionId: profile?.connectionId ?? null, profile: profile?.profile ?? null })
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
  // A newer list read (reopen, retry, post-save refresh) supersedes an older one. A profile/machine
  // switch remounts this component, so the old instance's setters reach nothing.
  const listSeq = useRef(0)
  // The backend this instance reads and edits, resolved once at mount: an initially untagged pin
  // names the machine untagged requests reached then, not whichever one a later switch picks.
  const owner = useRef<null | StarmapOwner>(null)
  owner.current ??= ownerOf(profile)
  const mounted = useRef(true)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- lifecycle guard drops a post-save reload after unmount; it does not mirror an atom
  useEffect(() => {
    mounted.current = true

    return () => {
      mounted.current = false
    }
  }, [])

  const reload = () => {
    const mine = ++listSeq.current
    setLoad({ kind: 'loading' })

    getStarmapGraph(profile, { fullMemory: true })
      .then(graph => {
        if (mine === listSeq.current) {
          const details = rememberedDetails(graph)
          setLoad({ details, kind: 'ready' })
          setCount(details.length)
        }
      })
      .catch(() => {
        if (mine === listSeq.current) {
          setLoad({ kind: 'failed' })
        }
      })
  }

  const save = (detail: RememberedDetail, content: string) => {
    setEntry(prev => (prev ? { ...prev, error: null, saving: true } : prev))

    // Back and close stay disabled while a save is in flight, so the open entry is still this one
    // when it settles (or the component remounted and these setters reach nothing).
    editLearningNode(detail.id, content, profile)
      .then(res => {
        if (!res.ok) {
          throw new Error(res.message)
        }

        const editedOwner = owner.current ?? ownerOf(profile)
        // The Journey caches this owner's graph: drop it (and refresh an open Star Map) so it
        // stops showing the pre-edit text. A no-op when the cache belongs to another owner.
        invalidateStarmapGraphFor(editedOwner)

        // Unmounted, or the pin's machine moved before the remount landed: the list is the old
        // scope's, and an ambient read now would ask the new machine with the old profile.
        if (!mounted.current || starmapOwnerKey(ownerOf(profile)) !== starmapOwnerKey(editedOwner)) {
          return
        }

        // The edit re-fingerprints the entry, so its old id is spent: back to the refreshed list.
        setEntry(null)
        reload()
      })
      .catch(err => {
        const error = err instanceof Error ? err.message : String(err)
        setEntry(prev => (prev ? { ...prev, error, saving: false } : prev))
      })
  }

  const openDialog = () => {
    setOpen(true)
    reload()
  }

  const closeDialog = () => {
    if (entry?.saving) {
      return
    }

    setOpen(false)
    setEntry(null)
  }

  const details = load.kind === 'ready' ? load.details : []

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
          {entry ? (
            <EntryView
              d={d}
              entry={entry}
              onBack={() => setEntry(null)}
              onDraft={draft => setEntry(prev => (prev ? { ...prev, draft } : prev))}
              onSave={save}
            />
          ) : (
            <ListView
              counts={filterCounts(details)}
              d={d}
              filter={filter}
              load={load}
              onFilter={setFilter}
              onOpen={detail => setEntry({ detail, draft: null, error: null, saving: false })}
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
  entry: Entry
  onBack: () => void
  onDraft: (draft: null | string) => void
  onSave: (detail: RememberedDetail, content: string) => void
}

function EntryView({ d, entry, onBack, onDraft, onSave }: EntryViewProps) {
  const { detail, draft, error, saving } = entry

  return (
    <div className="grid min-h-0 gap-3" data-testid="remembered-detail-entry">
      <div className="flex items-center justify-between gap-2">
        <Button disabled={saving} onClick={onBack} size="xs" type="button" variant="ghost">
          {d.back}
        </Button>
        {/* Legacy rows carry no fingerprint, so an edit could land on whichever row now sits at that index. */}
        {detail.editable && draft === null ? (
          <Button onClick={() => onDraft(detail.body)} size="xs" type="button" variant="secondary">
            {d.edit}
          </Button>
        ) : null}
      </div>
      <div className="grid gap-1">
        <h3 className="text-sm font-medium break-words">{detail.title}</h3>
        <DetailMeta d={d} detail={detail} />
        {detail.dateVerified ? null : <p className="text-xs text-(--ui-text-tertiary)">{d.dateUnverifiedDesc}</p>}
      </div>
      {draft === null ? (
        <EntryText text={detail.body} />
      ) : (
        <div className="grid gap-2">
          <Textarea
            aria-label={d.edit}
            className="min-h-48 font-mono"
            disabled={saving}
            onChange={e => onDraft(e.target.value)}
            value={draft}
          />
          {error ? <p className="text-xs text-destructive">{error}</p> : null}
          <div className="flex justify-end gap-2">
            <Button disabled={saving} onClick={() => onDraft(null)} size="sm" type="button" variant="ghost">
              {d.cancel}
            </Button>
            <Button
              disabled={saving || draft === detail.body}
              onClick={() => onSave(detail, draft)}
              size="sm"
              type="button"
            >
              {saving ? d.saving : d.save}
            </Button>
          </div>
        </div>
      )}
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
