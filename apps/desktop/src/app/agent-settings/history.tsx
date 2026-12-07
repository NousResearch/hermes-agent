import './history.css'

import { type InfiniteData, keepPreviousData, useInfiniteQuery, useQuery, useQueryClient } from '@tanstack/react-query'
import { Fragment, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router'

import { $apiRequestScope } from '@/api/client'
import { useDebounced } from '@/app/hooks/use-debounced'
import { ActionsMenu, renderActionItem } from '@/components/ui/actions-menu'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { Codicon } from '@/components/ui/codicon'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { SearchField } from '@/components/ui/search-field'
import { Skeleton } from '@/components/ui/skeleton'
import { useI18n } from '@/i18n'
import { sessionTitle } from '@/lib/chat-runtime'
import { Pin } from '@/lib/icons'
import { $activeConnectionId } from '@/store/connections'
import type { PaginatedSessions, SessionInfo } from '@/types/hermes'

import { openSession } from '../open-session'
import { PageCard, PageSection } from '../redesign/page-section'

import { agentSettingsKey, type AgentSettingsOwner } from './data'
import { type HistoryCopy, useHistoryCopy } from './history-copy'
import {
  type CleanupCriteria,
  DEFAULT_HISTORY_FILTERS,
  getHistoryPage,
  getHistoryRunning,
  type HistoryDeleteOutcome,
  type HistoryFilters,
  historyLastActive,
  historyRows,
  historyRunning,
  matchesHistory,
  mutateHistorySession,
  nextHistoryOffset
} from './history-data'
import {
  HistoryCleanupDialog,
  HistoryDeleteDialog,
  HistoryError,
  HistoryPreview,
  HistoryRename,
  useHistorySourceName
} from './history-dialogs'

export interface AgentHistoryProps {
  owner: AgentSettingsOwner
  onClose: () => void
}

/** Redesign-only caller supplies the exact owner; remounting discards selections and confirmations. */
export function AgentHistory(props: AgentHistoryProps) {
  const c = useHistoryCopy()

  if (!props.owner.connectionId) {
    return <HistoryError error={c.unknown} />
  }

  return <AgentHistoryContent key={JSON.stringify(agentSettingsKey(props.owner))} {...props} />
}

// health: allow CC -- HADESK-380: one chips page owns its queries, the Select mode, and the four dialogs; rows and dialogs are separate components
function AgentHistoryContent({ owner, onClose }: AgentHistoryProps) {
  const c = useHistoryCopy()
  const navigate = useNavigate()
  const client = useQueryClient()
  const mounted = useRef(true)
  const [filters, setFilters] = useState<HistoryFilters>(DEFAULT_HISTORY_FILTERS)
  const [search, setSearch] = useState('')
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const [selecting, setSelecting] = useState(false)
  const [preview, setPreview] = useState<SessionInfo | null>(null)
  const [rename, setRename] = useState<SessionInfo | null>(null)
  const [deleting, setDeleting] = useState<SessionInfo[] | null>(null)
  const [cleanup, setCleanup] = useState<Partial<CleanupCriteria> | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<unknown>(null)
  const [outcome, setOutcome] = useState<HistoryDeleteOutcome | null>(null)
  const [deletedBanner, setDeletedBanner] = useState<null | number>(null)
  const cleanupDelete = useRef(false)
  const rowsRef = useRef<HTMLDivElement | null>(null)

  useLayoutEffect(() => {
    mounted.current = true

    return () => {
      mounted.current = false
    }
  }, [])

  const current = useCallback(
    () =>
      mounted.current &&
      ($apiRequestScope.get().connectionId ?? $activeConnectionId.get() ?? 'local') === owner.connectionId,
    [owner.connectionId]
  )

  const historyKey = [...agentSettingsKey(owner), 'history']

  // The server matches the search (#165272); typing narrows the loaded rows at once, and the
  // settled term asks for its matches, keeping the last answer on screen meanwhile.
  const searched = useDebounced(search.trim(), 250)

  const recent = useInfiniteQuery({
    queryKey: [...historyKey, filters.source, filters.archived, searched],
    initialPageParam: 0,
    queryFn: ({ pageParam }) => getHistoryPage(owner, filters, pageParam, { search: searched }),
    getNextPageParam: nextHistoryOffset,
    placeholderData: keepPreviousData
  })

  const running = useQuery({
    queryKey: [...agentSettingsKey(owner), 'history-running'],
    queryFn: () => getHistoryRunning(owner),
    refetchInterval: 10_000
  })

  const rows = useMemo(
    () =>
      historyRows(recent.data?.pages ?? [])
        .filter(row => matchesHistory(row, filters, search))
        .sort((a, b) => Number(Boolean(b.pinned)) - Number(Boolean(a.pinned)) || b.last_active - a.last_active),
    [recent.data, filters, search]
  )

  const selectedRows = rows.filter(row => selected.has(row.id))
  const { hasNextPage, isFetching, isError, fetchNextPage, isPlaceholderData } = recent
  // A server that predates server-side search answers every row; only then does a search walk the pages.
  const unsearched = Boolean(searched) && recent.data !== undefined && recent.data.pages[0]?.search === undefined

  useEffect(() => {
    if (unsearched && hasNextPage && !isFetching && !isError && !isPlaceholderData && !busy) {
      void fetchNextPage()
    }
  }, [unsearched, hasNextPage, isFetching, isError, isPlaceholderData, fetchNextPage, busy, recent.data?.pages.length])

  // Enter Select puts focus on the first checkbox; Esc leaves the mode entirely.
  useEffect(() => {
    if (!selecting) {
      return
    }

    rowsRef.current?.querySelector<HTMLElement>('[data-slot="checkbox"]')?.focus()
  }, [selecting])

  useEffect(() => {
    if (!selecting) {
      return
    }

    const onKey = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') {
        return
      }

      // The app closes the whole Agent page on Escape; while picking chats, Esc only leaves Select.
      event.preventDefault()
      event.stopPropagation()
      event.stopImmediatePropagation()
      setSelecting(false)
      setSelected(new Set())
    }

    window.addEventListener('keydown', onKey, true)

    return () => window.removeEventListener('keydown', onKey, true)
  }, [selecting])

  function changeFilters(next: HistoryFilters) {
    setFilters(next)
    setSelected(new Set())
    setDeletedBanner(null)
  }

  function open(row: SessionInfo) {
    if (!current()) {
      return
    }

    setDeletedBanner(null)
    onClose()
    openSession(row.id, navigate, 'in-place', {
      ownerRoute: { connectionId: owner.connectionId!, profile: owner.profile },
      workspaceMode: 'sessions'
    })
  }

  async function mutate(selection: SessionInfo | SessionInfo[], patch: Partial<SessionInfo>) {
    if (busy || !current()) {
      return
    }

    setBusy(true)
    setError(null)
    setDeletedBanner(null)
    await client.cancelQueries({ queryKey: historyKey })

    if (!current()) {
      return
    }

    const targets = Array.isArray(selection) ? selection : [selection]
    const ids = new Set(targets.map(row => row.id))
    const saved = new Set<string>()
    const before = client.getQueriesData<InfiniteData<PaginatedSessions>>({ queryKey: historyKey })
    client.setQueriesData<InfiniteData<PaginatedSessions>>(
      { queryKey: historyKey },
      data =>
        data && {
          ...data,
          pages: data.pages.map(page => ({
            ...page,
            sessions: page.sessions.map(item => (ids.has(item.id) ? { ...item, ...patch } : item))
          }))
        }
    )

    try {
      for (const row of targets) {
        const result = await mutateHistorySession(owner, row.id, 'PATCH', patch, current, c.upgrade)

        if (!result.ok) {
          throw new Error(c.errorHint)
        }

        saved.add(row.id)
      }
    } catch (err) {
      for (const [key, data] of before) {
        client.setQueryData(
          key,
          data && {
            ...data,
            pages: data.pages.map(page => ({
              ...page,
              sessions: page.sessions.map(item => (saved.has(item.id) ? { ...item, ...patch } : item))
            }))
          }
        )
      }

      throw err
    } finally {
      if (current()) {
        setBusy(false)
        void client.invalidateQueries({ queryKey: historyKey })
        void client.invalidateQueries({ queryKey: [...agentSettingsKey(owner), 'recent'] })
      }
    }
  }

  function deleted(result: HistoryDeleteOutcome) {
    if (!current()) {
      return
    }

    const cleaned = cleanupDelete.current && result.deleted.length > 0
    cleanupDelete.current = false
    setOutcome(cleaned ? null : result)
    setDeletedBanner(cleaned ? result.deleted.length : null)
    setSelected(new Set())
    setSelecting(false)
    const removed = new Set(result.deleted)
    client.setQueriesData<InfiniteData<PaginatedSessions>>(
      { queryKey: historyKey },
      data =>
        data && {
          ...data,
          pages: data.pages.map(page => ({ ...page, sessions: page.sessions.filter(row => !removed.has(row.id)) }))
        }
    )
    void client.invalidateQueries({ queryKey: historyKey })
    void client.invalidateQueries({ queryKey: [...agentSettingsKey(owner), 'recent'] })
  }

  // The clean-up this line opens never deletes a pinned chat, so it never counts one.
  const empty = rows.filter(row => row.message_count === 0 && !row.pinned).length
  const toggleSelection = (row: SessionInfo) =>
    setSelected(previous => {
      const next = new Set(previous)

      if (next.has(row.id)) {
        next.delete(row.id)
      } else {
        next.add(row.id)
      }

      return next
    })

  const groups = useMemo(() => {
    const out = new Map<string, SessionInfo[]>()

    for (const row of rows) {
      const key = row.pinned ? 'pinned' : dayBucket(row.last_active)

      out.set(key, [...(out.get(key) ?? []), row])
    }

    return [...out]
  }, [rows])

  return (
    <section aria-label={c.title} className="agent-chats">
      {outcome && (
        <div
          className={`conn-banner ${
            outcome.errors.length > 0 || outcome.changed.length > 0 ? 'conn-banner-error' : 'conn-banner-success'
          } agent-chats-banner`}
          role="status"
        >
          <div className="conn-banner-text">
            <strong>
              {c.deleted}: {outcome.deleted.length}
              {outcome.changed.length ? ` · ${c.changed}: ${outcome.changed.length}` : ''}
              {outcome.errors.length ? ` · ${c.errors}: ${outcome.errors.length}` : ''}
            </strong>
          </div>
          <button className="conn-retry" onClick={() => setOutcome(null)} type="button">
            {c.dismiss}
          </button>
        </div>
      )}
      {deletedBanner !== null && (
        <div aria-live="polite" className="conn-banner conn-banner-success agent-chats-banner" role="status">
          <div className="conn-banner-text">
            <strong>{c.deletedEmpty(deletedBanner)}</strong>
          </div>
          <button className="conn-retry" onClick={() => setDeletedBanner(null)} type="button">
            {c.dismiss}
          </button>
        </div>
      )}
      {empty > 0 && (
      <p className="agent-chats-cleanup">
        <span>{c.emptyLine(empty)}</span>
        <button
          onClick={() => {
            cleanupDelete.current = true
            setCleanup({ days: 0, messages: 'empty' })
            setDeletedBanner(null)
          }}
          type="button"
        >
          {c.deleteThem}
        </button>
      </p>
      )}

      <div className="agent-chats-toolbar">
        <SearchField
          containerClassName="agent-chats-search"
          escapeClears
          loading={Boolean(search && recent.isFetching)}
          onChange={value => {
            setSearch(value)
            setSelected(new Set())
            setDeletedBanner(null)
          }}
          placeholder={c.searchChats(recent.data?.pages[0]?.total ?? rows.length)}
          value={search}
          variant="box"
        />
        <ChatFilterPopover filters={filters} onChange={changeFilters} />
        <Button
          aria-pressed={selecting}
          onClick={() => {
            setSelecting(value => !value)
            setSelected(new Set())
            setDeletedBanner(null)
          }}
          variant="secondary"
        >
          {c.select}
        </Button>
        <Button
          onClick={() => {
            cleanupDelete.current = false
            setCleanup({})
            setDeletedBanner(null)
          }}
          variant="secondary"
        >
          {c.cleanupLink}…
        </Button>
      </div>

      {selecting && (
        <div aria-label={c.selectedCount(selectedRows.length)} className="agent-chats-selection" role="toolbar">
          <span aria-live="polite">{c.selectedCount(selectedRows.length)}</span>
          <Button
            disabled={!rows.length}
            onClick={() => setSelected(selected.size === rows.length ? new Set() : new Set(rows.map(row => row.id)))}
            variant="ghost"
          >
            {c.selectAllChats}
          </Button>
          <Button
            disabled={!selectedRows.length || busy}
            onClick={() => void mutate(selectedRows, { archived: true, pinned: false }).catch(setError)}
            variant="ghost"
          >
            {c.archive}
          </Button>
          <Button
            className="agent-chats-delete"
            disabled={!selectedRows.length || busy}
            onClick={() => setDeleting(selectedRows)}
            variant="destructiveOutline"
          >
            {c.delete}…
          </Button>
          <Button
            onClick={() => {
              setSelecting(false)
              setSelected(new Set())
            }}
            variant="ghost"
          >
            {c.cancel}
          </Button>
        </div>
      )}

      {isError && <HistoryError error={recent.error} retry={() => void recent.refetch()} />}
      {running.isError && <HistoryError error={running.error} retry={() => void running.refetch()} />}
      {Boolean(error) && (
        <HistoryError
          error={error}
          retry={() => {
            setError(null)
            void recent.refetch()
          }}
        />
      )}

      <div className="agent-chats-body" ref={rowsRef}>
        {recent.isPending && <ChatSkeleton />}
        {!rows.length && !recent.isPending && !isError && <p className="agent-history-help">{c.empty}</p>}
        {groups.map(([key, groupRows]) => (
          <PageSection heading="h3" key={key} title={groupTitle(key, c)}>
            <PageCard className="agent-chats-card">
              {groupRows.map(row => (
                <ChatRow
                  busy={busy}
                  key={row.id}
                  onDelete={() => setDeleting([row])}
                  onOpen={() => open(row)}
                  onPreview={() => setPreview(row)}
                  onRename={() => setRename(row)}
                  onToggle={() => toggleSelection(row)}
                  onUpdate={patch => void mutate(row, patch).catch(setError)}
                  row={row}
                  running={running.data ?? new Set()}
                  selected={selected.has(row.id)}
                  selecting={selecting}
                />
              ))}
            </PageCard>
          </PageSection>
        ))}
        <div className="agent-chats-footer">
          {hasNextPage && (
            <Button
              disabled={isFetching || busy}
              onClick={() => void recent.fetchNextPage()}
              variant="secondary"
            >
              {isFetching ? c.loading : c.more}
            </Button>
          )}
        </div>
      </div>

      {preview && (
        <HistoryPreview
          key={preview.id}
          onArchive={() =>
            mutate(preview, { archived: !preview.archived, ...(!preview.archived ? { pinned: false } : {}) })
          }
          onClose={() => setPreview(null)}
          onDelete={() => {
            setDeleting([preview])
            setPreview(null)
          }}
          onOpen={() => open(preview)}
          owner={owner}
          row={preview}
        />
      )}
      {rename && (
        <HistoryRename onClose={() => setRename(null)} onSave={title => mutate(rename, { title })} row={rename} />
      )}
      {deleting && (
        <HistoryDeleteDialog
          current={current}
          onClose={() => setDeleting(null)}
          onDeleted={deleted}
          owner={owner}
          rows={deleting}
          running={running.data ?? new Set()}
        />
      )}
      {cleanup && (
        <HistoryCleanupDialog
          current={current}
          initial={cleanup}
          onClose={() => {
            cleanupDelete.current = false
            setCleanup(null)
          }}
          onDeleted={deleted}
          owner={owner}
        />
      )}
    </section>
  )
}

interface ChatRowProps {
  busy: boolean
  onDelete: () => void
  onOpen: () => void
  onPreview: () => void
  onRename: () => void
  onToggle: () => void
  onUpdate: (patch: Partial<SessionInfo>) => void
  row: SessionInfo
  running: Set<string>
  selected: boolean
  selecting: boolean
}

function ChatRow({
  busy,
  onDelete,
  onOpen,
  onPreview,
  onRename,
  onToggle,
  onUpdate,
  row,
  running,
  selected,
  selecting
}: ChatRowProps) {
  const c = useHistoryCopy()
  const source = useHistorySourceName()
  const { locale } = useI18n()
  const unread = row.unread && (row.source === 'cron' || row.scheduler_owned)
  const { label, absolute } = historyLastActive(row.last_active, locale)

  return (
    <div className="agent-chat-row portal-row-bleed-hover" data-selected={selected ? '' : undefined} data-unread={unread ? '' : undefined}>
      {selecting && (
        <span className="agent-chat-check">
          <Checkbox
            aria-label={`${c.selected}: ${sessionTitle(row)}`}
            checked={selected}
            disabled={busy}
            onCheckedChange={onToggle}
          />
        </span>
      )}
      <button className="agent-chat-main" onClick={() => (selecting ? onToggle() : onOpen())} type="button">
        <span className="agent-chat-title-line">
          {unread && <span aria-hidden className="agent-chat-unread-dot" />}
          {row.pinned && <Pin aria-label={c.pinned} className="agent-chat-pin" role="img" />}
          <span className="agent-chat-title">{sessionTitle(row)}</span>
        </span>
        <span className="agent-chat-meta">
          <span>{source(row)}</span>
          <span aria-hidden>·</span>
          <span>{row.message_count ? c.messageCount(row.message_count) : c.noMessages}</span>
          {historyRunning(row, running) && <span className="agent-chat-running">{c.runningChip}</span>}
        </span>
      </button>
      <time className="agent-chat-time" dateTime={new Date(row.last_active * 1000).toISOString()} title={absolute}>
        {label}
      </time>
      <span className="agent-chat-menu">
        <ActionsMenu
          contentClassName="agent-history-row-menu"
          items={kit =>
            [
              [
                { label: c.open, icon: 'comment-discussion', onSelect: onOpen },
                { label: c.preview, icon: 'preview', onSelect: onPreview }
              ],
              [
                { label: c.rename, icon: 'edit', disabled: busy, onSelect: onRename },
                {
                  label: row.pinned ? c.unpin : c.pin,
                  iconNode: <Pin aria-hidden className="size-3.5" />,
                  disabled: busy,
                  onSelect: () => onUpdate({ pinned: !row.pinned })
                },
                {
                  label: row.archived ? c.unarchive : c.archive,
                  icon: 'archive',
                  disabled: busy,
                  onSelect: () => onUpdate({ archived: !row.archived, ...(!row.archived ? { pinned: false } : {}) })
                }
              ],
              [
                {
                  label: `${c.delete}…`,
                  icon: 'trash',
                  disabled: busy,
                  variant: 'destructive' as const,
                  onSelect: onDelete
                }
              ]
            ].map((group, index) => (
              <Fragment key={index}>
                {index > 0 && <kit.Separator />}
                {group.map(action => renderActionItem(kit, action))}
              </Fragment>
            ))
          }
        >
          <Button aria-label={`${c.actions}: ${sessionTitle(row)}`} size="icon-xs" variant="ghost">
            <Codicon name="ellipsis" />
          </Button>
        </ActionsMenu>
      </span>
    </div>
  )
}

function ChatSkeleton() {
  return (
    <PageCard className="agent-chats-card">
      {Array.from({ length: 3 }, (_, index) => (
        <div aria-hidden className="agent-chat-row" key={index}>
          <span className="agent-chat-main">
            <Skeleton className="h-3 w-56" />
            <Skeleton className="mt-2 h-2.5 w-32" />
          </span>
        </div>
      ))}
    </PageCard>
  )
}


function dayBucket(seconds: number) {
  const now = new Date()
  const at = new Date(seconds * 1000)
  const startToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime()
  const startYesterday = startToday - 86_400_000

  if (at.getTime() >= startToday) {
    return 'today'
  }

  return at.getTime() >= startYesterday ? 'yesterday' : 'earlier'
}

function groupTitle(key: string, c: HistoryCopy) {
  return { earlier: c.earlier, pinned: c.pinned, today: c.today, yesterday: c.yesterday }[key] ?? c.earlier
}

function ChatFilterPopover({ filters, onChange }: { filters: HistoryFilters; onChange: (f: HistoryFilters) => void }) {
  const c = useHistoryCopy()
  const [open, setOpen] = useState(false)
  const active = Number(filters.source.length > 0) + Number(filters.archived !== 'exclude')

  return (
    <Popover onOpenChange={setOpen} open={open}>
      <PopoverTrigger asChild>
        <Button className="agent-history-filter-trigger" data-active={active > 0 || undefined} variant="secondary">
          <Codicon name="filter" />
          {filters.source.length || filters.archived !== 'exclude' ? c.filters : c.showAll}
          {active > 0 && <span className="agent-history-filter-count">{active}</span>}
        </Button>
      </PopoverTrigger>
      <PopoverContent align="end" className="agent-history-filter-popover" variant="menu">
        <fieldset className="agent-history-filter-options">
          <legend>{c.source}</legend>
          {(['chat', 'schedule', 'telegram', 'discord'] as const).map(source => (
            <label className="agent-history-checkbox" key={source}>
              <Checkbox
                checked={filters.source.includes(source)}
                onCheckedChange={checked =>
                  onChange({
                    ...filters,
                    source: checked ? [...filters.source, source] : filters.source.filter(value => value !== source)
                  })
                }
              />
              {{ chat: c.chat, discord: 'Discord', schedule: c.schedule, telegram: 'Telegram' }[source]}
            </label>
          ))}
        </fieldset>
        <fieldset className="agent-history-filter-options">
          <legend>{c.archived}</legend>
          {(['exclude', 'include', 'only'] as const).map(archived => (
            <label className="agent-history-checkbox" key={archived}>
              <input
                checked={filters.archived === archived}
                name="chat-archived"
                onChange={() => onChange({ ...filters, archived })}
                type="radio"
              />
              {{ exclude: c.hide, include: c.include, only: c.only }[archived]}
            </label>
          ))}
        </fieldset>
        <footer>
          <Button onClick={() => onChange(DEFAULT_HISTORY_FILTERS)} variant="ghost">
            {c.reset}
          </Button>
          <Button onClick={() => setOpen(false)} variant="outline">
            {c.done}
          </Button>
        </footer>
      </PopoverContent>
    </Popover>
  )
}
