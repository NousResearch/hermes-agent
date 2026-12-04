import './history.css'

import { type InfiniteData, useInfiniteQuery, useQuery, useQueryClient } from '@tanstack/react-query'
import { Fragment, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router'

import { $apiRequestScope } from '@/api/client'
import { useBotModeLoaded } from '@/app/chat/sidebar/simplified-bot-chat-row'
import { ActionsMenu, renderActionItem } from '@/components/ui/actions-menu'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { Codicon } from '@/components/ui/codicon'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { SearchField } from '@/components/ui/search-field'
import { Skeleton } from '@/components/ui/skeleton'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { pathLabel, sessionTitle } from '@/lib/chat-runtime'
import { Pin } from '@/lib/icons'
import { registerCanonicalGroup } from '@/plugins/hermes-bots/canonical-group-registry'
import { openGroupChat } from '@/plugins/hermes-bots/group-chat-view'
import { useBots } from '@/plugins/hermes-bots/i18n'
import { $activeConnectionId } from '@/store/connections'
import type { PaginatedSessions, SessionInfo } from '@/types/hermes'

import { openSession } from '../open-session'

import { agentSettingsKey, type AgentSettingsOwner } from './data'
import { useHistoryCopy } from './history-copy'
import {
  type AgentGroupChat,
  type CleanupCriteria,
  DEFAULT_HISTORY_FILTERS,
  getAgentGroupChats,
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

function AgentHistoryContent({ owner, onClose }: AgentHistoryProps) {
  const c = useHistoryCopy()
  const navigate = useNavigate()
  const client = useQueryClient()
  const mounted = useRef(true)
  const [filters, setFilters] = useState<HistoryFilters>(DEFAULT_HISTORY_FILTERS)
  const [search, setSearch] = useState('')
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const [preview, setPreview] = useState<SessionInfo | null>(null)
  const [rename, setRename] = useState<SessionInfo | null>(null)
  const [deleting, setDeleting] = useState<SessionInfo[] | null>(null)
  // The open clean-up dialog and the options it starts from.
  const [cleanup, setCleanup] = useState<Partial<CleanupCriteria> | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<unknown>(null)
  const [outcome, setOutcome] = useState<HistoryDeleteOutcome | null>(null)
  useLayoutEffect(() => {
    mounted.current = true

    return () => {
      mounted.current = false
    }
  }, [])

  // Every request here is pinned to the owner, so the active agent may differ; a switch of the
  // window's machine still ends an operation, since the page then no longer shows this owner.
  const current = useCallback(
    () =>
      mounted.current &&
      ($apiRequestScope.get().connectionId ?? $activeConnectionId.get() ?? 'local') === owner.connectionId,
    [owner.connectionId]
  )

  const historyKey = [...agentSettingsKey(owner), 'history']

  const recent = useInfiniteQuery({
    queryKey: [...historyKey, filters.source, filters.archived],
    initialPageParam: 0,
    queryFn: ({ pageParam }) => getHistoryPage(owner, filters, pageParam),
    getNextPageParam: nextHistoryOffset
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
  const { hasNextPage, isFetching, isError, fetchNextPage } = recent
  // Search is eventually exhaustive, not a capped FTS response masquerading as all history.
  // Source/archive filters run on the server; title/preview matching walks bounded pages.
  useEffect(() => {
    if (search.trim() && hasNextPage && !isFetching && !isError && !busy) {
      void fetchNextPage()
    }
  }, [search, hasNextPage, isFetching, isError, fetchNextPage, busy, recent.data?.pages.length])

  function changeFilters(next: HistoryFilters) {
    setFilters(next)
    setSelected(new Set())
  }

  function open(row: SessionInfo) {
    if (!current()) {
      return
    }

    onClose()
    openSession(row.id, navigate, 'in-place', {
      workspaceMode: 'sessions',
      ownerRoute: { connectionId: owner.connectionId!, profile: owner.profile }
    })
  }

  /** A group chat opens as its own room, on the owner's route: a Desktop room by name, a gateway
   *  room by the key its binding mints — never as the hidden session the room drives. */
  function openGroup(chat: AgentGroupChat) {
    if (!current()) {
      return
    }

    onClose()

    if (chat.kind === 'gateway') {
      const route = { connectionId: owner.connectionId!, profile: owner.profile }

      openGroupChat(registerCanonicalGroup(route, chat.room), 'key')

      return
    }

    openGroupChat(chat.name, 'name')
  }

  async function mutate(selection: SessionInfo | SessionInfo[], patch: Partial<SessionInfo>) {
    if (busy || !current()) {
      return
    }

    setBusy(true)
    setError(null)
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

    setOutcome(result)
    setSelected(new Set())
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

  return (
    <section aria-label={c.title} className="agent-history">
      <h2 className="sr-only">{c.title}</h2>
      {outcome && <HistoryOutcome onDismiss={() => setOutcome(null)} outcome={outcome} />}
      <HistorySummary
        archivedShown={filters.archived !== 'exclude'}
        busy={busy}
        onCleanEmpty={() => setCleanup({ days: 0, messages: 'empty' })}
        onCleanup={() => setCleanup({})}
        pending={recent.isPending}
        rows={rows}
      />
      {recent.isError && <HistoryError error={recent.error} retry={() => void recent.refetch()} />}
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
      <HistoryGroupChats onOpen={openGroup} owner={owner} />
      <div className="agent-history-body">
        {/* The table card (18563:12889): search and Filter, then the rows. */}
        <div className="agent-history-list">
          <div className="agent-history-toolbar">
            <SearchField
              containerClassName="agent-history-search"
              escapeClears
              loading={Boolean(search && recent.isFetching)}
              onChange={value => {
                setSearch(value)
                setSelected(new Set())
              }}
              placeholder={c.search}
              value={search}
              variant="box"
            />
            <HistoryFilterPopover filters={filters} onChange={changeFilters} />
          </div>
          <HistoryFilterChips filters={filters} onChange={changeFilters} />
          <HistorySelectionBar
            busy={busy}
            onArchive={() => void mutate(selectedRows, { archived: true, pinned: false }).catch(setError)}
            onClear={() => setSelected(new Set())}
            onDelete={() => setDeleting(selectedRows)}
            onPin={() => void mutate(selectedRows, { pinned: true }).catch(setError)}
            rows={selectedRows}
          />
          {!rows.length && !recent.isPending && !recent.isError && (
            <p className="agent-history-help">{recent.hasNextPage ? c.partial : c.empty}</p>
          )}
          <HistoryRows
            busy={busy}
            filters={filters}
            onDelete={row => setDeleting([row])}
            onOpen={open}
            onPreview={setPreview}
            onRename={setRename}
            onToggle={row =>
              setSelected(previous => {
                const next = new Set(previous)

                if (next.has(row.id)) {
                  next.delete(row.id)
                } else {
                  next.add(row.id)
                }

                return next
              })
            }
            onToggleAll={checked => setSelected(checked ? new Set(rows.map(row => row.id)) : new Set())}
            onUpdate={(row, patch) => {
              void mutate(row, patch).catch(setError)
            }}
            pending={recent.isPending}
            rows={rows}
            running={running.data ?? new Set()}
            selected={selected}
          />
          <HistoryScope
            hasNextPage={recent.hasNextPage}
            isError={recent.isError}
            isPending={recent.isPending}
            search={search}
          />
          {recent.hasNextPage && (
            <div className="agent-history-footer">
              <Button
                disabled={recent.isFetching || busy}
                onClick={() => void recent.fetchNextPage()}
                variant="secondary"
              >
                {recent.isFetching ? c.loading : c.more}
              </Button>
            </div>
          )}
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
      </div>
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
          onClose={() => setCleanup(null)}
          onDeleted={deleted}
          owner={owner}
        />
      )}
    </section>
  )
}

interface HistoryScopeProps {
  hasNextPage: boolean
  isPending: boolean
  isError: boolean
  search: string
}

function HistoryScope({ hasNextPage, isPending, isError, search }: HistoryScopeProps) {
  const c = useHistoryCopy()

  return (
    <div className="agent-history-scope" role="status">
      {hasNextPage ? (
        search.trim() ? (
          c.searching
        ) : (
          c.partial
        )
      ) : isPending ? (
        // The placeholder rows show the wait; the line keeps its height and only speaks it.
        <span className="sr-only">{c.loading}</span>
      ) : isError ? (
        c.unknown
      ) : (
        c.complete
      )}
    </div>
  )
}

/** The agent's group chats. A room is not a session — the sessions it drives are hidden plumbing —
 *  so the rooms are listed beside the conversations and each opens its own room. */
function HistoryGroupChats({
  owner,
  onOpen
}: {
  owner: AgentHistoryProps['owner']
  onOpen: (chat: AgentGroupChat) => void
}) {
  const b = useBots()
  const botMode = useBotModeLoaded()

  // The agent's group chats live in the group store, not in its profile sessions (their member
  // sessions are hidden plumbing), so they are a read of their own beside the conversations — and
  // outside the history key, so a chat rename or delete does not refetch the rooms. With Bot Mode
  // off there is nowhere to open a room, so nothing is queried.
  const groupChats = useQuery({
    queryKey: [...agentSettingsKey(owner), 'group-chats'],
    queryFn: () => getAgentGroupChats(owner),
    enabled: botMode
  })

  const chats = botMode ? (groupChats.data ?? []) : []

  if (!chats.length) {
    return null
  }

  return (
    <section aria-label={b.roster.groupChats} className="agent-history-groups">
      <h3 className="agent-history-groups-title">{b.roster.groupChats}</h3>
      <ul className="agent-history-groups-list">
        {chats.map(chat => (
          <li key={`${chat.kind}:${chat.kind === 'gateway' ? chat.room.room_id : chat.name}`}>
            <button className="agent-history-groups-row" onClick={() => onOpen(chat)} type="button">
              <Codicon aria-hidden name="organization" />
              <span className="agent-history-groups-name">{chat.name}</span>
              <small>{b.group.memberCount(chat.seats)}</small>
              {chat.lastActive > 0 && <HistoryLastActive seconds={chat.lastActive} />}
            </button>
          </li>
        ))}
      </ul>
    </section>
  )
}

interface HistorySelectionBarProps {
  rows: SessionInfo[]
  busy: boolean
  onPin: () => void
  onArchive: () => void
  onDelete: () => void
  onClear: () => void
}

/** The selection bar (878:7772): the count, then Pin, Archive, Delete and Clear for the checked rows. */
function HistorySelectionBar({ rows, busy, onPin, onArchive, onDelete, onClear }: HistorySelectionBarProps) {
  const c = useHistoryCopy()
  const { t } = useI18n()

  if (!rows.length) {
    return null
  }

  return (
    <div aria-label={c.selectedCount(rows.length)} className="agent-history-selection" role="toolbar">
      <span>{c.selectedCount(rows.length)}</span>
      <Button disabled={busy} onClick={onPin} variant="ghost">
        <Pin aria-hidden />
        {c.pin}
      </Button>
      <Button disabled={busy} onClick={onArchive} variant="ghost">
        <Codicon name="archive" />
        {c.archive}
      </Button>
      <Button disabled={busy} onClick={onDelete} variant="destructiveOutline">
        <Codicon name="trash" />
        {c.delete}
      </Button>
      <Button disabled={busy} onClick={onClear} variant="ghost">
        {t.common.clear}
      </Button>
    </div>
  )
}

function HistoryFilterChips({
  filters,
  onChange
}: {
  filters: HistoryFilters
  onChange: (filters: HistoryFilters) => void
}) {
  const c = useHistoryCopy()

  if (!filters.source.length && filters.archived === 'exclude' && filters.group === 'project') {
    return null
  }

  return (
    <div className="agent-history-filter-chips">
      {filters.source.map(source => (
        <Button
          key={source}
          onClick={() => onChange({ ...filters, source: filters.source.filter(value => value !== source) })}
          variant="secondary"
        >
          {c.source}: {{ chat: c.chat, schedule: c.schedule, telegram: 'Telegram', discord: 'Discord' }[source]}
          <Codicon name="close" />
        </Button>
      ))}
      {filters.archived !== 'exclude' && (
        <Button onClick={() => onChange({ ...filters, archived: 'exclude' })} variant="secondary">
          {c.archived}: {filters.archived === 'include' ? c.include : c.only}
          <Codicon name="close" />
        </Button>
      )}
      {filters.group !== 'project' && (
        <Button onClick={() => onChange({ ...filters, group: 'project' })} variant="secondary">
          {c.group}: {filters.group === 'source' ? c.source : c.none}
          <Codicon name="close" />
        </Button>
      )}
    </div>
  )
}

function HistoryFilterPopover({
  filters,
  onChange
}: {
  filters: HistoryFilters
  onChange: (filters: HistoryFilters) => void
}) {
  const c = useHistoryCopy()
  const [open, setOpen] = useState(false)

  const active =
    Number(filters.source.length > 0) + Number(filters.archived !== 'exclude') + Number(filters.group !== 'project')

  return (
    <Popover onOpenChange={setOpen} open={open}>
      <PopoverTrigger asChild>
        <Button className="agent-history-filter-trigger" data-active={active > 0 || undefined} variant="secondary">
          <Codicon name="filter" />
          {c.filters}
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
              {{ chat: c.chat, schedule: c.schedule, telegram: 'Telegram', discord: 'Discord' }[source]}
            </label>
          ))}
        </fieldset>
        <fieldset className="agent-history-filter-options">
          <legend>{c.archived}</legend>
          {(['exclude', 'include', 'only'] as const).map(archived => (
            <label className="agent-history-checkbox" key={archived}>
              <input
                checked={filters.archived === archived}
                name="history-archived"
                onChange={() => onChange({ ...filters, archived })}
                type="radio"
              />
              {{ exclude: c.hide, include: c.include, only: c.only }[archived]}
            </label>
          ))}
        </fieldset>
        <fieldset className="agent-history-filter-options">
          <legend>{c.group}</legend>
          {(['project', 'source', 'none'] as const).map(group => (
            <label className="agent-history-checkbox" key={group}>
              <input
                checked={filters.group === group}
                name="history-group"
                onChange={() => onChange({ ...filters, group })}
                type="radio"
              />
              {{ project: c.project, source: c.source, none: c.none }[group]}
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

/** Running, Empty and Archived as small badges at the row's end; running is the status green. */
function HistoryRowChips({ row, running }: { row: SessionInfo; running: Set<string> }) {
  const c = useHistoryCopy()

  return (
    <span className="agent-history-chips">
      {historyRunning(row, running) && <small data-tone="running">{c.runningChip}</small>}
      {row.message_count === 0 && <small>{c.emptyMessages}</small>}
      {row.archived && <small>{c.archived}</small>}
    </span>
  )
}

interface HistoryRowsProps {
  rows: SessionInfo[]
  /** First page still loading: hold the table's geometry with placeholder rows. */
  pending: boolean
  filters: HistoryFilters
  selected: Set<string>
  running: Set<string>
  busy: boolean
  onToggle: (row: SessionInfo) => void
  onOpen: (row: SessionInfo) => void
  onPreview: (row: SessionInfo) => void
  onToggleAll: (checked: boolean) => void
  onRename: (row: SessionInfo) => void
  onDelete: (row: SessionInfo) => void
  onUpdate: (row: SessionInfo, patch: Partial<SessionInfo>) => void
}

function HistoryRows(props: HistoryRowsProps) {
  const c = useHistoryCopy()
  const { locale } = useI18n()
  const sourceName = useHistorySourceName()
  const groups = new Map<string, SessionInfo[]>()

  for (const row of props.rows) {
    const key =
      props.filters.group === 'source'
        ? sourceName(row)
        : props.filters.group === 'project'
          ? row.git_repo_root || row.cwd || c.noProject
          : ''

    const group = groups.get(key)

    if (group) {
      group.push(row)
    } else {
      groups.set(key, [row])
    }
  }

  return (
    <div className="agent-history-table-scroll">
      <table className="agent-history-table">
        <thead>
          <tr>
            <th>
              <Checkbox
                aria-label={c.selectAll}
                checked={
                  props.rows.length > 0 && props.rows.every(row => props.selected.has(row.id))
                    ? true
                    : props.rows.some(row => props.selected.has(row.id))
                      ? 'indeterminate'
                      : false
                }
                disabled={!props.rows.length || props.busy}
                onCheckedChange={value => props.onToggleAll(value === true)}
              />
            </th>
            <th>{c.sessionTitle}</th>
            <th>{c.source}</th>
            <th className="agent-history-project">{c.project}</th>
            <th>{c.messages}</th>
            <th className="agent-history-cost">{c.cost}</th>
            <th>{c.age}</th>
            <th>
              <span className="sr-only">{c.actions}</span>
            </th>
          </tr>
        </thead>
        <tbody>
          {props.pending && <HistorySkeletonRows grouped={props.filters.group !== 'none'} />}
          {[...groups].map(([group, rows]) => (
            <Fragment key={group}>
              {group && (
                <tr className="agent-history-group">
                  {/* Folder and name at the start, the count at the end (18563:12890). */}
                  <th colSpan={8} scope="rowgroup" title={group}>
                    <span className="agent-history-group-label">
                      <Codicon name={props.filters.group === 'project' ? 'folder' : 'comment-discussion'} />
                      <span>{props.filters.group === 'project' ? pathLabel(group) : group}</span>{' '}
                      <span>{c.itemCount(rows.length)}</span>
                    </span>
                  </th>
                </tr>
              )}
              {rows.map(row => (
                <tr className="agent-history-row" data-selected={props.selected.has(row.id)} key={row.id}>
                  <td>
                    <Checkbox
                      aria-label={`${c.selected}: ${sessionTitle(row)}`}
                      checked={props.selected.has(row.id)}
                      disabled={props.busy}
                      onCheckedChange={() => props.onToggle(row)}
                    />
                  </td>
                  <td>
                    <button className="agent-history-row-main" onClick={() => props.onOpen(row)} type="button">
                      {row.pinned && <Pin aria-label={c.pinned} className="agent-history-pin" role="img" />}
                      <span className="agent-history-row-title">{sessionTitle(row)}</span>
                    </button>
                  </td>
                  <td>{sourceName(row)}</td>
                  <td className="agent-history-project" title={row.git_repo_root || row.cwd || ''}>
                    {row.git_branch || (row.cwd ? pathLabel(row.cwd) : '—')}
                  </td>
                  <td>{row.message_count}</td>
                  <td className="agent-history-cost">
                    {row.actual_cost_usd == null && row.estimated_cost_usd == null
                      ? '—'
                      : new Intl.NumberFormat(locale, { style: 'currency', currency: 'USD' }).format(
                          row.actual_cost_usd ?? row.estimated_cost_usd!
                        )}
                  </td>
                  <td>{row.last_active > 0 ? <HistoryLastActive seconds={row.last_active} /> : '—'}</td>
                  {/* The row's state chips at its end (18563:12895), then its menu. */}
                  <td className="agent-history-row-end">
                    <HistoryRowChips row={row} running={props.running} />
                    <ActionsMenu
                      contentClassName="agent-history-row-menu"
                      items={kit =>
                        // Open/Preview | edits | the destructive action (878:6044).
                        [
                          [
                            { label: c.open, icon: 'comment-discussion', onSelect: () => props.onOpen(row) },
                            { label: c.preview, icon: 'preview', onSelect: () => props.onPreview(row) }
                          ],
                          [
                            {
                              label: c.rename,
                              icon: 'edit',
                              disabled: props.busy,
                              onSelect: () => props.onRename(row)
                            },
                            {
                              label: row.pinned ? c.unpin : c.pin,
                              iconNode: <Pin aria-hidden className="size-3.5" />,
                              disabled: props.busy,
                              onSelect: () => props.onUpdate(row, { pinned: !row.pinned })
                            },
                            {
                              label: row.archived ? c.unarchive : c.archive,
                              icon: 'archive',
                              disabled: props.busy,
                              onSelect: () =>
                                props.onUpdate(row, {
                                  archived: !row.archived,
                                  ...(!row.archived ? { pinned: false } : {})
                                })
                            }
                          ],
                          [
                            {
                              label: `${c.delete}…`,
                              icon: 'trash',
                              disabled: props.busy,
                              variant: 'destructive' as const,
                              onSelect: () => props.onDelete(row)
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
                  </td>
                </tr>
              ))}
            </Fragment>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/** A first page's worth of rows is 25; ten fill the table's visible frame at any window height. */
const SKELETON_ROWS = 10

/** Placeholder group and data rows at the real rows' 38px/48px heights, so the table frame, the
 *  scope line and everything below them keep their place when the first page lands. */
function HistorySkeletonRows({ grouped }: { grouped: boolean }) {
  const bar = (width: string) => <Skeleton className="agent-history-skeleton" style={{ width }} />

  return (
    <>
      {grouped && (
        <tr aria-hidden className="agent-history-group">
          <th colSpan={8}>{bar('6rem')}</th>
        </tr>
      )}
      {Array.from({ length: SKELETON_ROWS }, (_, index) => (
        <tr aria-hidden className="agent-history-row" data-skeleton key={index}>
          <td>{bar('1rem')}</td>
          <td>{bar(`${60 + ((index * 17) % 30)}%`)}</td>
          <td>{bar('2.5rem')}</td>
          <td className="agent-history-project">{bar('3rem')}</td>
          <td>{bar('1.25rem')}</td>
          <td className="agent-history-cost">{bar('2rem')}</td>
          <td>{bar('3.5rem')}</td>
          <td />
        </tr>
      ))}
    </>
  )
}

function HistoryLastActive({ seconds }: { seconds: number }) {
  const { locale } = useI18n()
  const { label, absolute } = historyLastActive(seconds, locale)

  return (
    <Tip label={absolute}>
      <time dateTime={new Date(seconds * 1000).toISOString()}>{label}</time>
    </Tip>
  )
}

interface HistorySummaryProps {
  rows: SessionInfo[]
  pending: boolean
  /** Archived rows are only loaded when the filter includes them; never count what is not shown. */
  archivedShown: boolean
  busy: boolean
  onCleanEmpty: () => void
  onCleanup: () => void
}

/** The summary card (18563:12882): "13 items / 387 messages / 1 archived", what History holds, the
 *  empty-chats clean-up link, and Clean up at the card's end. */
function HistorySummary({ rows, archivedShown, busy, pending, onCleanEmpty, onCleanup }: HistorySummaryProps) {
  const c = useHistoryCopy()
  const empty = rows.filter(row => row.message_count === 0).length

  const stats = [
    c.itemCount(rows.length),
    c.messageCount(rows.reduce((sum, row) => sum + row.message_count, 0)),
    ...(archivedShown ? [c.archivedCount(rows.filter(row => row.archived).length)] : [])
  ]

  return (
    <header className="agent-history-heading">
      <div className="agent-history-summary">
        <div className="agent-history-stats">
          {pending ? (
            <Skeleton className="agent-history-skeleton" style={{ width: '12rem' }} />
          ) : (
            stats.map((stat, index) => (
              <Fragment key={index}>
                {index > 0 && <span aria-hidden> / </span>}
                <span>{stat}</span>
              </Fragment>
            ))
          )}
        </div>
        <p className="agent-history-help">{c.description}</p>
        {empty > 0 && (
          <button className="agent-history-clean-empty" onClick={onCleanEmpty} type="button">
            {c.emptyChats(empty)} · {c.cleanupLink}
          </button>
        )}
      </div>
      <Button disabled={busy} onClick={onCleanup} variant="secondary">
        {c.cleanup}
      </Button>
    </header>
  )
}

/** The result of a delete as a banner over the page (18563:13119): green when everything went, the
 *  pending orange when something failed; the counts it names are the non-zero ones. */
function HistoryOutcome({ outcome, onDismiss }: { outcome: HistoryDeleteOutcome; onDismiss: () => void }) {
  const c = useHistoryCopy()
  const { t } = useI18n()

  const parts: Array<[string, string[] | HistoryDeleteOutcome['errors']]> = [
    [c.running, outcome.running],
    [c.changed, outcome.changed],
    [c.errors, outcome.errors]
  ]

  return (
    <div className="agent-history-outcome" data-tone={outcome.errors.length ? 'warn' : 'ok'} role="status">
      <div>
        <p>
          {[
            `${c.deleted}: ${outcome.deleted.length}`,
            ...parts.filter(([, ids]) => ids.length).map(([label, ids]) => `${label}: ${ids.length}`)
          ].join(' · ')}
        </p>
        {outcome.errors.length > 0 && (
          <>
            <p>{c.errorHint}</p>
            <ul>
              {outcome.errors.map(error => (
                <li key={error.id}>
                  {error.id}: {error.error}
                </li>
              ))}
            </ul>
          </>
        )}
      </div>
      <Button aria-label={t.common.close} onClick={onDismiss} size="icon-xs" variant="ghost">
        <Codicon name="close" />
      </Button>
    </div>
  )
}
