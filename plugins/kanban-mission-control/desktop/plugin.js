/**
 * Kanban Mission Control — read-only desktop plugin (v1).
 *
 * Installed at profiles/orchestrator-kanban/desktop-plugins/kanban-mission-control/plugin.js.
 * Plain ESM, loaded uncompiled: jsx() calls, no JSX syntax. Only three specifiers
 * resolve: @hermes/plugin-sdk, react, react/jsx-runtime.
 *
 * Scope (v1): read-only board pane — cards by status lane, board/assignee/
 * priority filters, per-card detail (id, title, status, priority, age, workspace,
 * parents, children, summary, runs + diff/rollback links when available), a clear
 * separation of the `blocked` status from the `review` lane (never a pseudo-status),
 * a visual alert when a card stays `running` past a configurable threshold, and
 * explicit empty/error states. No write action, no SSH call, no direct SQLite read,
 * no secret displayed.
 *
 * v1.1 (all boards): the board selector offers "Tous les boards"
 * (persisted sentinel `__all__`, no real slug can collide with it) which merges the
 * lanes of every non-archived board from `GET /boards/aggregate`. Each card keeps a
 * board badge, the header carries a counter per board, and a card's detail — plus
 * every parent/child hop — is read from the board that card came from, never from
 * the current selector. A board that cannot be read is named in a non-blocking
 * banner; the error state stays global only when every board failed.
 *
 * Data: reads go through the plugin's own read-only backend (ctx.rest →
 * /api/plugins/kanban-mission-control/*), a thin GET wrapper over the canonical
 * hermes_cli.kanban_db read paths — the same functions the CLI, the MCP kanban_*
 * tools and the bundled Kanban dashboard use. The gateway JSON-RPC door
 * (host.request) exposes no board read: its /kanban handler caps output at 3800
 * characters, which truncates `list --json` on any real board (the governance board
 * measures ~18 KB). That missing read is why the backend exists; it stays
 * read-only by construction and exposes no secret.
 *
 * v1.1 (effective model): every `running` card carries `effective_model`,
 * `effective_provider` and `model_source` from the read-only backend, resolved
 * in the dispatcher's own priority order — the card's pin
 * (`hermes kanban set-model`, the worker spawns with `-m`), an effective model
 * traced on the run's metadata (a provider fallback, when traced), then the
 * assignee profile's configured model. The model shows on running cards, in the
 * detail field and on any run that carries an explicit trace, always with a
 * discreet source mention (tooltip). No reliable signal displays
 * « modèle non tracé » — never an invented model — and a card in another lane
 * shows no model at all.
 *
 * Live updates: gateway events (ctx.onEvent — the plugin-scoped twin of
 * host.onEvent, same stream, auto-disposed on unload) invalidate the React Query
 * keys with a 10 s throttle; a 15 s refetchInterval on the board query is the
 * conservative safety net (the core Kanban pane polls 8 s/4 s — never faster).
 */

import { useEffect, useRef, useState } from 'react'

import {
  Badge,
  Codicon,
  EmptyState,
  ErrorState,
  Input,
  PALETTE_AREA,
  ROUTES_AREA,
  SIDEBAR_NAV_AREA,
  ScrollArea,
  SearchField,
  SegmentedControl,
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
  Separator,
  Skeleton,
  StatusDot,
  Tip,
  cn,
  haptic,
  host,
  queryClient,
  usePluginI18n,
  useQuery,
  useQueryClient,
  useValue
} from '@hermes/plugin-sdk'
import { jsx, jsxs } from 'react/jsx-runtime'

const ID = 'kanban-mission-control'
const PAGE_PATH = '/kanban-mission-control'
const QUERY_ROOT = 'kanban-mission-control'

// Safety-net cadence (ms). The core Kanban pane polls 8 s board / 4 s drawer;
// v1 deliberately stays slower, and event-driven invalidation is the fast path.
const BOARD_REFETCH_MS = 15000
const BOARDS_REFETCH_MS = 60000
const TASK_REFETCH_MS = 15000
// Per-bot detail (the /hist profile aggregate) runs on the existing 4 s
// detail cadence, and only while a drawer is actually open.
const DRAWER_REFETCH_MS = 4000
const EVENT_INVALIDATE_THROTTLE_MS = 10000
const STALE_TIME_MS = 4000

const DEFAULT_ALERT_MINUTES = 30
const BOARD_CURRENT = 'current'
// "Tous les boards": a persisted sentinel that no real slug can ever collide
// with (board slugs are lowercase alphanumerics/-/_ and never start with '_').
const BOARD_ALL = '__all__'
const FILTER_ALL = 'all'
const UNASSIGNED = '(unassigned)'
// Bots view: two mutually exclusive page modes, persisted per profile.
const VIEW_BOARD = 'board'
const VIEW_BOTS = 'bots'
const BOTS_WINDOW_24H = '24h'
const BOTS_WINDOW_7D = '7d'
const BOTS_STATUS_ALL = 'all'
const BOTS_STATUS_ACTIVE = 'active'
const BOTS_STATUS_IDLE = 'idle'
const BOTS_BOARD_ALL = 'all'

// Lane order mirrors hermes_cli.kanban_workflow.DEFAULT_WORKFLOW. `blocked` and
// `review` are two distinct first-class lanes — no pseudo-status anywhere.
const LANES = [
  { key: 'triage', label: 'Triage', icon: '◇' },
  { key: 'todo', label: 'Todo', icon: '◻' },
  { key: 'scheduled', label: 'Scheduled', icon: '⏱' },
  { key: 'ready', label: 'Ready', icon: '▶' },
  { key: 'running', label: 'Running', icon: '●' },
  { key: 'blocked', label: 'Blocked', icon: '⊘' },
  { key: 'review', label: 'Review', icon: '◎' },
  { key: 'done', label: 'Done', icon: '✓' }
]

const STATUS_BADGE_VARIANT = {
  triage: 'outline',
  todo: 'outline',
  scheduled: 'outline',
  ready: 'default',
  running: 'success',
  blocked: 'destructive',
  review: 'warn',
  done: 'muted'
}

const STORAGE_KEYS = {
  boardSlug: 'boardSlug',
  assignee: 'assigneeFilter',
  priority: 'priorityFilter',
  alertMinutes: 'runningAlertMinutes',
  showActivity: 'showActivity',
  showBots: 'showBots',
  view: 'botsView'
}

// ── "À décider" (RO-INBOX-UI) — v1 read-only ─────────────────────────────────
// The endpoint is GET-only: the view copies a summary and snoozes locally, it
// never answers, comments or unblocks a card. Snooze state lives in
// ctx.storage, keyed by task id, as { [id]: expiryEpochSeconds }.
const VIEW_DECIDE = 'decide'
const INBOX_ENDPOINT = '/ro-inbox'
const INBOX_SNOOZE_KEY = 'roInboxSnoozed'
const INBOX_HIDE_SNOOZED_KEY = 'roInboxHideSnoozed'
// The four human-facing reasons, in the API's tier order. technical_blocked is
// a separate, collapsed group; anything else (stale_or_duplicate, never emitted
// by v1) falls into "other".
const INBOX_REASON_KINDS = ['needs_answer', 'needs_decision', 'needs_review', 'external_wait']
const INBOX_GROUP_ORDER = [...INBOX_REASON_KINDS, 'technical_blocked', 'other']
// Every kind the view can render, including the collapsed technical group.
// Anything the API does not know falls into "other" (fail-closed label).
const INBOX_ALL_KINDS = [...INBOX_GROUP_ORDER]
const INBOX_SNOOZE_PRESETS = [
  { seconds: 60 * 60, labelKey: 'inboxSnooze1h' },
  { seconds: 8 * 60 * 60, labelKey: 'inboxSnooze8h' },
  { seconds: 24 * 60 * 60, labelKey: 'inboxSnooze1d' },
  { seconds: 7 * 24 * 60 * 60, labelKey: 'inboxSnooze7d' }
]
const INBOX_BUTTON_CLASS = 'min-h-8 rounded-[3px] border border-(--ui-stroke-secondary) px-2 text-[0.6875rem] text-(--ui-text-secondary) hover:bg-(--chrome-action-hover)'
const INBOX_TEXT_BUTTON_CLASS = 'text-[0.6875rem] text-(--ui-accent) hover:underline'

// ── backend door (bound at register, cleared on dispose) ──────────────────────

let rest = null
let storage = null
let osDoor = null

function api(path) {
  if (!rest) return Promise.reject(new Error('kanban-mission-control: backend not ready'))
  return rest(path)
}

function fetchBoards() {
  return api('/boards')
}

function fetchBoard(boardSlug) {
  return api(boardSlug ? `/board?board=${encodeURIComponent(boardSlug)}` : '/board')
}

// "Tous les boards": one GET, every non-archived board, each card tagged with
// its own board and each board's failure isolated in `errors`.
function fetchAllBoards() {
  return api('/boards/aggregate')
}

function fetchTaskDetail(boardSlug, taskId) {
  const query = boardSlug ? `?board=${encodeURIComponent(boardSlug)}` : ''
  return api(`/tasks/${encodeURIComponent(taskId)}${query}`)
}

function fetchBots() {
  return api('/bots')
}

function fetchHist(scope = 'global', profile = null, window = '7d', topN = 5, bucket = null) {
  const params = new URLSearchParams({ window, scope, top_n: String(topN) })
  if (scope === 'profile' && profile) params.set('profile', profile)
  if (bucket) params.set('bucket', bucket)
  return api(`/hist?${params.toString()}`)
}

// ── small helpers ──────────────────────────────────────────────────────────────

function errorText(error) {
  const status = error && typeof error.status === 'number' ? `HTTP ${error.status} — ` : ''
  const detail = error && typeof error.detail === 'string' ? error.detail : null
  const message = detail || (error && error.message) || String(error || 'unknown error')
  return `${status}${message}`
}

// Status only: the UI never relays the raw server message or a stack trace.
function errorStatus(error) {
  if (!error) return ''
  return typeof error.status === 'number' ? `HTTP ${error.status}` : 'network error'
}

function fmtAge(seconds) {
  if (seconds == null || Number.isNaN(seconds) || seconds < 0) return '—'
  const s = Math.floor(seconds)
  if (s < 60) return `${s} s`
  const m = Math.floor(s / 60)
  if (m < 60) return `${m} min`
  const h = Math.floor(m / 60)
  if (h < 24) return `${h} h`
  return `${Math.floor(h / 24)} j`
}

function fmtStamp(epoch) {
  if (!epoch) return '—'
  try {
    return new Date(epoch * 1000).toLocaleString()
  } catch {
    return '—'
  }
}

function runSeconds(task, now) {
  const base = task.current_run_started_at || task.started_at
  if (!base || !now) return null
  return Math.max(0, now - base)
}

function isStaleRunning(task, now, alertMinutes) {
  if (task.status !== 'running') return false
  const secs = runSeconds(task, now)
  return secs != null && secs > alertMinutes * 60
}

// The effective model, shown for a RUNNING card only: the backend resolves it
// (card pin > traced run > profile config > absent) and the pane never invents
// one. A flat i18n key per backend source (profile_config interpolates the
// assignee name); `unavailable` displays « modèle non tracé ».
const MODEL_SOURCE_KEY = {
  task_override: 'modelSourceOverride',
  run_metadata: 'modelSourceRun',
  unavailable: 'modelSourceMissing'
}

function modelText(task, t) {
  if (!task || task.status !== 'running') return null
  const source = task.model_source || 'unavailable'
  const model = task.effective_model
  return {
    text: model
      ? (task.effective_provider ? `${model} · ${task.effective_provider}` : model)
      : t('modelUntraced'),
    tip: source === 'profile_config'
      ? t('modelSourceProfile', task.assignee || UNASSIGNED)
      : (t(MODEL_SOURCE_KEY[source] || 'modelSourceMissing') || source)
  }
}

function matchesFilters(task, filters) {
  if (filters.assignee === UNASSIGNED && task.assignee) return false
  if (filters.assignee !== FILTER_ALL && filters.assignee !== UNASSIGNED && task.assignee !== filters.assignee) return false
  if (filters.priority !== FILTER_ALL && String(task.priority) !== filters.priority) return false
  return true
}

function readNumber(value, fallback, min, max) {
  const n = Number.parseInt(value, 10)
  if (Number.isNaN(n)) return fallback
  return Math.min(max, Math.max(min, n))
}

// ── "À décider" pure helpers (no React, no SDK: extractable for tests) ──────
/* __INBOX_HELPERS_START__ */

// Reason of an item, closed set; unknown kinds fall into "other" rather than
// being rendered under a wrong label.
function inboxReasonKind(item) {
  const kind = item && item.reason_kind
  return INBOX_ALL_KINDS.includes(kind) ? kind : 'other'
}

function inboxReasonLabel(item, t) {
  const kind = inboxReasonKind(item)
  const key = `inboxGroup.${kind}`
  const text = t(key)
  return text && text !== key ? text : (item.reason_label_fr || kind)
}

function inboxGroupTitle(kind, t) {
  const key = `inboxGroup.${kind}`
  const text = t(key)
  return text && text !== key ? text : kind
}

function inboxRecommendationText(item, t) {
  const action = (item && item.recommended_action) || 'open_card'
  const key = `inboxRec_${action}`
  const text = t(key)
  return text && text !== key ? text : t('inboxRec_open_card')
}

// Snooze keyed by task id: a task mirrored on several boards is snoozed in
// once (it is the same card, seen by the queue from each board).
function inboxSnoozeUntil(snoozed, id) {
  const until = snoozed ? snoozed[id] : null
  return typeof until === 'number' && Number.isFinite(until) ? until : null
}

function inboxIsSnoozed(snoozed, id, now) {
  const until = inboxSnoozeUntil(snoozed, id)
  return until !== null && until > now
}

function inboxApplySnooze(snoozed, id, seconds, now) {
  const next = { ...(snoozed || {}) }
  if (!(seconds > 0) || !id) return next
  next[id] = Math.floor(now) + Math.floor(seconds)
  return next
}

function inboxClearSnooze(snoozed, id) {
  const next = { ...(snoozed || {}) }
  delete next[id]
  return next
}

// Snoozed entries that are still within their deadline, for the "N reportée(s)
// masquée(s)" strip. Expired entries are ignored: they are no longer hidden.
function inboxSnoozedItems(items, snoozed, now) {
  return (items || []).filter(item => inboxIsSnoozed(snoozed, item.id, now))
}

// Tolerant flag read: ctx.storage may hand back a boolean or its JSON text.
function inboxReadFlag(store, key, fallback) {
  try {
    const raw = store ? store.get(key, fallback) : fallback
    if (typeof raw === 'boolean') return raw
    if (raw === 'true') return true
    if (raw === 'false') return false
  } catch {
    return fallback
  }
  return fallback
}

// The list filter: search on title/id/board (as specified), reason, board, and
// the local snooze mask. Snooze is applied on the id, so a mirrored card hides
// everywhere at once. Stable order: the API's order is never re-sorted.
function inboxMatchesFilters(item, options) {
  const opts = options || {}
  const now = opts.now || 0
  if (opts.hideSnoozed && inboxIsSnoozed(opts.snoozed, item.id, now)) return false
  if (opts.group && opts.group !== FILTER_ALL && inboxReasonKind(item) !== opts.group) return false
  if (opts.board && opts.board !== FILTER_ALL && item.board !== opts.board) return false
  const query = opts.search ? String(opts.search).trim().toLowerCase() : ''
  if (query) {
    const haystack = `${item.title || ''} ${item.id || ''} ${item.board || ''}`.toLowerCase()
    if (!haystack.includes(query)) return false
  }
  return true
}

// Groups the filtered list by reason, in API tier order; within a group the
// API order is preserved exactly.
function inboxGroupItems(items) {
  const groups = new Map()
  for (const item of items || []) {
    const kind = inboxReasonKind(item)
    if (!groups.has(kind)) groups.set(kind, [])
    groups.get(kind).push(item)
  }
  return INBOX_GROUP_ORDER
    .map(kind => ({ kind, items: groups.get(kind) || [] }))
    .filter(group => group.items.length > 0)
}

// One-line plain-text summary, built only from whitelisted fields (the API
// never exposes body/comments/payload, and this builder does not add them).
function inboxSummaryText(item, t) {
  const lines = [
    item.title || '',
    `${t('inboxFieldBoard')}: ${item.board} · ${t('inboxFieldId')}: ${item.id}`,
    `${t('inboxFieldAssignee')}: ${item.assignee || t('inboxUnassigned')}`,
    `${t('inboxFieldReason')}: ${inboxReasonLabel(item, t)}`,
    `${t('inboxFieldWaiting')}: ${fmtAge(item.waiting_age_s)}`
  ]
  if (item.impact_children > 0) lines.push(t('inboxUnblocks', item.impact_children))
  if (item.next_due) lines.push(`${t('inboxFieldDue')}: ${fmtStamp(item.next_due)}`)
  lines.push(`${t('inboxRecommended')}: ${inboxRecommendationText(item, t)}`)
  lines.push(t('inboxNoWriteNotice'))
  return lines.join('\n')
}
/* __INBOX_HELPERS_END__ */

// ── persisted view state (write-through) ──────────────────────────────────────

function usePersistedFilters() {
  const [boardSlug, setBoardSlugState] = useState(() => storage?.get(STORAGE_KEYS.boardSlug, '') ?? '')
  const [assignee, setAssigneeState] = useState(() => storage?.get(STORAGE_KEYS.assignee, FILTER_ALL) ?? FILTER_ALL)
  const [priority, setPriorityState] = useState(() => storage?.get(STORAGE_KEYS.priority, FILTER_ALL) ?? FILTER_ALL)
  const [alertMinutes, setAlertMinutesState] = useState(() =>
    readNumber(storage?.get(STORAGE_KEYS.alertMinutes, DEFAULT_ALERT_MINUTES), DEFAULT_ALERT_MINUTES, 1, 1440))
  const [showActivity, setShowActivityState] = useState(() => storage?.get(STORAGE_KEYS.showActivity, false) ?? false)
  const [showBots, setShowBotsState] = useState(() => storage?.get(STORAGE_KEYS.showBots, false) ?? false)
  const [view, setViewState] = useState(() => storage?.get(STORAGE_KEYS.view, VIEW_BOARD) ?? VIEW_BOARD)

  const setBoardSlug = value => {
    const next = value === BOARD_CURRENT ? '' : value
    setBoardSlugState(next)
    storage?.set(STORAGE_KEYS.boardSlug, next)
  }
  const setAssignee = value => {
    setAssigneeState(value)
    storage?.set(STORAGE_KEYS.assignee, value)
  }
  const setPriority = value => {
    setPriorityState(value)
    storage?.set(STORAGE_KEYS.priority, value)
  }
  const setAlertMinutes = value => {
    const next = readNumber(value, DEFAULT_ALERT_MINUTES, 1, 1440)
    setAlertMinutesState(next)
    storage?.set(STORAGE_KEYS.alertMinutes, next)
  }
  const setShowActivity = value => {
    setShowActivityState(value)
    storage?.set(STORAGE_KEYS.showActivity, value)
  }
  const setShowBots = value => {
    setShowBotsState(value)
    storage?.set(STORAGE_KEYS.showBots, value)
  }
  const setView = value => {
    const next = value === VIEW_BOTS || value === VIEW_DECIDE ? value : VIEW_BOARD
    setViewState(next)
    storage?.set(STORAGE_KEYS.view, next)
  }
  return { boardSlug, setBoardSlug, assignee, setAssignee, priority, setPriority, alertMinutes, setAlertMinutes, showActivity, setShowActivity, showBots, setShowBots, view, setView }
}

// ── queries ───────────────────────────────────────────────────────────────────

function useBoardsQuery(connectionId) {
  return useQuery({
    queryKey: [QUERY_ROOT, 'boards', connectionId ?? 'local'],
    queryFn: fetchBoards,
    staleTime: STALE_TIME_MS * 5,
    refetchInterval: BOARDS_REFETCH_MS,
    retry: 1
  })
}

function useBoardQuery(connectionId, boardSlug, enabled = true) {
  return useQuery({
    queryKey: [QUERY_ROOT, 'board', connectionId ?? 'local', boardSlug],
    queryFn: () => fetchBoard(boardSlug),
    enabled,
    staleTime: STALE_TIME_MS,
    refetchInterval: enabled ? BOARD_REFETCH_MS : false,
    retry: 1
  })
}

// The aggregate read: same cadence as a single board (15 s), never faster, so
// the all-boards view adds no polling pressure.
function useAllBoardsQuery(connectionId, enabled) {
  return useQuery({
    queryKey: [QUERY_ROOT, 'boards-aggregate', connectionId ?? 'local'],
    queryFn: fetchAllBoards,
    enabled,
    staleTime: STALE_TIME_MS,
    refetchInterval: enabled ? BOARD_REFETCH_MS : false,
    retry: 1
  })
}

function useTaskQuery(connectionId, boardSlug, taskId) {
  return useQuery({
    queryKey: [QUERY_ROOT, 'task', connectionId ?? 'local', boardSlug, taskId],
    queryFn: () => fetchTaskDetail(boardSlug, taskId),
    enabled: Boolean(taskId),
    staleTime: STALE_TIME_MS,
    refetchInterval: taskId ? TASK_REFETCH_MS : false,
    retry: 1
  })
}

function useBotsQuery(connectionId, enabled = true) {
  return useQuery({
    queryKey: [QUERY_ROOT, 'bots', connectionId ?? 'local'],
    queryFn: fetchBots,
    enabled,
    staleTime: STALE_TIME_MS,
    refetchInterval: enabled ? BOARD_REFETCH_MS : false,
    retry: 1
  })
}

// The 24 h aggregate feeds the Bots KPI strip: board cadence (15 s), no
// faster — it is an aggregate, not a per-card detail.
function useHistGlobalQuery(connectionId, enabled = true) {
  return useQuery({
    queryKey: [QUERY_ROOT, 'hist-global', connectionId ?? 'local'],
    queryFn: () => fetchHist('global', null, BOTS_WINDOW_24H, 5),
    enabled,
    staleTime: STALE_TIME_MS,
    refetchInterval: enabled ? BOARD_REFETCH_MS : false,
    retry: 1
  })
}

// The per-bot drawer runs on the existing 4 s detail cadence, mounted only
// while a drawer is open (enabled=false otherwise: no polling at all).
function useHistProfileQuery(connectionId, profile, window, enabled) {
  return useQuery({
    queryKey: [QUERY_ROOT, 'hist-profile', connectionId ?? 'local', profile || 'none', window],
    queryFn: () => fetchHist('profile', profile, window, 20, window === BOTS_WINDOW_24H ? 'hour' : 'day'),
    enabled: Boolean(profile) && enabled,
    staleTime: STALE_TIME_MS,
    refetchInterval: enabled ? DRAWER_REFETCH_MS : false,
    retry: 1
  })
}

// ── "À décider": the single GET, and the local snooze store ───────────────────
// No refetchInterval: the page already invalidates every QUERY_ROOT key on
// gateway events (10 s throttle) and the view offers an explicit refresh. A
// 60 s tick only advances the local snooze clock so an expired row comes back
// without any network call and without touching the Kanban card.
function fetchRoInbox() {
  return api(INBOX_ENDPOINT)
}

function useRoInboxQuery(connectionId, enabled) {
  return useQuery({
    queryKey: [QUERY_ROOT, 'ro-inbox', connectionId ?? 'local'],
    queryFn: fetchRoInbox,
    enabled,
    staleTime: STALE_TIME_MS,
    refetchInterval: false,
    retry: 1
  })
}

function readRoInboxSnoozes() {
  let parsed
  try {
    const raw = storage ? storage.get(INBOX_SNOOZE_KEY, null) : null
    if (!raw) return {}
    parsed = typeof raw === 'string' ? JSON.parse(raw) : raw
  } catch {
    return {}
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return {}
  const clean = {}
  for (const [id, until] of Object.entries(parsed)) {
    if (id && typeof until === 'number' && Number.isFinite(until)) clean[id] = until
  }
  return clean
}

function useRoInboxSnoozes() {
  const [snoozed, setSnoozed] = useState(readRoInboxSnoozes)
  const [now, setNow] = useState(() => Math.floor(Date.now() / 1000))

  useEffect(() => {
    const timer = setInterval(() => setNow(Math.floor(Date.now() / 1000)), 60000)
    return () => clearInterval(timer)
  }, [])

  // Read storage imperatively in the handler, never from a render closure.
  const snooze = (id, seconds) => {
    const next = inboxApplySnooze(readRoInboxSnoozes(), id, seconds, Math.floor(Date.now() / 1000))
    storage?.set(INBOX_SNOOZE_KEY, JSON.stringify(next))
    setSnoozed(next)
  }
  const unsnooze = id => {
    const next = inboxClearSnooze(readRoInboxSnoozes(), id)
    storage?.set(INBOX_SNOOZE_KEY, JSON.stringify(next))
    setSnoozed(next)
  }
  const unsnoozeAll = () => {
    storage?.set(INBOX_SNOOZE_KEY, JSON.stringify({}))
    setSnoozed({})
  }
  return { snoozed, now, snooze, unsnooze, unsnoozeAll }
}

// ── presentational pieces ─────────────────────────────────────────────────────

function Field({ label, children }) {
  // K4: the field is also a grid item in the detail's 2-column grid —
  // `min-w-0` on the item and `break-words` on the content let the track
  // stay minmax(0,1fr) instead of being forced wide by long tokens.
  return jsxs('div', { className: 'flex min-w-0 gap-2', children: [
    jsx('span', { className: 'w-24 shrink-0 text-(--ui-text-quaternary)', children: label }),
    jsx('div', { className: 'min-w-0 flex-1 break-words', children })
  ]})
}

function FilterSelect({ label, options, value, onValueChange, className }) {
  return jsxs(Select, { value, onValueChange, children: [
    jsx(SelectTrigger, {
      className: cn('h-7 max-w-[12rem] text-xs', className),
      'aria-label': label,
      children: jsx(SelectValue, { placeholder: label })
    }),
    jsx(SelectContent, {
      children: options.map(option =>
        jsx(SelectItem, { value: option.value, children: option.label }, `${label}:${option.value}`))
    })
  ]})
}

// Discreet model chip for a running card: text only (theme-quaternary), the
// source of the value rides the tooltip. The assignee line stays untouched.
function ModelTag({ task }) {
  const t = usePluginI18n(ID)
  const model = modelText(task, t)
  if (!model) return null
  return jsx(Tip, {
    label: `${t('modelTipLabel')} — ${model.tip}`,
    children: jsx('span', {
      className: 'truncate font-mono text-[0.65rem] text-(--ui-text-quaternary)',
      children: model.text
    })
  })
}

// The detail grid's field: same text and source tooltip, null for any lane
// that is not running (the card itself never shows a model there either).
function ModelField({ task }) {
  const t = usePluginI18n(ID)
  const model = modelText(task, t)
  if (!model) return null
  return jsx(Field, {
    label: t('fieldModel'),
    children: jsx(Tip, {
      label: model.tip,
      children: jsx('span', { className: 'font-mono text-[0.65rem]', children: model.text })
    })
  })
}

// The detail pane's activity field (K2): last heartbeat + relative freshness,
// or the explicit no-heartbeat state when the source has nothing yet, plus the
// detail-unavailable mention driven by the backend's explicit
// ``activity_detail_available`` boolean (false until a finer source — latest
// event / comment — exists). Only rendered for a RUNNING card while the
// switch is on; nothing when off.
function ActivityField({ task, now }) {
  const t = usePluginI18n(ID)
  const hb = task.last_heartbeat_at
  const fresh = hb && now ? fmtAge(Math.max(0, now - hb)) : null
  return jsx(Field, {
    label: t('fieldActivity'),
    children: jsxs('div', { className: 'flex flex-col gap-0.5', children: [
      jsx('span', { children: hb
        ? `${fmtStamp(hb)} · ${t('activityAgo', fresh)}`
        : jsx('span', { className: 'text-(--ui-text-quaternary)', children: t('activityNoHeartbeat') }) }),
      task.activity_detail_available === false
        ? jsx('span', { className: 'text-[0.65rem] text-(--ui-text-quaternary)', children: t('activityDetailUnavailable') })
        : null
    ] })
  })
}

function CardButton({ task, now, alertMinutes, selected, onSelect, showBoard, filters }) {
  const t = usePluginI18n(ID)
  const stale = isStaleRunning(task, now, alertMinutes)
  const secs = runSeconds(task, now)
  // The board badge only appears where a lane mixes boards (all-boards view),
  // so the single-board view stays uncluttered.
  const boardLabel = showBoard && task.board ? task.board : null
  return jsxs('button', {
    type: 'button',
    onClick: () => onSelect({ id: task.id, board: task.board || '' }),
    className: cn(
      'flex w-full flex-col gap-1 rounded-[5px] border border-(--ui-stroke-secondary) p-2 text-left transition-colors',
      'hover:bg-(--ui-control-hover-background)',
      selected && 'bg-(--ui-control-active-background)'
    ),
    children: [
      // K4: the card lives in a minmax(0,1fr) lane track — every unbreakable
      // flex child (task id, board/priority/stale badges, activity stamp) must
      // be able to shrink/clip instead of forcing the lane wider than its track.
      jsxs('div', { className: 'flex flex-wrap items-center gap-1.5', children: [
        jsx('span', { className: 'min-w-0 truncate font-mono text-[0.65rem] text-(--ui-text-quaternary)', children: task.id }),
        boardLabel
          ? jsx('span', { className: 'min-w-0 overflow-hidden', children: jsx(Badge, { size: 'xs', variant: 'outline', children: boardLabel }) })
          : null,
        task.priority > 0
          ? jsx('span', { className: 'min-w-0 overflow-hidden', children: jsx(Badge, { size: 'xs', variant: 'outline', children: `P${task.priority}` }) })
          : null,
        stale
          ? jsx('span', { className: 'min-w-0 overflow-hidden', children: jsxs(Badge, { size: 'xs', variant: 'warn', children: [
              jsx(Codicon, { name: 'clock', size: '0.7rem' }),
              fmtAge(secs)
            ] }) })
          : null
      ] }),
      jsx('div', { className: 'line-clamp-2 text-xs font-medium', children: task.title }),
      jsxs('div', { className: 'flex items-center gap-2 text-[0.65rem] text-(--ui-text-tertiary)', children: [
        jsx('span', { className: 'truncate', children: task.assignee || t('filterUnassigned') }),
        jsx('span', { className: 'shrink-0', children: fmtAge(task.age?.created_age_seconds) })
      ] }),
      // The effective model of the running worker (its source in the tooltip);
      // nothing is shown for any other lane.
      jsx(ModelTag, { task }),
      filters?.showActivity && task.last_heartbeat_at
        ? jsx('div', { className: 'mt-1 truncate text-[0.65rem] text-(--ui-text-tertiary)', children: [
            jsx(Codicon, { name: 'zap', size: '0.7rem' }),
            fmtStamp(task.last_heartbeat_at)
          ] })
        : null
    ] })
}

// The K2 activity panel: while the switch is on, one row per ACTIVE worker —
// task id, title, profile (assignee), last heartbeat with relative freshness —
// with an explicit empty state when nothing is running and an explicit
// no-heartbeat state per worker whose source has nothing yet. When the switch
// is off, MissionControlPage never renders this component at all.
function ActivityPanel({ runningCards, now }) {
  const t = usePluginI18n(ID)
  return jsxs('div', { className: 'rounded-[5px] border border-(--ui-stroke-secondary) p-1.5 text-[0.65rem]', children: [
    jsxs('div', { className: 'flex items-center gap-1 text-(--ui-text-tertiary)', children: [
      jsx(Codicon, { name: 'zap', size: '0.7rem' }),
      jsx('span', { children: t('activityPanelTitle') })
    ] }),
    runningCards.length === 0
      ? jsx('div', { className: 'px-1 text-(--ui-text-quaternary)', children: t('activityEmpty') })
      : jsx('div', { className: 'flex flex-col gap-1', children: runningCards.map(card => {
          const hb = card.last_heartbeat_at
          const fresh = hb && now ? fmtAge(Math.max(0, now - hb)) : null
          return jsxs('div', { className: 'flex flex-wrap items-center gap-2', children: [
            jsx('span', { className: 'font-mono text-(--ui-text-quaternary)', children: card.id }),
            jsx('span', { className: 'max-w-[14rem] truncate', children: card.title }),
            jsx('span', { className: 'shrink-0 text-(--ui-text-tertiary)', children: card.assignee || t('filterUnassigned') }),
            jsx('span', { className: 'shrink-0', children: hb
              ? `${fmtStamp(hb)} · ${t('activityAgo', fresh)}`
              : jsx('span', { className: 'text-(--ui-text-quaternary)', children: t('activityNoHeartbeat') }) })
          ] }, `${card.board || 'board'}:${card.id}`)
        }) })
  ] })
}

// `filters` rides through to CardButton (the per-card activity stamp reads
// `filters?.showActivity`): MissionControlPage passes it here (:790), and a
// dropped prop would crash every card render, switch on or off.
function LaneColumn({ lane, cards, now, alertMinutes, selected, onSelect, showBoard, filters }) {
  const t = usePluginI18n(ID)
  const staleCount = cards.filter(card => isStaleRunning(card, now, alertMinutes)).length
  // K4: the width comes from the parent grid track (minmax(0,1fr)) — no fixed
  // px width, `min-w-0` so the column can shrink below its content.
  return jsxs('div', { className: 'flex min-w-0 flex-col gap-1.5', children: [
    jsxs('div', { className: 'flex items-center gap-1.5 px-0.5', children: [
      jsx('span', { className: 'shrink-0 text-(--ui-text-tertiary)', children: lane.icon }),
      // The lane label stays identifiable when the track is narrow: it
      // truncates instead of forcing the lane wider than its track.
      jsx('span', { className: 'min-w-0 truncate text-xs font-medium', children: t(`lane.${lane.key}`) || lane.label }),
      jsx('span', { className: 'shrink-0 text-[0.65rem] text-(--ui-text-quaternary)', children: cards.length }),
      staleCount > 0
        ? jsx('span', { className: 'flex min-w-0 items-center gap-0.5 overflow-hidden text-[0.65rem] text-(--ui-yellow)', children: [
            jsx(Codicon, { name: 'alert', size: '0.7rem' }),
            staleCount
          ] })
        : null
    ] }),
    cards.length === 0
      ? jsx('div', { className: 'min-w-0 truncate px-1 text-[0.65rem] text-(--ui-text-quaternary)', children: t('laneEmpty') })
      : jsx('div', { className: 'flex flex-col gap-1.5', children: cards.map(card =>
          jsx(CardButton, {
            task: card,
            now,
            alertMinutes,
            selected: card.id === selected?.id && (card.board || '') === (selected?.board || ''),
            onSelect,
            showBoard,
            filters
          }, `${card.board || 'board'}:${card.id}`)) })
  ] })
}

function RunRow({ run }) {
  const t = usePluginI18n(ID)
  const outcomeVariant = run.outcome === 'completed'
    ? 'success'
    : run.outcome === 'failed' || run.outcome === 'timed_out'
      ? 'destructive'
      : 'outline'
  const links = Object.entries(run.links || {})
  return jsxs('div', { className: 'flex flex-col gap-1 rounded-[3px] bg-(--ui-bg-tertiary) p-1.5 text-[0.65rem]', children: [
    jsxs('div', { className: 'flex flex-wrap items-center gap-2', children: [
      jsx('span', { className: 'font-mono text-(--ui-text-tertiary)', children: `#${run.id}` }),
      jsx('span', { children: run.profile || '—' }),
      jsx(Badge, {
        size: 'xs',
        variant: run.outcome ? outcomeVariant : 'default',
        children: run.outcome ? `${run.status} → ${run.outcome}` : run.status
      }),
      jsxs('span', { className: 'text-(--ui-text-tertiary)', children: [
        fmtStamp(run.started_at), ' → ', fmtStamp(run.ended_at)
      ] })
    ] }),
    // A run that carries an explicit effective-model trace shows it (source:
    // its own metadata); runs without a trace keep no model line — a past
    // run's model is never reconstructed.
    run.effective_model
      ? jsx('div', { className: 'truncate font-mono text-(--ui-text-quaternary)', children: [
          `${t('modelTipLabel')}: `,
          run.effective_model,
          run.effective_provider ? ` · ${run.effective_provider}` : '',
          ` (${t('modelSourceRun')})`
        ] })
      : null,
    run.summary ? jsx('div', { className: 'whitespace-pre-wrap break-words', children: run.summary }) : null,
    run.error ? jsx('div', { className: 'whitespace-pre-wrap break-words text-(--ui-red)', children: run.error }) : null,
    links.length > 0
      ? jsx('div', { className: 'flex flex-col gap-1', children: links.map(([key, path]) =>
          jsxs('div', { className: 'flex items-center gap-2', children: [
            jsx('span', { className: 'shrink-0 text-(--ui-text-quaternary)', children: t(`runLink.${key}`) || key }),
            jsx('span', { className: 'min-w-0 flex-1 truncate font-mono text-(--ui-text-tertiary)', children: path }),
            jsx('button', {
              type: 'button',
              className: 'shrink-0 text-(--ui-accent) hover:underline',
              onClick: () => { void osDoor?.revealPath?.(path) },
              children: t('reveal')
            })
          ] }, key)) })
      : null
  ] })
}

function DetailPanel({ detail, isLoading, isError, error, onClose, onSelectCard, now, alertMinutes, showActivity }) {
  const t = usePluginI18n(ID)
  const queryClient = useQueryClient()

  if (isLoading) {
    return jsxs('div', { className: 'flex shrink-0 items-center gap-2 p-2 text-xs text-(--ui-text-tertiary)', children: [
      jsx(Skeleton, { className: 'h-3 w-40' }),
      jsx(Skeleton, { className: 'h-3 w-24' }),
      jsx('span', { children: t('loading') })
    ] })
  }
  if (isError) {
    return jsx('div', { className: 'shrink-0 p-2', children: jsx(ErrorState, {
      title: t('errorTitle'),
      description: `${errorText(error)} — ${t('detailGoneHint')}`,
      children: jsx('button', {
        type: 'button',
        className: 'text-xs text-(--ui-accent) hover:underline',
        onClick: () => { void queryClient.invalidateQueries({ queryKey: [QUERY_ROOT, 'task'] }) },
        children: t('refresh')
      })
    }) })
  }
  if (!detail || !detail.task) return null

  const task = detail.task
  const age = task.age || {}
  const stale = isStaleRunning(task, now, alertMinutes)
  const runs = detail.runs || []

  return jsxs('div', { className: 'flex shrink-0 flex-col gap-1.5 rounded-[5px] border border-(--ui-stroke-secondary) p-2', children: [
    jsxs('div', { className: 'flex flex-wrap items-center gap-2', children: [
      jsx('span', { className: 'text-xs font-medium', children: t('detailTitle') }),
      jsx('span', { className: 'font-mono text-[0.65rem] text-(--ui-text-quaternary)', children: task.id }),
      task.board
        ? jsx(Badge, { size: 'xs', variant: 'outline', children: task.board })
        : null,
      stale
        ? jsxs(Badge, { size: 'xs', variant: 'warn', children: [
            jsx(Codicon, { name: 'clock', size: '0.7rem' }),
            t('staleRunning', fmtAge(runSeconds(task, now)))
          ] })
        : null,
      jsx('div', { className: 'flex-1' }),
      jsx('button', {
        type: 'button',
        className: 'text-(--ui-text-tertiary) hover:text-foreground',
        'aria-label': t('close'),
        onClick: onClose,
        children: jsx(Codicon, { name: 'close', size: '0.9rem' })
      })
    ] }),
    jsxs('div', { className: 'grid gap-1 text-xs sm:grid-cols-2', children: [
      jsx(Field, { label: t('fieldTitle'), children: task.title }),
      jsx(Field, { label: t('fieldStatus'), children: jsx(Badge, {
        size: 'xs',
        variant: STATUS_BADGE_VARIANT[task.status] || 'outline',
        children: task.status
      }) }),
      jsx(Field, { label: t('fieldPriority'), children: String(task.priority ?? 0) }),
      jsx(Field, { label: t('fieldAssignee'), children: task.assignee || UNASSIGNED }),
      // Effective model of a RUNNING card (null on any other lane); the source
      // of the value rides the tooltip, as on the card itself.
      jsx(ModelField, { task }),
      // K2 activity: last heartbeat + freshness (or the explicit no-heartbeat
      // state) only for a RUNNING card, and only while the switch is on.
      task.status === 'running' && showActivity
        ? jsx(ActivityField, { task, now })
        : null,
      jsx(Field, { label: t('fieldAge'), children: [
        `${t('ageCreated')} ${fmtAge(age.created_age_seconds)} · `,
        `${t('ageStarted')} ${fmtAge(age.started_age_seconds)} · `,
        `${t('ageDuration')} ${fmtAge(age.time_to_complete_seconds)}`
      ] }),
      jsx(Field, { label: t('fieldWorkspace'), children: jsx('span', { className: 'font-mono text-[0.65rem] break-all', children: [
        task.workspace_kind || '—',
        task.workspace_path ? ` @ ${task.workspace_path}` : ''
      ] }) }),
      jsx(Field, { label: t('fieldParents'), children: (detail.parents || []).length
        ? jsx('span', { className: 'flex flex-col gap-0.5', children: detail.parents.map(parent =>
            jsxs('button', {
              type: 'button',
              className: 'text-left text-(--ui-accent) hover:underline',
              // Cross-board parents/children stay readable on their OWN board:
              // the click re-selects the card with the board tag it came with.
              onClick: () => onSelectCard({ id: parent.id, board: parent.board || task.board || '' }),
              children: [
                parent.id, ' · ', parent.title, ` (${parent.status})`,
                parent.board && parent.board !== task.board ? ` [${parent.board}]` : ''
              ]
            }, `${parent.board || 'board'}:${parent.id}`)) })
        : jsx('span', { className: 'text-(--ui-text-quaternary)', children: t('valueNone') }) }),
      jsx(Field, { label: t('fieldChildren'), children: (detail.children || []).length
        ? jsx('span', { className: 'flex flex-col gap-0.5', children: detail.children.map(child =>
            jsxs('button', {
              type: 'button',
              className: 'text-left text-(--ui-accent) hover:underline',
              onClick: () => onSelectCard({ id: child.id, board: child.board || task.board || '' }),
              children: [
                child.id, ' · ', child.title, ` (${child.status})`,
                child.board && child.board !== task.board ? ` [${child.board}]` : ''
              ]
            }, `${child.board || 'board'}:${child.id}`)) })
        : jsx('span', { className: 'text-(--ui-text-quaternary)', children: t('valueNone') }) })
    ] }),
    jsx(Field, { label: t('fieldSummary'), children: task.latest_summary
      ? jsx(ScrollArea, { className: 'max-h-28', children: jsx('div', { className: 'whitespace-pre-wrap pr-2 text-[0.65rem]', children: task.latest_summary }) })
      : jsx('span', { className: 'text-(--ui-text-quaternary)', children: t('valueNone') }) }),
    jsx(Field, { label: t('fieldRuns'), children: runs.length
      ? jsx('div', { className: 'flex flex-col gap-1', children: runs.map(run => jsx(RunRow, { run }, run.id)) })
      : jsx('span', { className: 'text-(--ui-text-quaternary)', children: t('noRuns') }) })
  ] })
}

// ── Bots view (v1.2) ───────────────────────────────────────────────────────────
// Presentation only: every value comes from the whitelisted /bots and /hist
// payloads. No canvas (SVG bars instead), no hardcoded colour, no secret and
// no raw error/log text is rendered.

const CAUSE_KEY = {
  wall_clock_timeout: 'botsCauseWallClockTimeout',
  iteration_budget: 'botsCauseIterationBudget',
  provider_degraded: 'botsCauseProviderDegraded',
  rate_limited_quota: 'botsCauseRateLimited',
  crashed: 'botsCauseCrashed',
  blocked: 'botsCauseBlocked',
  blocked_manual: 'botsCauseBlocked',
  spawn_failed: 'botsCauseSpawnFailed',
  reclaimed: 'botsCauseReclaimed',
  changes_requested: 'botsChangesRequested',
  unknown: 'botsCauseUnknown'
}

const OUTCOME_KEY = {
  completed: 'botsOutcomeCompleted',
  review_requested: 'botsOutcomeReviewRequested',
  changes_requested: 'botsOutcomeChangesRequested',
  blocked: 'botsOutcomeBlocked',
  crashed: 'botsOutcomeCrashed',
  timed_out: 'botsOutcomeTimedOut',
  rate_limited: 'botsOutcomeRateLimited',
  reclaimed: 'botsOutcomeReclaimed',
  gave_up: 'botsOutcomeGaveUp',
  spawn_failed: 'botsOutcomeSpawnFailed',
  in_flight: 'botsOutcomeInFlight',
  unknown: 'botsOutcomeUnknown'
}

const OUTCOME_VARIANT = {
  completed: 'success',
  review_requested: 'warn',
  changes_requested: 'warn',
  blocked: 'destructive',
  crashed: 'destructive',
  timed_out: 'destructive',
  rate_limited: 'destructive',
  spawn_failed: 'destructive',
  reclaimed: 'outline',
  gave_up: 'outline',
  in_flight: 'default',
  unknown: 'outline'
}

function bnum(value) {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

function fmtClock(seconds) {
  const total = bnum(seconds)
  if (total == null) return '—'
  const whole = Math.max(0, Math.floor(total))
  const h = Math.floor(whole / 3600)
  const m = Math.floor((whole % 3600) / 60)
  const s = whole % 60
  if (h > 0) return `${h} h ${String(m).padStart(2, '0')}`
  if (m > 0) return `${m} min ${String(s).padStart(2, '0')}`
  return `${s} s`
}

function fmtPct(rate) {
  const value = bnum(rate)
  if (value == null) return '—'
  return `${Math.round(value * 100)}%`
}

function outcomeText(outcome, t) {
  const key = OUTCOME_KEY[outcome]
  return (key && t(key)) || outcome || '—'
}

function outcomeVariant(outcome) {
  return OUTCOME_VARIANT[outcome] || 'outline'
}

function causeText(cause, t) {
  const key = CAUSE_KEY[cause]
  return (key && t(key)) || cause || '—'
}

// Effective model of an ACTIVE bot (payload: effective_model/provider/source);
// an idle bot shows the roster's configured model, never an invented one.
function botModel(bot, t) {
  const current = bot.current_task
  if (current && current.effective_model) {
    const source = current.model_source || 'unavailable'
    const sourceKey = { task_override: 'modelSourceOverride', run_metadata: 'modelSourceRun' }[source]
    const tip = source === 'profile_config'
      ? t('modelSourceProfile', bot.profile)
      : t(sourceKey || 'modelSourceMissing')
    return {
      text: current.effective_provider
        ? `${current.effective_model} · ${current.effective_provider}`
        : current.effective_model,
      tip
    }
  }
  if (bot.model) {
    return {
      text: bot.provider ? `${bot.model} · ${bot.provider}` : bot.model,
      tip: t('modelSourceProfile', bot.profile)
    }
  }
  return { text: t('botsNoModel'), tip: t('modelSourceMissing') }
}

function useTickingNow(active) {
  const [now, setNow] = useState(() => Math.floor(Date.now() / 1000))
  useEffect(() => {
    if (!active) return undefined
    setNow(Math.floor(Date.now() / 1000))
    // Purely visual: no request is issued here, the refetch cadence is unchanged.
    const timer = setInterval(() => setNow(Math.floor(Date.now() / 1000)), 1000)
    return () => clearInterval(timer)
  }, [active])
  return now
}

// Theme-coloured progress bar (SVG: no inline style, no hardcoded colour).
function Bar({ pct }) {
  const value = bnum(pct)
  const width = value == null ? 0 : Math.max(0, Math.min(100, value))
  return jsxs('svg', {
    viewBox: '0 0 100 4',
    preserveAspectRatio: 'none',
    className: 'h-1 w-full',
    'aria-hidden': true,
    children: [
      jsx('rect', { x: 0, y: 0, width: 100, height: 4, rx: 2, className: 'text-(--ui-stroke-secondary)', fill: 'currentColor' }),
      jsx('rect', { x: 0, y: 0, width, height: 4, rx: 2, className: 'text-(--ui-accent)', fill: 'currentColor' })
    ]
  })
}

// Mini bar chart from the whitelisted /hist series (SVG, theme colour via
// `currentColor`, so a single accent class themes every bar).
function SeriesBars({ points, valueKey, label, colorClass }) {
  const values = (points || []).map(point => Number(point && point[valueKey]) || 0)
  const max = values.reduce((best, value) => Math.max(best, value), 0)
  const count = Math.max(1, values.length)
  const slot = 100 / count
  const width = Math.max(1, slot * 0.72)
  const bars = values.map((value, index) => {
    const height = max > 0 ? Math.max(1, (value / max) * 30) : 1
    return jsx('rect', {
      x: +(slot * index + (slot - width) / 2).toFixed(3),
      y: +(32 - height).toFixed(3),
      width: +width.toFixed(3),
      height: +height.toFixed(3),
      fill: 'currentColor'
    }, `bar-${index}`)
  })
  return jsxs('svg', {
    viewBox: '0 0 100 32',
    preserveAspectRatio: 'none',
    className: `h-8 w-full ${colorClass || ''}`,
    role: 'img',
    'aria-label': label,
    children: bars
  })
}

function KpiCard({ label, value, note, tip }) {
  return jsxs('div', { className: 'flex min-w-0 flex-col gap-0.5 rounded-[5px] border border-(--ui-stroke-secondary) p-2', children: [
    jsx(Tip, { label: tip, children: jsx('span', {
      className: 'truncate text-[0.65rem] text-(--ui-text-tertiary)',
      children: label
    }) }),
    jsx('span', { className: 'text-sm font-medium tabular-nums', children: value }),
    note ? jsx('span', { className: 'truncate text-[0.6rem] text-(--ui-text-quaternary)', children: note }) : null
  ] })
}

// Live progress from the server clock, never a frozen snapshot: the server's
// elapsed/base fields are re-derived on every render between refetches, and
// progress_pct/heartbeat_age_s are only fallbacks when the base is missing.
function progressFor(current, elapsed) {
  if (!current) return null
  const cap = bnum(current.max_runtime_seconds)
  if (cap == null || cap <= 0) return bnum(current.progress_pct)
  if (elapsed == null) return bnum(current.progress_pct)
  return Math.max(0, Math.min(100, (elapsed / cap) * 100))
}

function heartbeatAgeFor(current, now) {
  if (!current) return null
  if (current.last_heartbeat_at != null && now != null && now > 0) {
    return Math.max(0, now - current.last_heartbeat_at)
  }
  return current.heartbeat_age_s != null ? current.heartbeat_age_s : null
}

function BotCard({ bot, now, selected, onSelect }) {
  const t = usePluginI18n(ID)
  const current = bot.current_task || null
  const model = botModel(bot, t)
  const elapsed = current
    ? (current.started_at != null ? Math.max(0, now - current.started_at) : bnum(current.elapsed_s))
    : null
  const cap = current ? bnum(current.max_runtime_seconds) : null
  const progress = current ? progressFor(current, elapsed) : null
  const overCap = cap != null && elapsed != null && cap > 0 && elapsed > cap
  const hbAge = current ? heartbeatAgeFor(current, now) : null
  const event = current && current.last_event ? current.last_event : null
  const statusCounts = (bot.history && bot.history.tasks_by_status) || {}
  const runs = bot.recent_runs || []
  const lastIssue = bot.last_issue || null
  const taskBits = Object.entries(statusCounts)
    .filter(([, count]) => Number(count) > 0)
    .slice(0, 6)
    .map(([status, count]) => `${status} ${count}`)

  return jsxs('button', {
    type: 'button',
    onClick: () => onSelect(bot.profile),
    'aria-pressed': selected,
    className: cn(
      'flex w-full flex-col gap-1.5 rounded-[5px] border p-2 text-left transition-colors',
      'hover:bg-(--ui-control-hover-background)',
      selected ? 'border-(--ui-accent)' : 'border-(--ui-stroke-secondary)'
    ),
    children: [
      jsxs('div', { className: 'flex flex-wrap items-center gap-1.5', children: [
        jsx('span', { className: 'min-w-0 truncate font-mono text-xs font-medium', children: bot.profile }),
        jsx(Badge, {
          size: 'xs',
          variant: current ? 'success' : 'outline',
          children: current ? t('botsStatusRunning') : t('botsStatusIdle')
        }),
        bot.gateway_running === false
          ? jsx(Badge, { size: 'xs', variant: 'outline', children: t('botsGatewayStopped') })
          : null
      ] }),
      model.tip
        ? jsx(Tip, { label: model.tip, children: jsx('span', {
          className: 'min-w-0 truncate font-mono text-[0.65rem] text-(--ui-text-tertiary)',
          children: model.text
        }) })
        : jsx('span', {
          className: 'min-w-0 truncate font-mono text-[0.65rem] text-(--ui-text-tertiary)',
          children: model.text
        }),
      current
        ? jsxs('div', { className: 'flex flex-col gap-1 rounded-[3px] bg-(--ui-bg-tertiary) p-1.5', children: [
          jsxs('div', { className: 'flex flex-wrap items-center gap-1.5', children: [
            jsx(Badge, { size: 'xs', variant: 'outline', children: current.board || '—' }),
            jsx('span', { className: 'min-w-0 truncate font-mono text-[0.65rem] text-(--ui-text-quaternary)', children: current.id }),
            jsx('span', { className: 'min-w-0 truncate text-[0.65rem]', children: current.title })
          ] }),
          jsxs('div', { className: 'flex flex-wrap items-center gap-2 text-[0.65rem] text-(--ui-text-tertiary)', children: [
            jsx('span', { children: `${t('botsElapsed')} ${fmtClock(elapsed)}` }),
            cap != null ? jsx('span', { children: `· ${t('botsOfCap')} ${fmtClock(cap)}` }) : null,
            overCap ? jsx(Badge, { size: 'xs', variant: 'warn', children: t('botsOverCap') }) : null
          ] }),
          progress != null
            ? jsxs('div', { className: 'flex flex-col gap-0.5', children: [
              jsx(Bar, { pct: progress }),
              jsx('span', { className: 'text-[0.6rem] text-(--ui-text-quaternary)', children: `${Math.round(progress)}%` })
            ] })
            : null,
          jsxs('div', { className: 'flex flex-wrap items-center gap-2 text-[0.6rem] text-(--ui-text-quaternary)', children: [
            jsx('span', {
              children: hbAge != null
                ? `${t('botsHeartbeat')} ${fmtAge(hbAge)} ${t('botsAgo')}`
                : `${t('botsHeartbeat')} ${t('botsNoHeartbeat')}`
            }),
            event
              ? jsx('span', { children: `· ${t('botsLastEvent')} ${event.kind} · ${fmtStamp(event.epoch)}` })
              : null
          ] })
        ] })
        : jsx('div', { className: 'flex flex-col gap-0.5', children: [
          jsx('span', { className: 'text-[0.65rem] text-(--ui-text-quaternary)', children: t('botsNoActiveTask') }),
          taskBits.length > 0
            ? jsx('span', { className: 'text-[0.6rem] text-(--ui-text-quaternary)', children: `${t('botsTasksLine')} ${taskBits.join(' · ')}` })
            : jsx('span', { className: 'text-[0.6rem] text-(--ui-text-quaternary)', children: t('botsNoTasks') })
        ] }),
      jsxs('div', { className: 'flex flex-wrap items-center gap-2 text-[0.6rem] text-(--ui-text-quaternary)', children: [
        jsx('span', { children: `${t('botsRecentRuns')} ${runs.length}` }),
        lastIssue
          ? jsx('span', {
            className: 'truncate',
            children: `· ${t('botsLastIssue')} ${lastIssue.task_id} · ${causeText(lastIssue.failure_class, t)}`
          })
          : null
      ] })
    ]
  }, bot.profile)
}

function RecentRunsList({ runs }) {
  const t = usePluginI18n(ID)
  if (!runs || runs.length === 0) {
    return jsx('div', { className: 'text-[0.65rem] text-(--ui-text-quaternary)', children: t('botsNoRecentRuns') })
  }
  return jsxs('div', { className: 'flex flex-col gap-1', children: runs.slice(0, 20).map(run => jsxs('div', {
    className: 'flex flex-wrap items-center gap-1.5 rounded-[3px] bg-(--ui-bg-tertiary) px-1.5 py-1 text-[0.65rem]',
    children: [
      jsx('span', {
        className: 'min-w-0 truncate font-mono text-(--ui-text-quaternary)',
        children: run.run_id != null ? `#${run.run_id}` : run.task_id
      }),
      jsx('span', { className: 'min-w-0 flex-1 truncate', children: run.title || run.task_id }),
      run.board
        ? jsx(Badge, { size: 'xs', variant: 'outline', children: run.board })
        : null,
      jsx(Badge, {
        size: 'xs',
        variant: outcomeVariant(run.outcome || run.status),
        children: outcomeText(run.outcome || run.status, t)
      }),
      jsx('span', {
        className: 'text-(--ui-text-tertiary)',
        children: run.duration_s != null ? fmtClock(run.duration_s) : (run.status === 'running' ? t('botsRunning') : '—')
      }),
      jsx('span', { className: 'text-(--ui-text-quaternary)', children: fmtStamp(run.started_at) }),
      run.failure_class
        ? jsx('span', { className: 'text-(--ui-red)', children: causeText(run.failure_class, t) })
        : null
    ]
  }, `${run.run_id ?? run.task_id}:${run.started_at}`)) })
}

function Stat({ label, value }) {
  return jsxs('div', { className: 'flex min-w-0 flex-col gap-0.5 rounded-[3px] bg-(--ui-bg-tertiary) px-1.5 py-1', children: [
    jsx('span', { className: 'text-[0.6rem] text-(--ui-text-quaternary)', children: label }),
    jsx('span', { className: 'text-xs font-medium tabular-nums', children: value })
  ] })
}

// Per-profile /hist block: totals, outcome rates, cause ranking with their
// last bounded example (task id + timestamp), and two theme-coloured series.
// Empty and error states are explicit per section; no raw error text beyond
// the generic backend error line.
function HistPanel({ data, isLoading, isError, error, histWindow, onWindowChange, onRetry }) {
  const t = usePluginI18n(ID)
  if (isLoading) {
    return jsxs('div', { className: 'flex flex-col gap-1.5 p-1', children: [
      jsx(Skeleton, { className: 'h-4 w-32' }),
      jsx(Skeleton, { className: 'h-16 w-full' }),
      jsx(Skeleton, { className: 'h-16 w-full' })
    ]})
  }
  if (isError) {
    return jsx(ErrorState, {
      title: t('botsHistErrorTitle'),
      description: `${errorStatus(error) || 'error'} — ${t('botsHistErrorHint')}`,
      children: jsx('button', {
        type: 'button',
        className: 'text-xs text-(--ui-accent) hover:underline',
        onClick: onRetry,
        children: t('refresh')
      })
    })
  }
  if (!data) return null

  const totals = data.totals || {}
  const outcomes = data.outcome_counts || {}
  const causes = data.failure_causes || []
  const points = (data.time_series && data.time_series.points) || []
  const quality = data.data_quality || {}
  const closed = Number(totals.closed_runs) || 0
  const outcomeEntries = Object.entries(outcomes).sort((a, b) => b[1] - a[1])
  const causeEntries = causes.slice(0, 8)
  const outcomeRows = outcomeEntries.map(([outcome, count]) => jsxs('span', {
    key: outcome,
    className: 'inline-flex items-center gap-1 text-[0.65rem]',
    children: [
      jsx(Badge, { size: 'xs', variant: outcomeVariant(outcome), children: outcomeText(outcome, t) }),
      jsx('span', { className: 'tabular-nums', children: String(count) }),
      jsx('span', { className: 'text-(--ui-text-quaternary)', children: `(${closed ? Math.round((count / closed) * 100) : 0}%)` })
    ]
  }))
  const causeRows = causeEntries.map(cause => jsxs('div', {
    key: cause.cause,
    className: 'flex flex-wrap items-baseline gap-x-2 gap-y-0.5 rounded-[3px] bg-(--ui-bg-tertiary) px-1.5 py-1',
    children: [
      jsx('span', { className: 'text-[0.65rem]', children: causeText(cause.cause, t) }),
      jsx('span', { className: 'text-[0.65rem] tabular-nums', children: `${cause.count} · ${Math.round((cause.share || 0) * 100)}%` }),
      cause.last
        ? jsx('span', {
          className: 'text-[0.6rem] text-(--ui-text-quaternary)',
          children: `${t('botsExample')} ${cause.last.task_id} · ${fmtStamp(cause.last.ended_at)}`
        })
        : null
    ]
  }))

  return jsxs('div', { className: 'flex flex-col gap-2', children: [
    jsxs('div', { className: 'flex flex-wrap items-center gap-2', children: [
      jsx('span', { className: 'text-xs font-medium', children: t('botsHistTitle') }),
      jsx(SegmentedControl, {
        value: histWindow,
        onChange: onWindowChange,
        options: [
          { id: BOTS_WINDOW_24H, label: t('botsWindow24h') },
          { id: BOTS_WINDOW_7D, label: t('botsWindow7d') }
        ]
      }),
      jsx('div', { className: 'flex-1' }),
      jsx('span', { className: 'text-[0.6rem] text-(--ui-text-quaternary)', children: data.generated_at || '—' })
    ]}),
    jsxs('div', { className: 'grid grid-cols-2 gap-1 sm:grid-cols-4', children: [
      jsx(Stat, { label: t('botsHistRuns'), value: String(totals.runs ?? 0) }),
      jsx(Stat, { label: t('botsHistClosed'), value: String(totals.closed_runs ?? 0) }),
      jsx(Stat, { label: t('botsHistSuccess'), value: fmtPct(totals.success_rate) }),
      jsx(Stat, { label: t('botsHistFailure'), value: fmtPct(totals.failure_rate) }),
      jsx(Stat, { label: t('botsHistWorkedTotal'), value: fmtClock(totals.worked_seconds_total) }),
      jsx(Stat, { label: t('botsHistMedian'), value: fmtClock(totals.worked_seconds_median) }),
      jsx(Stat, { label: t('botsHistP90'), value: fmtClock(totals.worked_seconds_p90) }),
      jsx(Stat, { label: t('botsHistInvalid'), value: String(totals.invalid_durations ?? 0) })
    ]}),
    totals.runs === 0
      ? jsx('div', { className: 'rounded-[3px] px-1 py-2 text-[0.65rem] text-(--ui-text-quaternary)', children: t('botsHistNoRuns') })
      : null,
    jsxs('div', { className: 'flex flex-col gap-1', children: [
      jsx('span', { className: 'text-[0.65rem] font-medium', children: t('botsHistOutcomes') }),
      outcomeEntries.length === 0
        ? jsx('span', { className: 'text-[0.6rem] text-(--ui-text-quaternary)', children: t('botsNoOutcomes') })
        : jsx('div', { className: 'flex flex-wrap gap-x-3 gap-y-1', children: outcomeRows })
    ]}),
    jsxs('div', { className: 'flex flex-col gap-1', children: [
      jsx('span', { className: 'text-[0.65rem] font-medium', children: t('botsHistCauses') }),
      causeEntries.length === 0
        ? jsx('span', { className: 'text-[0.6rem] text-(--ui-text-quaternary)', children: t('botsNoFailures') })
        : jsx('div', { className: 'flex flex-col gap-1', children: causeRows })
    ]}),
    points.length > 1
      ? jsxs('div', { className: 'flex flex-col gap-1', children: [
        jsx('span', { className: 'text-[0.65rem] font-medium', children: t('botsHistSeries') }),
        jsx(SeriesBars, { points, valueKey: 'runs', label: t('botsHistSeries'), colorClass: 'text-(--ui-accent)' }),
        jsx('span', { className: 'text-[0.65rem] font-medium', children: t('botsHistFailuresSeries') }),
        jsx(SeriesBars, { points, valueKey: 'failures', label: t('botsHistFailuresSeries'), colorClass: 'text-(--ui-red)' })
      ] })
      : null,
    jsxs('div', {
      className: 'flex flex-wrap gap-x-2 gap-y-0.5 border-t border-(--ui-stroke-secondary) pt-1 text-[0.6rem] text-(--ui-text-quaternary)',
      children: [
        jsx('span', { children: `${t('botsHistBoards')} ${(quality.boards_read || []).length}` }),
        jsx('span', { children: `${t('botsHistSkipped')} ${(quality.boards_skipped || []).length}` }),
        jsx('span', { children: `${t('botsHistRunsRead')} ${quality.runs_read ?? 0}` }),
        quality.duplicate_content ? jsx('span', { children: t('botsHistDuplicate') }) : null
      ]
    }),
    quality.duplicate_note
      ? jsx('div', { className: 'text-[0.6rem] text-(--ui-text-quaternary)', children: quality.duplicate_note })
      : null,
    Object.keys(quality.unavailable_signals || {}).length > 0
      ? jsx('div', { className: 'text-[0.6rem] text-(--ui-text-quaternary)', children: t('botsHistUnavailable') })
      : null
  ] })
}

function BotDrawer({ bot, isMissing, now, histWindow, onWindowChange, onClose, connectionId }) {
  const t = usePluginI18n(ID)
  const queryClient = useQueryClient()
  const hist = useHistProfileQuery(connectionId, bot ? bot.profile : null, histWindow, Boolean(bot))

  if (isMissing) {
    return jsx(EmptyState, {
      title: t('botsDrawerMissingTitle'),
      description: t('botsDrawerMissingHint')
    })
  }
  if (!bot) return null

  const current = bot.current_task || null
  const elapsed = current
    ? (current.started_at != null ? Math.max(0, now - current.started_at) : bnum(current.elapsed_s))
    : null
  const cap = current ? bnum(current.max_runtime_seconds) : null
  const progress = current ? progressFor(current, elapsed) : null
  const overCap = cap != null && elapsed != null && cap > 0 && elapsed > cap
  const hbAge = current ? heartbeatAgeFor(current, now) : null
  const event = current && current.last_event ? current.last_event : null
  const model = botModel(bot, t)
  const recentWindow = bot.recent_window || {}
  const recentRuns = bot.recent_runs || []
  const windowRuns = Object.values(recentWindow.runs_by_outcome || {})
    .reduce((sum, count) => sum + (Number(count) || 0), 0)

  return jsxs('div', { className: 'flex flex-col gap-2', children: [
    jsxs('div', { className: 'flex flex-wrap items-center gap-1.5', children: [
      jsx('span', { className: 'font-mono text-xs font-medium', children: bot.profile }),
      jsx(Badge, {
        size: 'xs',
        variant: current ? 'success' : 'outline',
        children: current ? t('botsStatusRunning') : t('botsStatusIdle')
      }),
      model.tip
        ? jsx(Tip, { label: model.tip, children: jsx('span', {
          className: 'min-w-0 truncate font-mono text-[0.65rem] text-(--ui-text-tertiary)',
          children: model.text
        }) })
        : null,
      jsx('div', { className: 'flex-1' }),
      jsx('button', {
        type: 'button',
        'aria-label': t('close'),
        className: 'text-(--ui-text-tertiary) hover:text-foreground',
        onClick: onClose,
        children: jsx(Codicon, { name: 'close', size: '0.9rem' })
      })
    ]}),
    current
      ? jsxs('div', { className: 'flex flex-col gap-1 rounded-[5px] border border-(--ui-stroke-secondary) p-2', children: [
        jsxs('div', { className: 'flex flex-wrap items-center gap-1.5', children: [
          jsx('span', { className: 'text-[0.65rem] font-medium', children: t('botsCurrentTask') }),
          jsx(Badge, { size: 'xs', variant: 'outline', children: current.board || '—' }),
          jsx('span', { className: 'font-mono text-[0.65rem] text-(--ui-text-quaternary)', children: current.id }),
          jsx('span', { className: 'min-w-0 truncate text-[0.65rem]', children: current.title })
        ]}),
        jsxs('div', { className: 'flex flex-wrap items-center gap-2 text-[0.65rem] text-(--ui-text-tertiary)', children: [
          jsx('span', { children: `${t('botsElapsed')} ${fmtClock(elapsed)}` }),
          cap != null ? jsx('span', { children: `· ${t('botsOfCap')} ${fmtClock(cap)}` }) : null,
          overCap ? jsx(Badge, { size: 'xs', variant: 'warn', children: t('botsOverCap') }) : null,
          jsx('span', { children: `· ${t('botsRun')} ${current.run_id ?? '—'}` })
        ]}),
        progress != null
          ? jsxs('div', { className: 'flex flex-col gap-0.5', children: [
            jsx(Bar, { pct: progress }),
            jsx('span', { className: 'text-[0.6rem] text-(--ui-text-quaternary)', children: `${Math.round(progress)}%` })
          ] })
          : null,
        jsxs('div', { className: 'flex flex-wrap items-center gap-2 text-[0.6rem] text-(--ui-text-quaternary)', children: [
          jsx('span', {
            children: hbAge != null
              ? `${t('botsHeartbeat')} ${fmtAge(hbAge)} ${t('botsAgo')}`
              : `${t('botsHeartbeat')} ${t('botsNoHeartbeat')}`
          }),
          event
            ? jsx('span', { children: `· ${t('botsLastEvent')} ${event.kind} · ${fmtStamp(event.epoch)}` })
            : null,
          current.model_source
            ? jsx('span', { children: `· ${t('botsModelSource')} ${current.model_source}` })
            : null
        ] })
      ] })
      : jsxs('div', { className: 'flex flex-col gap-1 rounded-[5px] border border-(--ui-stroke-secondary) p-2', children: [
        jsx('span', { className: 'text-[0.65rem]', children: t('botsNoActiveTask') }),
        jsxs('div', { className: 'grid grid-cols-2 gap-1 sm:grid-cols-3', children: [
          jsx(Stat, { label: t('botsRunsWindow'), value: String(windowRuns) }),
          jsx(Stat, { label: t('botsWorked'), value: fmtClock(recentWindow.worked_seconds_total) }),
          jsx(Stat, { label: t('botsMedian'), value: fmtClock(recentWindow.worked_seconds_median) })
        ] })
      ] }),
    jsxs('div', { className: 'flex flex-col gap-1', children: [
      jsxs('div', { className: 'flex items-center gap-1.5', children: [
        jsx('span', { className: 'text-[0.65rem] font-medium', children: t('botsHistoryTitle') }),
        jsx('span', { className: 'text-[0.6rem] text-(--ui-text-quaternary)', children: t('botsRecentRunsHint') })
      ]}),
      jsx(RecentRunsList, { runs: recentRuns })
    ]}),
    jsxs('div', { className: 'flex flex-col gap-1', children: [
      jsx('span', { className: 'text-[0.65rem] font-medium', children: t('botsHistTitle') }),
      jsx(HistPanel, {
        data: hist.data,
        isLoading: hist.isLoading,
        isError: hist.isError,
        error: hist.error,
        histWindow,
        onWindowChange: onWindowChange,
        onRetry: () => { void queryClient.invalidateQueries({ queryKey: [QUERY_ROOT, 'hist-profile'] }) }
      })
    ]})
  ] })
}

// Pure filter behind the list, the count and the empty state: one predicate,
// no duplicated conditions.
function filterBots(bots, { search, statusFilter, boardFilter }) {
  return bots.filter(bot => {
    if (statusFilter === BOTS_STATUS_ACTIVE && !bot.current_task) return false
    if (statusFilter === BOTS_STATUS_IDLE && bot.current_task) return false
    if (boardFilter !== BOTS_BOARD_ALL) {
      const boards = new Set([
        bot.current_task ? bot.current_task.board : null,
        ...(bot.recent_runs || []).map(run => run.board)
      ].filter(Boolean))
      if (!boards.has(boardFilter)) return false
    }
    const needle = search.trim().toLowerCase()
    if (needle) {
      const hay = [
        bot.profile,
        bot.model,
        bot.provider,
        bot.current_task ? bot.current_task.title : null,
        bot.current_task ? bot.current_task.id : null,
        bot.current_task ? bot.current_task.effective_model : null,
        bot.current_task ? bot.current_task.effective_provider : null,
        ...(bot.recent_runs || []).slice(0, 5).map(run => run.title)
      ].filter(Boolean).join(' ').toLowerCase()
      if (!hay.includes(needle)) return false
    }
    return true
  })
}

function BotsView({ connectionId }) {
  const t = usePluginI18n(ID)
  const queryClient = useQueryClient()
  const [search, setSearch] = useState('')
  const [statusFilter, setStatusFilter] = useState(BOTS_STATUS_ALL)
  const [boardFilter, setBoardFilter] = useState(BOTS_BOARD_ALL)
  const [selected, setSelected] = useState(null)
  const [histWindow, setHistWindow] = useState(BOTS_WINDOW_24H)
  const now = useTickingNow(true)

  const botsQuery = useBotsQuery(connectionId, true)
  const histQuery = useHistGlobalQuery(connectionId, true)
  const bots = botsQuery.data?.bots || []
  const boardErrors = botsQuery.data?.errors || []

  const boardOptions = [
    { value: BOTS_BOARD_ALL, label: t('filterAll') },
    ...[...new Set(bots.flatMap(bot => [
      bot.current_task ? bot.current_task.board : null,
      ...(bot.recent_runs || []).map(run => run.board)
    ]).filter(Boolean))].sort().map(board => ({ value: board, label: board }))
  ]

  const filtered = filterBots(bots, { search, statusFilter, boardFilter })

  const selectedBot = selected ? bots.find(bot => bot.profile === selected) : null
  const isMissing = Boolean(selected && !selectedBot && !botsQuery.isError)
  const outcomes = (histQuery.data && histQuery.data.outcome_counts) || {}
  const causes = (histQuery.data && histQuery.data.failure_causes) || []
  const completed = Number(outcomes.completed || 0)
  const failed = causes.reduce((sum, cause) => sum + (Number(cause.count) || 0), 0)
  const timeouts = Number((causes.find(cause => cause.cause === 'wall_clock_timeout') || {}).count || 0)
  const activeCount = bots.filter(bot => bot.current_task).length
  const cardGrid = jsx('div', {
    className: 'grid gap-2 sm:grid-cols-2',
    children: filtered.map(bot => jsx(BotCard, { key: bot.profile, bot, now, selected: selected === bot.profile, onSelect: setSelected }))
  })

  const kpis = [
    { key: 'active', label: t('botsKpiActive'), value: String(activeCount), note: t('botsKpiRosterNote', bots.length), tip: t('botsKpiTipActive') },
    { key: 'completed', label: t('botsKpiCompleted'), value: histQuery.isError ? '—' : String(completed), note: t('botsKpiWindowNote', BOTS_WINDOW_24H), tip: t('botsKpiTipCompleted') },
    { key: 'failed', label: t('botsKpiFailed'), value: histQuery.isError ? '—' : String(failed), note: t('botsKpiWindowNote', BOTS_WINDOW_24H), tip: t('botsKpiTipFailed') },
    { key: 'timeouts', label: t('botsKpiTimeouts'), value: histQuery.isError ? '—' : String(timeouts), note: t('botsKpiWindowNote', BOTS_WINDOW_24H), tip: t('botsKpiTipTimeouts') }
  ]

  const refresh = () => {
    void queryClient.invalidateQueries({ queryKey: [QUERY_ROOT, 'bots'] })
    void queryClient.invalidateQueries({ queryKey: [QUERY_ROOT, 'hist-global'] })
  }

  if (botsQuery.isLoading) {
    return jsxs('div', { className: 'flex min-h-0 flex-1 flex-col gap-2', children: [
      jsx(Skeleton, { className: 'h-8 w-full' }),
      jsx('div', { className: 'grid gap-2 sm:grid-cols-2 lg:grid-cols-3', children: [0, 1, 2, 3, 4, 5].map(index => jsx(Skeleton, { className: 'h-32' }, `s-${index}`)) })
    ]})
  }
  if (botsQuery.isError) {
    return jsx('div', { className: 'p-2', children: jsx(ErrorState, {
      title: t('botsErrorTitle'),
      description: `${errorStatus(botsQuery.error)} — ${t('botsErrorHint')}`,
      children: jsx('button', {
        type: 'button',
        className: 'text-xs text-(--ui-accent) hover:underline',
        onClick: refresh,
        children: t('refresh')
      })
    })})
  }

  return jsxs('div', { className: 'flex min-h-0 flex-1 flex-col gap-2', children: [
    jsxs('div', { className: 'flex flex-wrap items-center gap-2', children: [
      jsx('div', { className: 'max-w-[16rem]', children: jsx(SearchField, {
        value: search,
        onChange: setSearch,
        placeholder: t('botsFilterSearch')
      }) }),
      jsx(FilterSelect, {
        label: t('botsFilterStatus'),
        options: [
          { value: BOTS_STATUS_ALL, label: t('filterAll') },
          { value: BOTS_STATUS_ACTIVE, label: t('botsStatusActive') },
          { value: BOTS_STATUS_IDLE, label: t('botsStatusIdle') }
        ],
        value: statusFilter,
        onValueChange: setStatusFilter
      }),
      jsx(FilterSelect, {
        label: t('botsFilterBoard'),
        options: boardOptions,
        value: boardFilter,
        onValueChange: setBoardFilter
      }),
      jsx('div', { className: 'flex-1' }),
      jsx('span', { className: 'text-[0.65rem] text-(--ui-text-quaternary)', children: `${bots.length} · ${filtered.length}` }),
      jsx('button', {
        type: 'button',
        className: 'text-[0.65rem] text-(--ui-accent) hover:underline',
        onClick: refresh,
        children: t('refresh')
      })
    ]}),
    boardErrors.length > 0
      ? jsxs('div', { className: 'flex flex-wrap items-center gap-2 rounded-[5px] border border-(--ui-stroke-secondary) p-1.5 text-[0.65rem] text-(--ui-yellow)', children: [
        jsx(Codicon, { name: 'warning', size: '0.7rem' }),
        jsx('span', { children: t('botsBoardErrorsPartial', boardErrors.length) }),
        jsx('span', { className: 'text-(--ui-text-tertiary)', children: boardErrors.map(entry => entry.slug).join(', ') })
      ] })
      : null,
    jsx('div', { className: 'grid grid-cols-2 gap-2 lg:grid-cols-4', children: kpis.map(kpi => jsx(KpiCard, {
      key: kpi.key,
      label: kpi.label,
      value: kpi.value,
      note: kpi.note,
      tip: kpi.tip
    })) }),
    histQuery.isError
      ? jsx('div', { className: 'text-[0.65rem] text-(--ui-yellow)', children: t('botsKpiHistError') })
      : null,
    jsxs('div', { className: 'grid min-h-0 flex-1 gap-2 lg:grid-cols-2', children: [
      jsx('div', { className: 'flex min-h-0 flex-col gap-1', children: bots.length === 0
        ? jsx(EmptyState, { title: t('botsEmptyTitle'), description: t('botsEmptyHint') })
        : filtered.length === 0
          ? jsx(EmptyState, { title: t('botsEmptyFilteredTitle'), description: t('botsEmptyFilteredHint') })
          : jsx(ScrollArea, { className: 'min-h-0 flex-1', children: cardGrid })
      }),
      selected
        ? jsx(ScrollArea, { className: 'min-h-0', children: jsx(BotDrawer, { bot: selectedBot || null, isMissing, now, histWindow, onWindowChange: setHistWindow, onClose: () => setSelected(null), connectionId }) })
        : jsx('div', { className: 'flex min-h-0 items-center justify-center rounded-[5px] border border-dashed border-(--ui-stroke-secondary) text-[0.65rem] text-(--ui-text-quaternary)', children: t('botsDrawerHint') })
    ]})
  ]})
}

// ── the page ──────────────────────────────────────────────────────────────────

// ── "À décider" row ───────────────────────────────────────────────────────────

function InboxRow({ item, now, snoozed, snooze, unsnooze, snoozeOpen, onToggleSnooze }) {
  const t = usePluginI18n(ID)
  const [copyState, setCopyState] = useState('idle')
  const [fallback, setFallback] = useState('')
  const snoozedUntil = inboxSnoozeUntil(snoozed, item.id)
  const isSnoozed = snoozedUntil !== null && snoozedUntil > now
  const summary = inboxSummaryText(item, t)

  const onCopy = async () => {
    try {
      if (typeof navigator !== 'undefined' && navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(summary)
        setCopyState('copied')
        return
      }
    } catch {
      // Clipboard refused: show the exact same text in a selectable field.
    }
    setFallback(summary)
    setCopyState('failed')
  }

  return jsxs('div', {
    className: 'rounded-[5px] border border-(--ui-stroke-secondary) p-2',
    'data-inbox-row': 'true',
    'data-inbox-id': item.id,
    'data-inbox-kind': inboxReasonKind(item)
  , children: [
    jsxs('div', { className: 'flex min-w-0 items-start gap-2' , children: [
      jsxs('div', { className: 'min-w-0 flex-1' , children: [
        jsx('div', { className: 'line-clamp-2 text-xs font-medium', children: item.title || t('inboxUntitled') }),
        jsxs('div', { className: 'mt-1 flex flex-wrap items-center gap-1.5 text-[0.65rem] text-(--ui-text-tertiary)' , children: [
          jsx(Badge, { size: 'xs', variant: 'outline', children: item.board }),
          jsx('span', { children: item.assignee || t('inboxUnassigned') }),
          jsx('span', { className: 'text-(--ui-text-quaternary)', children: '·' }),
          jsx('span', { children: item.status || '—' }),
          item.priority > 0 ? jsx('span', { children: `P${item.priority}` }) : null,
          jsx('span', { className: 'text-(--ui-text-quaternary)', children: '·' }),
          jsx('span', { children: t('inboxWaitingSince', fmtAge(item.waiting_age_s)) })
        ] }),
        jsxs('div', { className: 'mt-1 flex flex-wrap items-center gap-1.5 text-[0.65rem]' , children: [
          jsx('span', { className: 'font-medium text-(--ui-text-secondary)', children: inboxReasonLabel(item, t) }),
          item.impact_children > 0 ? jsx('span', { children: t('inboxUnblocks', item.impact_children) }) : null,
          item.parents_open > 0 ? jsx('span', { children: t('inboxBlockedByParents', item.parents_open) }) : null,
          item.failure_class ? jsx('span', { children: t('inboxFailure', item.failure_class) }) : null,
          item.next_due ? jsx('span', { children: t('inboxDue', fmtStamp(item.next_due)) }) : null
        ] }),
        jsxs('div', { className: 'mt-1 text-[0.65rem] text-(--ui-text-secondary)' , children: [
          jsx('span', { className: 'text-(--ui-text-quaternary)', children: `${t('inboxRecommended')}: ` }),
          inboxRecommendationText(item, t)
        ] }),
        isSnoozed ? jsxs('div', { className: 'mt-1 flex flex-wrap items-center gap-1.5 text-[0.65rem] text-(--ui-text-tertiary)' , children: [
          jsx(Codicon, { name: 'clock', size: '0.7rem' }),
          jsx('span', { children: t('inboxSnoozed', fmtStamp(snoozedUntil)) }),
          jsx('button', { type: 'button', className: INBOX_TEXT_BUTTON_CLASS, onClick: () => unsnooze(item.id) }, t('inboxUnsnooze'))
        ] }) : null
      ] }),
      jsxs('div', { className: 'flex shrink-0 flex-col items-end gap-1' , children: [
        jsx(Tip, { label: t('inboxCopyTip'), children: jsx('button', {
          type: 'button',
          className: INBOX_BUTTON_CLASS,
          onClick: onCopy,
          'data-inbox-action': 'copy'
        }, copyState === 'copied' ? t('inboxCopied') : t('inboxCopy')) }),
        copyState === 'failed'
          ? jsx('span', { className: 'text-[0.6rem] text-(--ui-red)', children: t('inboxCopyFailed') })
          : null,
        jsx(Tip, { label: t('inboxSnoozeTip'), children: jsx('button', {
          type: 'button',
          className: INBOX_BUTTON_CLASS,
          onClick: onToggleSnooze,
          'aria-expanded': String(snoozeOpen),
          'data-inbox-action': 'snooze'
        }, snoozedUntil ? t('inboxChangeSnooze') : t('inboxSnooze')) })
      ] })
    ] }),
    copyState === 'failed'
      ? jsx('textarea', {
          readOnly: true,
          value: fallback,
          className: 'mt-2 w-full rounded-[3px] border border-(--ui-stroke-secondary) p-1.5 text-[0.65rem]',
          'aria-label': t('inboxCopyFailed')
        })
      : null,
    snoozeOpen
      ? jsxs('div', {
          className: 'mt-2 flex flex-wrap items-center gap-1.5',
          role: 'group',
          'aria-label': t('inboxSnoozeTitle')
        , children: [
          ...INBOX_SNOOZE_PRESETS.map(preset => jsx('button', {
            key: preset.seconds,
            type: 'button',
            className: INBOX_BUTTON_CLASS,
            onClick: () => { snooze(item.id, preset.seconds); onToggleSnooze() }
          }, t(preset.labelKey))),
          jsx('span', { className: 'text-[0.6rem] text-(--ui-text-quaternary)', children: t('inboxSnoozeHint') }),
          jsx('button', { type: 'button', className: INBOX_TEXT_BUTTON_CLASS, onClick: onToggleSnooze }, t('inboxSnoozeDismiss'))
        ] })
      : null
  ] })
}

// ── "À décider" view ───────────────────────────────────────────────────────────
// Read-only by construction: one GET, copy + local snooze only. No button can
// complete/delete/reassign/unblock a card, and no write endpoint is called.

function DecideView({ connectionId }) {
  const t = usePluginI18n(ID)
  const query = useRoInboxQuery(connectionId, true)
  const snooze = useRoInboxSnoozes()
  const [search, setSearch] = useState('')
  const [groupFilter, setGroupFilter] = useState(FILTER_ALL)
  const [boardFilter, setBoardFilter] = useState(FILTER_ALL)
  const [hideSnoozed, setHideSnoozed] = useState(() => inboxReadFlag(storage, INBOX_HIDE_SNOOZED_KEY, true))
  const [technicalOpen, setTechnicalOpen] = useState(false)
  const [snoozeFor, setSnoozeFor] = useState(null)

  const data = query.data
  const items = Array.isArray(data && data.items) ? data.items : []
  const errors = Array.isArray(data && data.errors) ? data.errors : []
  const actionable = data && data.counts && typeof data.counts.actionable === 'number'
    ? data.counts.actionable
    : items.filter(item => item.actionable).length
  const humanCount = items.filter(item => INBOX_REASON_KINDS.includes(inboxReasonKind(item))).length
  // A blocked card with no block_kind lands in `other`: visible, not actionable.
  // Name it in the headline so "0 actionable" never reads like "nothing to do".
  const otherCount = items.filter(item => inboxReasonKind(item) === 'other').length

  const boards = [...new Set(items.map(item => item.board).filter(Boolean))].sort((a, b) => a.localeCompare(b))
  const visible = items.filter(item => inboxMatchesFilters(item, {
    search,
    group: groupFilter,
    board: boardFilter,
    hideSnoozed,
    snoozed: snooze.snoozed,
    now: snooze.now
  }))
  const groups = inboxGroupItems(visible)
  // Snoozed rows are hidden by default: the card leaves this queue locally and
  // comes back when its deadline passes (60 s tick, no network, no Kanban write).
  const snoozedCount = inboxSnoozedItems(items, snooze.snoozed, snooze.now).length
  const hiddenSnoozed = hideSnoozed ? snoozedCount : 0
  const technical = groups.find(group => group.kind === 'technical_blocked')
  const showTechnical = Boolean(technical) && (technicalOpen || groupFilter === 'technical_blocked')
  const visibleGroups = groups.filter(group => group.kind !== 'technical_blocked' || showTechnical)

  const groupOptions = [
    { value: FILTER_ALL, label: t('inboxGroupAll') },
    ...INBOX_REASON_KINDS.map(kind => ({
      value: kind,
      label: `${t(`inboxGroup.${kind}`)} (${items.filter(item => inboxReasonKind(item) === kind).length})`
    })),
    {
      value: 'technical_blocked',
      label: `${t('inboxGroup.technical_blocked')} (${items.filter(item => inboxReasonKind(item) === 'technical_blocked').length})`
    },
    {
      value: 'other',
      label: `${t('inboxGroup.other')} (${otherCount})`
    }
  ]
  const boardOptions = [
    { value: FILTER_ALL, label: t('inboxFilterAll') },
    ...boards.map(board => ({ value: board, label: board }))
  ]
  const unreadable = errors.map(entry => entry && entry.board).filter(Boolean)
  const failed = Boolean(query.isError) || (Boolean(data && data.all_failed) && items.length === 0)
  const onRetry = () => { void query.refetch() }
  const toggleSnooze = item => {
    const key = `${item.board}:${item.id}`
    setSnoozeFor(current => (current === key ? null : key))
  }

  return jsxs('div', { className: 'flex min-h-0 flex-1 flex-col gap-2', 'data-inbox-view': 'true' , children: [
    jsxs('div', { className: 'flex flex-wrap items-center gap-2' , children: [
      jsx('span', { className: 'text-sm font-medium', children: t('inboxViewTitle') }),
      jsx(Badge, { size: 'xs', variant: actionable > 0 ? 'default' : 'outline', children: String(actionable) }),
      jsx('span', { className: 'text-[0.65rem] text-(--ui-text-quaternary)', children: t('inboxActionableCount', actionable) }),
      jsx('span', { className: 'text-[0.65rem] text-(--ui-text-tertiary)', children: t('inboxViewSubtitle') }),
      actionable === 0 && items.length > 0
        ? jsx('span', {
            className: 'text-[0.65rem] text-(--ui-text-tertiary)',
            children: `${humanCount === 0 ? t('inboxNoActionable', items.length) : t('inboxNothingActionable')}${otherCount > 0 ? ` · ${t('inboxToSort', otherCount)}` : ''}`
          })
        : null,
      jsx('div', { className: 'flex-1' }),
      jsx(Tip, { label: t('inboxSortTip'), children: jsx('button', {
        type: 'button',
        className: INBOX_TEXT_BUTTON_CLASS,
        onClick: onRetry,
        'data-inbox-action': 'refresh'
      }, t('inboxRefresh')) })
    ] }),
    jsxs('div', { className: 'flex flex-wrap items-center gap-2' , children: [
      jsx(SearchField, {
        value: search,
        placeholder: t('inboxFilterSearch'),
        onChange: event => setSearch(event.target.value)
      }),
      jsx(FilterSelect, { label: t('inboxFilterGroup'), options: groupOptions, value: groupFilter, onValueChange: setGroupFilter }),
      jsx(FilterSelect, { label: t('inboxFilterBoard'), options: boardOptions, value: boardFilter, onValueChange: setBoardFilter }),
      jsx('label', { className: 'flex items-center gap-1 text-[0.65rem] text-(--ui-text-tertiary)' , children: [
        jsx('input', {
          type: 'checkbox',
          checked: hideSnoozed,
          onChange: event => {
            setHideSnoozed(event.target.checked)
            storage?.set(INBOX_HIDE_SNOOZED_KEY, event.target.checked)
          },
          className: 'h-4 w-4 accent-(--ui-accent)'
        }),
        jsx('span', { children: t('inboxHideSnoozed') })
      ] })
    ] }),
    hiddenSnoozed > 0
      ? jsxs('div', {
          className: 'flex flex-wrap items-center gap-2 rounded-[5px] border border-(--ui-stroke-secondary) p-1.5 text-[0.65rem] text-(--ui-text-tertiary)',
          role: 'status'
        , children: [
          jsx(Codicon, { name: 'clock', size: '0.7rem' }),
          jsx('span', { children: t('inboxSnoozedHidden', hiddenSnoozed) }),
          jsx('button', {
            type: 'button',
            className: INBOX_TEXT_BUTTON_CLASS,
            onClick: () => setHideSnoozed(false)
          }, t('inboxShowSnoozed')),
          jsx('button', {
            type: 'button',
            className: INBOX_TEXT_BUTTON_CLASS,
            onClick: () => snooze.unsnoozeAll()
          }, t('inboxClearSnoozes'))
        ] })
      : null,
    // Partial board errors warn even when the queue itself is empty (an
    // unreadable board can hide a real decision); the all-failed path stays on
    // the generic ErrorState below, which never names boards — like the Bots banner.
    unreadable.length > 0 && !failed
      ? jsxs('div', {
          className: 'flex flex-wrap items-center gap-2 rounded-[5px] border border-(--ui-stroke-secondary) p-1.5 text-[0.65rem] text-(--ui-red)',
          role: 'status'
        , children: [
          jsx(Codicon, { name: 'warning', size: '0.7rem' }),
          jsx('span', { children: t('inboxBoardsUnreadable', unreadable.length) }),
          jsx('span', { className: 'text-(--ui-text-tertiary)', children: unreadable.join(', ') })
        ] })
      : null,
    failed
      ? jsx(ErrorState, {
          title: t('inboxErrorTitle'),
          description: `${data && data.all_failed ? t('inboxAllBoardsFailed') : errorStatus(query.error)} — ${t('inboxErrorHint')}`,
          children: jsx('button', { type: 'button', className: INBOX_TEXT_BUTTON_CLASS, onClick: onRetry }, t('inboxRefresh'))
        })
      : null,
    !failed && query.isLoading && !data
      ? jsx(Skeleton, { className: 'h-24' }, t('inboxLoading'))
      : null,
    !failed && !query.isLoading && items.length === 0
      ? jsx(EmptyState, { title: t('inboxEmptyTitle'), description: t('inboxEmptyHint') })
      : null,
    !failed && items.length > 0 && visible.length === 0
      ? jsx(EmptyState, { title: t('inboxFilteredEmptyTitle'), description: t('inboxFilteredEmptyHint') })
      : null,
    !failed && visible.length > 0
      ? jsx(ScrollArea, { className: 'min-h-0 flex-1', children: jsxs('div', { className: 'flex flex-col gap-2' , children: [
          ...visibleGroups.map(group => {
            if (group.kind === 'technical_blocked') {
              return jsxs('div', { className: 'flex flex-col gap-1', key: group.kind , children: [
                jsxs('div', { className: 'flex flex-wrap items-center gap-2' , children: [
                  jsx('span', { className: 'text-xs font-medium', children: t('inboxGroup.technical_blocked') }),
                  jsx(Badge, { size: 'xs', variant: 'outline', children: String(group.items.length) }),
                  jsx('span', { className: 'flex-1' }),
                  jsx('button', {
                    type: 'button',
                    className: INBOX_TEXT_BUTTON_CLASS,
                    'aria-expanded': String(showTechnical),
                    'data-inbox-action': 'technical-toggle',
                    onClick: () => setTechnicalOpen(open => !open)
                  }, showTechnical ? t('inboxTechnicalHide') : t('inboxTechnicalToggle', group.items.length))
                ] }),
                showTechnical
                  ? jsxs('div', { className: 'flex flex-col gap-1.5' , children: [
                      ...group.items.map(item => jsx(InboxRow, {
                        key: `${item.board}:${item.id}`,
                        item,
                        now: snooze.now,
                        snoozed: snooze.snoozed,
                        snooze: snooze.snooze,
                        unsnooze: snooze.unsnooze,
                        snoozeOpen: snoozeFor === `${item.board}:${item.id}`,
                        onToggleSnooze: () => toggleSnooze(item)
                      }, `${item.board}:${item.id}`))
                    ] })
                  : null
              ] })
            }
            return jsxs('div', { className: 'flex flex-col gap-1', key: group.kind , children: [
              jsxs('div', { className: 'flex flex-wrap items-center gap-2' , children: [
                jsx('span', { className: 'text-xs font-medium', children: inboxGroupTitle(group.kind, t) }),
                jsx(Badge, { size: 'xs', variant: 'outline', children: String(group.items.length) }),
                jsx('span', { className: 'flex-1' }),
                jsx(Tip, { label: t('inboxSortTip'), children: jsx('span', {
                  className: 'text-[0.6rem] text-(--ui-text-quaternary)',
                  children: t('inboxSortedHint')
                }) })
              ] }),
              jsxs('div', { className: 'flex flex-col gap-1.5' , children: [
                ...group.items.map(item => jsx(InboxRow, {
                  key: `${item.board}:${item.id}`,
                  item,
                  now: snooze.now,
                  snoozed: snooze.snoozed,
                  snooze: snooze.snooze,
                  unsnooze: snooze.unsnooze,
                  snoozeOpen: snoozeFor === `${item.board}:${item.id}`,
                  onToggleSnooze: () => toggleSnooze(item)
                }, `${item.board}:${item.id}`))
              ] })
            ] })
          })
        ] })})
      : null
  ] })
}

function MissionControlPage() {
  const t = usePluginI18n(ID)
  const connectionId = useValue(host.state.connectionId)
  const filters = usePersistedFilters()
  const isBotsView = filters.view === VIEW_BOTS
  const isDecideView = filters.view === VIEW_DECIDE
  // The selected card remembers the board it came from, so its detail — and
  // every parent/child click after it — is read from that board, not from
  // whatever the board selector happens to show.
  const [selected, setSelected] = useState(null)

  const allBoards = filters.boardSlug === BOARD_ALL
  const boardsQuery = useBoardsQuery(connectionId)
  // Board reads are disabled while the Bots or "À décider" view is mounted:
  // no polling pressure from the views at once, and each owns its endpoints.
  const boardEnabled = !isBotsView && !isDecideView
  const boardQuery = useBoardQuery(connectionId, filters.boardSlug, !allBoards && boardEnabled)
  const allBoardsQuery = useAllBoardsQuery(connectionId, allBoards && boardEnabled)
  const selectedId = selected?.id ?? null
  const taskQuery = useTaskQuery(connectionId, selected?.board ?? '', boardEnabled ? selectedId : null)

  const board = boardQuery.data
  const aggregate = allBoardsQuery.data
  const allErrors = aggregate?.errors || []
  // GET /boards now isolates unreadable boards and names them in `errors`.
  // The switcher must show them even in the single-board view, otherwise a
  // broken board silently disappears from the options.
  const boardListErrors = boardsQuery.data?.errors || []
  const visibleErrors = allBoards ? allErrors : boardListErrors
  const everyBoardUnreadable = !allBoards && Boolean(boardsQuery.data)
    && (boardsQuery.data?.boards || []).length === 0 && boardListErrors.length > 0
  const now = (allBoards ? aggregate?.now : board?.now) ?? Math.floor(Date.now() / 1000)

  // Merged lanes: the same 8 canonical keys, cards from every readable board
  // appended in the aggregate's deterministic (slug) order. Filters apply to
  // the whole merged set, exactly as they do on a single board.
  const lanes = (allBoards
    ? LANES.map(lane => ({
        ...lane,
        tasks: (aggregate?.boards || []).flatMap(entry =>
          (entry.lanes || []).filter(l => l.key === lane.key).flatMap(l => l.tasks || []))
      }))
    : (board?.lanes || [])
  ).map(lane => ({
    ...lane,
    cards: (lane.tasks || []).filter(card => matchesFilters(card, filters))
  }))
  const totalCards = lanes.reduce((sum, lane) => sum + lane.cards.length, 0)
  const blockedCount = (lanes.find(lane => lane.key === 'blocked')?.cards || []).length
  const reviewCount = (lanes.find(lane => lane.key === 'review')?.cards || []).length
  const staleCount = lanes
    .flatMap(lane => lane.cards)
    .filter(card => isStaleRunning(card, now, filters.alertMinutes)).length

  const boardOptions = [
    { value: BOARD_ALL, label: t('filterAllBoards') },
    { value: BOARD_CURRENT, label: boardsQuery.data?.current ? `${boardsQuery.data.current} (${t('filterCurrent')})` : t('filterCurrent') },
    ...(boardsQuery.data?.boards || [])
      .filter(entry => entry.slug !== boardsQuery.data?.current)
      .map(entry => ({ value: entry.slug, label: entry.slug }))
  ]
  // Assignees/priorities come from the visible set: the union of every board in
  // the all-boards view, a single board otherwise.
  const assigneePool = allBoards
    ? (aggregate?.boards || []).flatMap(entry => entry.assignees || [])
    : (board?.assignees || [])
  const assigneeOptions = [
    { value: FILTER_ALL, label: t('filterAll') },
    { value: UNASSIGNED, label: t('filterUnassigned') },
    ...[...new Set(assigneePool)].sort().map(name => ({ value: name, label: name }))
  ]
  // Priorities are derived from the UNFILTERED set, like assignees (:572-579):
  // after a priority is picked, the other options stay in the menu instead of
  // vanishing because the list they came from is now filtered.
  const priorities = [...new Set(lanes.flatMap(lane => (lane.tasks || []).map(card => card.priority)))]
    .sort((a, b) => b - a)
  const priorityOptions = [
    { value: FILTER_ALL, label: t('filterAll') },
    ...priorities.map(value => ({ value: String(value), label: `P${value}` }))
  ]

  const isBusy = allBoards ? allBoardsQuery.isLoading : boardQuery.isLoading
  // A global failure is a global failure ONLY when nothing could be read at all.
  const isFailed = allBoards
    ? (allBoardsQuery.isError || (aggregate && aggregate.all_failed))
    : (boardQuery.isError || everyBoardUnreadable)
  const failedError = allBoards ? allBoardsQuery.error : boardQuery.error
  const onRetry = () => {
    if (allBoards) void allBoardsQuery.refetch()
    else void boardQuery.refetch()
  }

  return jsxs('div', { className: 'flex h-full min-h-0 flex-col gap-2 p-3 text-sm', children: [
    jsxs('div', { className: 'flex flex-wrap items-center gap-2', children: [
      jsx('span', { className: 'text-sm font-medium', children: t('pageTitle') }),
      jsx('span', { className: 'text-[0.65rem] text-(--ui-text-quaternary)', children: t('subtitle') }),
      jsx(SegmentedControl, {
        value: filters.view,
        onChange: filters.setView,
        sizing: 'content',
        options: [
          { id: VIEW_BOARD, label: t('viewBoard') },
          { id: VIEW_BOTS, label: t('viewBots') },
          { id: VIEW_DECIDE, label: t('viewDecide') }
        ]
      }),
      jsx('div', { className: 'flex-1' }),
      isBotsView || isDecideView
        ? null
        : jsxs('div', { className: 'flex items-center gap-1.5', children: [
            jsx(StatusDot, { tone: staleCount > 0 ? 'warn' : 'good' }),
            jsxs('span', { className: 'text-[0.65rem] text-(--ui-text-tertiary)', children: [
              `${t('cardsLabel')} ${totalCards} · ${t('blockedLabel')} ${blockedCount} · ${t('reviewLabel')} ${reviewCount}`,
              staleCount > 0 ? ` · ${t('staleAlertCount', staleCount)}` : ''
            ] })
          ] })
    ] }),
    isDecideView
      ? jsx(DecideView, { connectionId })
      : isBotsView
        ? jsx(BotsView, { connectionId })
        : jsxs('div', { className: 'flex min-h-0 flex-1 flex-col gap-2', children: [
    // Per-board counters: which board holds what, at a glance (all-boards view).
    allBoards && aggregate
      ? jsx('div', { className: 'flex flex-wrap items-center gap-1.5', children: [
          jsx('span', { key: 'label', className: 'text-[0.65rem] text-(--ui-text-quaternary)', children: t('boardsLabel') }),
          ...(aggregate.boards || []).map(entry => jsx(Badge, {
            size: 'xs',
            variant: entry.is_current ? 'default' : 'outline',
            children: `${entry.name || entry.slug} ${entry.total}`
          }, `hdr:${entry.slug}`)),
          allErrors.map(entry => jsxs(Badge, {
            size: 'xs',
            variant: 'destructive',
            children: `${entry.slug} ⚠`
          }, `err:${entry.slug}`))
        ] })
      : null,
    // Boards that failed are named here and nowhere else: the rest of the pane
    // keeps rendering, and the failure only becomes global if ALL boards failed.
    visibleErrors.length > 0 && !(aggregate && aggregate.all_failed) && !everyBoardUnreadable
      ? jsxs('div', { className: 'flex flex-wrap items-center gap-2 rounded-[5px] border border-(--ui-stroke-secondary) p-1.5 text-[0.65rem] text-(--ui-red)', children: [
          jsx(Codicon, { name: 'warning', size: '0.7rem' }),
          jsx('span', { children: t('boardErrorsPartial', visibleErrors.length) }),
          jsx('span', { className: 'text-(--ui-text-tertiary)', children:
            visibleErrors.map(entry => entry.slug).join(', ') })
        ] })
      : null,
    jsxs('div', { className: 'flex flex-wrap items-center gap-2', children: [
      jsx(FilterSelect, { label: t('filterBoard'), options: boardOptions, value: filters.boardSlug || BOARD_CURRENT, onValueChange: filters.setBoardSlug }),
      jsx(FilterSelect, { label: t('filterAssignee'), options: assigneeOptions, value: filters.assignee, onValueChange: filters.setAssignee }),
      jsx(FilterSelect, { label: t('filterPriority'), options: priorityOptions, value: filters.priority, onValueChange: filters.setPriority }),
      jsx(Separator, { orientation: 'vertical', className: 'h-4' }),
      jsxs(Tip, { label: t('alertThresholdHint'), children: jsxs('label', { className: 'flex items-center gap-1 text-[0.65rem] text-(--ui-text-tertiary)', children: [
        jsx('span', { children: t('alertThreshold') }),
        jsx('input', {
          type: 'number',
          min: 1,
          max: 1440,
          step: 5,
          value: filters.alertMinutes,
          onChange: event => filters.setAlertMinutes(event.target.value),
          className: 'h-6 w-16 rounded-[3px] border border-(--ui-stroke-secondary) bg-transparent px-1 text-xs tabular-nums'
        })
      ] }) }),
      jsx('label', { className: 'flex items-center gap-1 text-[0.65rem] text-(--ui-text-tertiary)', children: [
        jsx('span', { children: t('showActivity') }),
        jsx('input', {
          type: 'checkbox',
          checked: filters.showActivity,
          onChange: event => filters.setShowActivity(event.target.checked),
          className: 'h-4 w-4 accent-(--ui-accent)'
        })
      ] })
    ] }),
    // The K2 activity panel: one row per active worker while the switch is on
    // and data is readable; nothing rendered when the switch is off.
    filters.showActivity && !isBusy && !isFailed
      ? jsx(ActivityPanel, {
          runningCards: lanes.find(lane => lane.key === 'running')?.cards || [],
          now
        })
      : null,
    // K4: same fluid grid as the lanes row below — equal minmax(0,1fr)
    // tracks, so the loading state fits the pane and prefigures the final layout.
    isBusy
      ? jsx('div', {
          className: 'grid gap-2 p-1',
          style: { gridTemplateColumns: `repeat(${LANES.length}, minmax(0, 1fr))` },
          children: LANES.map(lane =>
            jsx(Skeleton, { className: 'h-24 min-w-0' }, lane.key)) })
      : null,
    isFailed
      ? jsx(ErrorState, {
          title: allBoards ? t('errorTitleAll') : t('errorTitle'),
          description: `${((allBoards && !allBoardsQuery.isError) || everyBoardUnreadable) ? t('errorAllBoardsFailed') : errorText(failedError)} — ${t('errorDescription')}`,
          children: jsx('button', {
            type: 'button',
            className: 'text-xs text-(--ui-accent) hover:underline',
            onClick: onRetry,
            children: t('refresh')
          })
        })
      : null,
    !isBusy && !isFailed && totalCards === 0
      ? jsx(EmptyState, {
          title: t('emptyFilterTitle'),
          description: t('emptyFilterDescription')
        })
      : null,
    !isBusy && !isFailed && totalCards > 0
      ? jsx(ScrollArea, { className: 'min-h-0 flex-1', children: jsx('div', {
          // K4: fluid grid instead of fixed-px flex columns — every lane gets an
          // equal minmax(0,1fr) track, so the row always fits 100 % of the pane
          // width: no horizontal overflow can escape the ScrollArea, no status
          // is hidden. The column count is data-driven (the single-board view
          // follows the backend's lanes, the all-boards view the 8-key LANES
          // constant), so no fixed px width is assumed anywhere.
          className: 'grid min-w-0 gap-2 p-0.5',
          style: lanes.length ? { gridTemplateColumns: `repeat(${lanes.length}, minmax(0, 1fr))` } : undefined,
          children: lanes.map(lane =>
            jsx(LaneColumn, {
              lane,
              cards: lane.cards,
              now,
              alertMinutes: filters.alertMinutes,
              selected,
              onSelect: setSelected,
              showBoard: allBoards,
              filters
            }, lane.key)) }) })
      : null,
    selectedId
            ? jsx(DetailPanel, {
                detail: taskQuery.data,
                isLoading: taskQuery.isLoading,
                isError: taskQuery.isError,
                error: taskQuery.error,
                onClose: () => setSelected(null),
                onSelectCard: setSelected,
                now,
                alertMinutes: filters.alertMinutes,
                showActivity: filters.showActivity
              })
            : null
      ] }),
    jsx('div', { className: 'text-[0.6rem] text-(--ui-text-quaternary)', children: t('footer') })
  ] })
}

// ── the status-bar chip ───────────────────────────────────────────────────────

function MissionControlChip() {
  const t = usePluginI18n(ID)
  const connectionId = useValue(host.state.connectionId)
  const boardQuery = useBoardQuery(connectionId, '')
  const board = boardQuery.data
  const now = board?.now ?? Math.floor(Date.now() / 1000)
  const alertMinutes = readNumber(storage?.get(STORAGE_KEYS.alertMinutes, DEFAULT_ALERT_MINUTES), DEFAULT_ALERT_MINUTES, 1, 1440)
  const cards = (board?.lanes || []).flatMap(lane => lane.tasks || [])
  const blocked = cards.filter(card => card.status === 'blocked').length
  const stale = cards.filter(card => isStaleRunning(card, now, alertMinutes)).length

  return jsx(Tip, {
    label: t('chipTip'),
    children: jsx('button', {
      type: 'button',
      className: cn(
        'inline-flex h-full items-center gap-1 px-1.5 text-[0.6875rem] transition-colors',
        'text-(--ui-text-tertiary) hover:bg-(--chrome-action-hover) hover:text-foreground'
      ),
      onClick: () => {
        haptic('tap')
        host.navigate(PAGE_PATH)
      },
      children: [
        jsx(StatusDot, { tone: stale > 0 ? 'warn' : blocked > 0 ? 'bad' : 'good' }),
        jsx('span', { children: 'MC' }),
        stale > 0
          ? jsxs('span', { className: 'text-(--ui-yellow)', children: [stale, '⏱'] })
          : null,
        blocked > 0
          ? jsxs('span', { className: 'text-(--ui-red)', children: [blocked, '⊘'] })
          : null
      ]
    })
  })
}

// ── plugin contract ───────────────────────────────────────────────────────────

export default {
  id: ID,
  name: 'Kanban Mission Control',
  description: 'Read-only mission control for the Kanban board: lanes by status, filters, running-time alerts. No write action.',
  defaultEnabled: false,
  register(ctx) {
    rest = ctx.rest
    storage = ctx.storage
    osDoor = ctx.os

    ctx.i18n.register({
      en: {
        pageTitle: 'Kanban Mission Control',
        subtitle: 'read-only board view',
        chipTip: 'Kanban Mission Control — open the board',
        filterBoard: 'Board',
        filterAssignee: 'Assignee',
        filterPriority: 'Priority',
        filterAll: 'All',
        filterAllBoards: 'All boards',
        filterCurrent: 'current',
        filterUnassigned: 'Unassigned',
        boardsLabel: 'boards',
        boardErrorsPartial: n => `${n} board(s) unreadable — the others still show`,
        errorTitleAll: 'No board could be read',
        errorAllBoardsFailed: 'every non-archived board failed',
        alertThreshold: 'Running alert (min)',
        alertThresholdHint: 'A card in the running lane past this age raises a visual alert',
        showActivity: 'Show Activity',
        activityPanelTitle: 'Active workers',
        activityEmpty: 'No active worker — nothing is running right now',
        activityNoHeartbeat: 'no heartbeat yet',
        activityAgo: ago => `${ago} ago`,
        activityDetailUnavailable: 'finer activity detail unavailable',
        fieldActivity: 'Activity',
        cardsLabel: 'cards',
        blockedLabel: 'blocked',
        reviewLabel: 'review',
        staleAlertCount: n => `${n} running too long`,
        staleRunning: age => `running for ${age}`,
        laneEmpty: 'empty',
        'lane.triage': 'Triage',
        'lane.todo': 'Todo',
        'lane.scheduled': 'Scheduled',
        'lane.ready': 'Ready',
        'lane.running': 'Running',
        'lane.blocked': 'Blocked',
        'lane.review': 'Review',
        'lane.done': 'Done',
        emptyBoardTitle: 'No card on this board',
        emptyBoardDescription: 'The board has no live card. Create one from the CLI or the Kanban dashboard.',
        emptyFilterTitle: 'No card matches the filters',
        emptyFilterDescription: 'Widen the board, assignee or priority filter.',
        errorTitle: 'Cannot read the board',
        errorDescription: 'The read-only backend did not answer. Check that kanban-mission-control is listed in plugins.enabled and that the gateway is reachable.',
        detailTitle: 'Card detail',
        detailGoneHint: 'the card may have left this board',
        fieldTitle: 'Title',
        fieldStatus: 'Status',
        fieldPriority: 'Priority',
        fieldAssignee: 'Assignee',
        fieldModel: 'Model',
        modelTipLabel: 'effective model',
        modelUntraced: 'model not traced',
        modelSourceOverride: 'pinned on this card (hermes kanban set-model)',
        modelSourceRun: 'traced in the run metadata',
        modelSourceProfile: profile => `configured on the ${profile} profile`,
        modelSourceMissing: 'no reliable source — model not traced',
        fieldAge: 'Age',
        fieldWorkspace: 'Workspace',
        fieldParents: 'Parents',
        fieldChildren: 'Children',
        fieldSummary: 'Summary',
        fieldRuns: 'Runs',
        ageCreated: 'created',
        ageStarted: 'started',
        ageDuration: 'run',
        noRuns: 'No run recorded',
        valueNone: '—',
        reveal: 'Reveal',
        'runLink.diff_path': 'diff',
        'runLink.rollback_path': 'rollback',
        close: 'Close',
        refresh: 'Refresh',
        loading: 'loading…',
        viewBoard: 'Board',
        viewBots: 'Bots',
        viewDecide: 'À décider',
        botsStatusRunning: 'running',
        botsStatusIdle: 'idle',
        botsStatusActive: 'Active',
        botsGatewayStopped: 'gateway stopped',
        botsNoModel: 'no model',
        botsAgo: 'ago',
        botsElapsed: 'elapsed',
        botsOfCap: 'of cap',
        botsOverCap: 'past cap',
        botsHeartbeat: 'heartbeat',
        botsNoHeartbeat: 'no heartbeat yet',
        botsLastEvent: 'last event',
        botsTasksLine: 'tasks:',
        botsNoTasks: 'no task counted',
        botsNoActiveTask: 'No active run',
        botsRecentRuns: 'recent runs:',
        botsLastIssue: 'last issue:',
        botsRunning: 'running',
        botsNoRecentRuns: 'No recent run',
        botsHistoryTitle: 'Recent runs',
        botsRecentRunsHint: 'newest 20 executions, from /bots',
        botsCurrentTask: 'Current task',
        botsRun: 'run',
        botsModelSource: 'model source:',
        botsDrawerMissingTitle: 'Bot not in the roster',
        botsDrawerMissingHint: 'It may have stopped reporting since the list was loaded.',
        botsKpiActive: 'Active bots',
        botsKpiRosterNote: n => `${n} in the roster`,
        botsKpiTipActive: 'A bot with a running task right now.',
        botsKpiCompleted: 'Completed (24 h)',
        botsKpiTipCompleted: 'Closed runs with the outcome completed in the last 24 h, all boards.',
        botsKpiFailed: 'Failures (24 h)',
        botsKpiTipFailed: 'Closed runs classified with a failure cause in the last 24 h, all boards.',
        botsKpiTimeouts: 'Timeouts (24 h)',
        botsKpiTipTimeouts: 'Closed runs that hit the wall-clock cap in the last 24 h, all boards.',
        botsKpiWindowNote: window => `last ${window}`,
        botsKpiHistError: 'History aggregate unavailable — KPI values hidden; the bot list still works.',
        botsErrorTitle: 'Cannot read the bots',
        botsErrorHint: 'The read-only backend did not answer. Check that the plugin is enabled and the gateway is reachable.',
        botsBoardErrorsPartial: n => `${n} board(s) unreadable — the other bots still show`,
        botsFilterSearch: 'Search profile, model, task',
        botsFilterStatus: 'Status',
        botsFilterBoard: 'Board',
        botsEmptyFilteredTitle: 'No bot matches the filters',
        botsEmptyFilteredHint: 'Clear the search, the status or the board filter.',
        botsEmptyTitle: 'No bot in the roster',
        botsEmptyHint: 'The backend returned an empty profile roster.',
        botsDrawerHint: 'Select a bot to see its current task, recent runs and profile totals.',
        botsHistTitle: 'Profile totals',
        botsWindow24h: '24 h',
        botsWindow7d: '7 d',
        botsHistRuns: 'Runs',
        botsHistClosed: 'Closed',
        botsHistSuccess: 'Success rate',
        botsHistFailure: 'Failure rate',
        botsHistWorkedTotal: 'Worked total',
        botsHistMedian: 'Median',
        botsHistP90: 'p90',
        botsHistInvalid: 'Invalid durations',
        botsHistNoRuns: 'No run in this window',
        botsHistOutcomes: 'Outcomes',
        botsNoOutcomes: 'No outcome recorded',
        botsHistCauses: 'Failure causes',
        botsNoFailures: 'No failure classified',
        botsHistSeries: 'Runs per bucket',
        botsHistFailuresSeries: 'Failures per bucket',
        botsHistBoards: 'boards read:',
        botsHistSkipped: 'skipped:',
        botsHistRunsRead: 'runs read:',
        botsHistDuplicate: 'mirrored boards (counted per board)',
        botsHistUnavailable: 'Unavailable signals (omitted by the API contract): provider fallback frequency.',
        botsExample: 'example',
        botsHistErrorTitle: 'History unavailable for this bot',
        botsHistErrorHint: 'the profile aggregate may have failed; the recent list above is unchanged.',
        botsOutcomeCompleted: 'Completed',
        botsOutcomeReviewRequested: 'Review requested',
        botsOutcomeChangesRequested: 'Changes requested',
        botsOutcomeBlocked: 'Blocked',
        botsOutcomeCrashed: 'Crashed',
        botsOutcomeTimedOut: 'Timed out',
        botsOutcomeRateLimited: 'Rate limited',
        botsOutcomeReclaimed: 'Reclaimed',
        botsOutcomeGaveUp: 'Gave up',
        botsOutcomeSpawnFailed: 'Spawn failed',
        botsOutcomeInFlight: 'In flight',
        botsOutcomeUnknown: 'Unknown',
        botsRunsWindow: 'Runs in window',
        botsWorked: 'Worked time',
        botsMedian: 'Median',
        botsCauseWallClockTimeout: 'Wall-clock timeout (max runtime reached)',
        botsCauseIterationBudget: 'Iteration budget exhausted',
        botsCauseProviderDegraded: 'Provider degraded / provider-side error',
        botsCauseRateLimited: 'Rate limited or quota wall',
        botsCauseCrashed: 'Process crashed / unexpected exit',
        botsCauseBlocked: 'Blocked (manual or dependency)',
        botsCauseSpawnFailed: 'Worker spawn failed',
        botsCauseReclaimed: 'Run reclaimed by the kernel',
        botsChangesRequested: 'Changes requested by the reviewer',
        botsCauseUnknown: 'Unknown / unclassified',
        inboxSortedHint: 'API order preserved (no client re-sort)',
        inboxCopyTip: 'Read-only v1: no board navigation — copy the summary and open the card in its board (whitelisted fields only)',
        inboxSnoozeTip: 'Snooze is local and dated: the row comes back after the delay. It never modifies the Kanban card.',
        inboxSnoozeHint: 'Stored in this browser only. The Kanban card is not modified.',
        inboxSnoozeDismiss: 'Cancel',
        inboxSnooze1h: '1 hour',
        inboxSnooze8h: '8 hours',
        inboxSnooze1d: '1 day',
        inboxSnooze7d: '7 days',
        inboxTechnicalToggle: n => `${n} technical blocker(s) — show`,
        inboxTechnicalHide: 'Hide technical blockers',
        inboxFieldBoard: 'Board',
        inboxFieldId: 'ID',
        inboxFieldAssignee: 'Assignee',
        inboxFieldReason: 'Reason',
        inboxFieldWaiting: 'Waiting since',
        inboxFieldDue: 'Due',
        inboxUntitled: 'Untitled',
        inboxViewTitle: 'À décider',
        inboxViewSubtitle: 'read-only queue across boards — no write action in v1',
        inboxToSort: n => `${n} to triage`,
        inboxActionableCount: n => `${n} actionable`,
        inboxNoActionable: n => `No human waiting — ${n} blocked item(s) stay collapsed`,
        inboxNothingActionable: 'No item needs your action right now',
        inboxRefresh: 'Refresh',
        inboxSortTip: 'Order: the API ranking (action first, then waiting time, impact, priority), grouped by reason. The list is never re-sorted.',
        inboxLoading: 'Loading the decision queue…',
        inboxEmptyTitle: 'Nothing is waiting for your decision',
        inboxEmptyHint: 'Every item has been handled or snoozed locally.',
        inboxFilteredEmptyTitle: 'No item matches the filters',
        inboxFilteredEmptyHint: 'Clear the search, the reason or the board filter.',
        inboxFilterSearch: 'Search title, ID or board',
        inboxFilterGroup: 'Reason',
        inboxFilterBoard: 'Board',
        inboxFilterAll: 'All',
        inboxGroupAll: 'All reasons',
        'inboxGroup.needs_answer': 'To reply',
        'inboxGroup.needs_decision': 'To decide',
        'inboxGroup.needs_review': 'To review',
        'inboxGroup.external_wait': 'Waiting on an external party',
        'inboxGroup.technical_blocked': 'Technical blockers',
        'inboxGroup.other': 'Other',
        inboxHideSnoozed: 'Hide snoozed',
        inboxSnoozedHidden: n => `${n} snoozed item(s) hidden`,
        inboxShowSnoozed: 'Show snoozed',
        inboxClearSnoozes: 'Clear snoozes',
        inboxUnassigned: 'Unassigned',
        inboxWaitingSince: a => `waiting since ${a}`,
        inboxUnblocks: n => `unblocks ${n} task(s)`,
        inboxBlockedByParents: n => `blocked by ${n} open parent(s)`,
        inboxFailure: value => `failure: ${value}`,
        inboxDue: value => `due ${value}`,
        inboxRecommended: 'Recommended',
        inboxRec_open_card: 'Open the card in its board',
        inboxRec_comment_only_v2: 'Decide and comment, then unblock — the v2 write action is not shipped',
        inboxRec_comment_then_unblock_v2: 'Reply, then unblock — the v2 write action is not shipped',
        inboxRec_wait_external: 'Wait for the external party',
        inboxRec_close_via_orchestrator: 'Close via the orchestrator',
        inboxRec_open_card_monitor: 'Open and monitor',
        inboxNoWriteNotice: 'v1 is read-only: this queue performs no write, no reply and no unblock.',
        inboxCopy: 'Copy summary',
        inboxCopied: 'Copied',
        inboxCopyFailed: 'Copy unavailable — select the text below',
        inboxSnooze: 'Snooze',
        inboxChangeSnooze: 'Change snooze',
        inboxSnoozeTitle: 'Snooze locally',
        inboxSnoozed: value => `snoozed until ${value}`,
        inboxUnsnooze: 'Undo snooze',
        inboxBoardsUnreadable: n => `${n} board(s) unreadable — the others still show`,
        inboxErrorTitle: 'Cannot read the decision queue',
        inboxAllBoardsFailed: 'every board failed',
        inboxErrorHint: 'The read-only backend did not answer. Check that the plugin is enabled and the gateway is reachable.',
        footer: 'Read-only · no write action · no SSH · no direct SQLite read'
      },
      fr: {
        pageTitle: 'Kanban Mission Control',
        subtitle: 'vue en lecture seule du board',
        chipTip: 'Kanban Mission Control — ouvrir le board',
        filterBoard: 'Board',
        filterAssignee: 'Assigné',
        filterPriority: 'Priorité',
        filterAll: 'Tous',
        filterAllBoards: 'Tous les boards',
        filterCurrent: 'courant',
        filterUnassigned: 'Non assigné',
        boardsLabel: 'boards',
        boardErrorsPartial: n => `${n} board(s) illisible(s) — les autres s'affichent quand même`,
        errorTitleAll: 'Aucun board n\'a pu être lu',
        errorAllBoardsFailed: 'tous les boards non archivés ont échoué',
        alertThreshold: 'Alerte running (min)',
        alertThresholdHint: 'Une carte de la lane running au-delà de cet âge déclenche une alerte visuelle',
        showActivity: 'Afficher activité',
        activityPanelTitle: 'Workers actifs',
        activityEmpty: 'Aucun worker actif — rien ne tourne en ce moment',
        activityNoHeartbeat: 'pas encore de heartbeat',
        activityAgo: ago => `il y a ${ago}`,
        activityDetailUnavailable: "détail d'activité indisponible",
        fieldActivity: 'Activité',
        cardsLabel: 'cartes',
        blockedLabel: 'bloquées',
        reviewLabel: 'en revue',
        staleAlertCount: n => `${n} running trop longtemps`,
        staleRunning: age => `running depuis ${age}`,
        laneEmpty: 'vide',
        'lane.triage': 'Triage',
        'lane.todo': 'À faire',
        'lane.scheduled': 'Planifié',
        'lane.ready': 'Prêt',
        'lane.running': 'Running',
        'lane.blocked': 'Bloqué',
        'lane.review': 'Revue',
        'lane.done': 'Terminé',
        emptyBoardTitle: 'Aucune carte sur ce board',
        emptyBoardDescription: 'Le board n\'a aucune carte active. Créez-en une depuis le CLI ou le dashboard Kanban.',
        emptyFilterTitle: 'Aucune carte ne correspond aux filtres',
        emptyFilterDescription: 'Élargissez les filtres board, assigné ou priorité.',
        errorTitle: 'Lecture du board impossible',
        errorDescription: 'Le backend en lecture seule n\'a pas répondu. Vérifiez que kanban-mission-control figure dans plugins.enabled et que la gateway est joignable.',
        detailTitle: 'Détail de la carte',
        detailGoneHint: 'la carte a peut-être quitté ce board',
        fieldTitle: 'Titre',
        fieldStatus: 'État',
        fieldPriority: 'Priorité',
        fieldAssignee: 'Assigné',
        fieldModel: 'Modèle',
        modelTipLabel: 'modèle effectif',
        modelUntraced: 'modèle non tracé',
        modelSourceOverride: 'épinglé sur cette carte (hermes kanban set-model)',
        modelSourceRun: 'tracé dans les métadonnées du run',
        modelSourceProfile: profile => `configuré sur le profil ${profile}`,
        modelSourceMissing: 'aucune source fiable — modèle non tracé',
        fieldAge: 'Âge',
        fieldWorkspace: 'Workspace',
        fieldParents: 'Parents',
        fieldChildren: 'Enfants',
        fieldSummary: 'Résumé',
        fieldRuns: 'Runs',
        ageCreated: 'créée',
        ageStarted: 'démarrée',
        ageDuration: 'run',
        noRuns: 'Aucun run enregistré',
        valueNone: '—',
        reveal: 'Révéler',
        'runLink.diff_path': 'diff',
        'runLink.rollback_path': 'rollback',
        close: 'Fermer',
        refresh: 'Rafraîchir',
        loading: 'chargement…',
        viewBoard: 'Board',
        viewBots: 'Bots',
        viewDecide: 'À décider',
        botsStatusRunning: 'running',
        botsStatusIdle: 'idle',
        botsStatusActive: 'Actif',
        botsGatewayStopped: 'gateway arrêté',
        botsNoModel: 'aucun modèle',
        botsAgo: 'il y a',
        botsElapsed: 'écoulé',
        botsOfCap: 'sur plafond',
        botsOverCap: 'au-delà du plafond',
        botsHeartbeat: 'heartbeat',
        botsNoHeartbeat: 'pas encore de heartbeat',
        botsLastEvent: 'dernier événement',
        botsTasksLine: 'tâches :',
        botsNoTasks: 'aucune tâche comptée',
        botsNoActiveTask: 'Aucun run actif',
        botsRecentRuns: 'runs récents :',
        botsLastIssue: 'dernier problème :',
        botsRunning: 'running',
        botsNoRecentRuns: 'Aucun run récent',
        botsHistoryTitle: 'Runs récents',
        botsRecentRunsHint: '20 exécutions les plus récentes, depuis /bots',
        botsCurrentTask: 'Tâche courante',
        botsRun: 'run',
        botsModelSource: 'source du modèle :',
        botsDrawerMissingTitle: 'Bot absent du roster',
        botsDrawerMissingHint: 'Il a peut-être cessé de rapporter depuis le chargement de la liste.',
        botsKpiActive: 'Bots actifs',
        botsKpiRosterNote: n => `${n} dans le roster`,
        botsKpiTipActive: 'Un bot avec une tâche en cours en ce moment.',
        botsKpiCompleted: 'Terminées (24 h)',
        botsKpiTipCompleted: 'Runs fermés avec l\'outcome completed sur les 24 dernières heures, tous boards.',
        botsKpiFailed: 'Échecs (24 h)',
        botsKpiTipFailed: 'Runs fermés classés avec une cause d\'échec sur les 24 dernières heures, tous boards.',
        botsKpiTimeouts: 'Timeouts (24 h)',
        botsKpiTipTimeouts: 'Runs fermés ayant atteint le plafond temps réel sur les 24 dernières heures, tous boards.',
        botsKpiWindowNote: window => `dernières ${window}`,
        botsKpiHistError: 'Agrégat d\'historique indisponible — valeurs des KPI masquées ; la liste des bots fonctionne encore.',
        botsErrorTitle: 'Lecture des bots impossible',
        botsErrorHint: 'Le backend en lecture seule n\'a pas répondu. Vérifiez que le plugin est actif et que la gateway est joignable.',
        botsBoardErrorsPartial: n => `${n} board(s) illisible(s) — les autres bots s'affichent encore`,
        botsFilterSearch: 'Rechercher profil, modèle, tâche',
        botsFilterStatus: 'Statut',
        botsFilterBoard: 'Board',
        botsEmptyFilteredTitle: 'Aucun bot ne correspond aux filtres',
        botsEmptyFilteredHint: 'Effacez la recherche, le statut ou le filtre de board.',
        botsEmptyTitle: 'Aucun bot dans le roster',
        botsEmptyHint: 'Le backend a renvoyé un roster de profils vide.',
        botsDrawerHint: 'Sélectionnez un bot pour voir sa tâche courante, ses runs récents et ses totaux.',
        botsHistTitle: 'Totaux du profil',
        botsWindow24h: '24 h',
        botsWindow7d: '7 j',
        botsHistRuns: 'Runs',
        botsHistClosed: 'Fermés',
        botsHistSuccess: 'Taux de succès',
        botsHistFailure: 'Taux d\'échec',
        botsHistWorkedTotal: 'Temps travaillé total',
        botsHistMedian: 'Médiane',
        botsHistP90: 'p90',
        botsHistInvalid: 'Durées invalides',
        botsHistNoRuns: 'Aucun run sur cette période',
        botsHistOutcomes: 'Outcomes',
        botsNoOutcomes: 'Aucun outcome enregistré',
        botsHistCauses: 'Causes d\'échec',
        botsNoFailures: 'Aucune cause classée',
        botsHistSeries: 'Runs par tranche',
        botsHistFailuresSeries: 'Échecs par tranche',
        botsHistBoards: 'boards lus :',
        botsHistSkipped: 'ignorés :',
        botsHistRunsRead: 'runs lus :',
        botsHistDuplicate: 'boards miroir (comptés par board)',
        botsHistUnavailable: 'Signaux indisponibles (omis par le contrat de l\'API) : fréquence de repli fournisseur.',
        botsExample: 'exemple',
        botsHistErrorTitle: 'Historique indisponible pour ce bot',
        botsHistErrorHint: 'l\'agrégat du profil a peut-être échoué ; la liste récente ci-dessus reste inchangée.',
        botsOutcomeCompleted: 'Terminé',
        botsOutcomeReviewRequested: 'Revue demandée',
        botsOutcomeChangesRequested: 'Modifications demandées',
        botsOutcomeBlocked: 'Bloqué',
        botsOutcomeCrashed: 'Crash',
        botsOutcomeTimedOut: 'Timeout',
        botsOutcomeRateLimited: 'Quota / limite de débit',
        botsOutcomeReclaimed: 'Repris',
        botsOutcomeGaveUp: 'Abandonné',
        botsOutcomeSpawnFailed: 'Échec de démarrage',
        botsOutcomeInFlight: 'En cours',
        botsOutcomeUnknown: 'Inconnu',
        botsRunsWindow: 'Runs sur la fenêtre',
        botsWorked: 'Temps travaillé',
        botsMedian: 'Médiane',
        botsCauseWallClockTimeout: 'Timeout temps réel (plafond atteint)',
        botsCauseIterationBudget: 'Budget d\'itérations épuisé',
        botsCauseProviderDegraded: 'Fournisseur dégradé / erreur côté fournisseur',
        botsCauseRateLimited: 'Quota ou limite de débit atteinte',
        botsCauseCrashed: 'Processus crashé / sortie inattendue',
        botsCauseBlocked: 'Bloqué (manuel ou dépendance)',
        botsCauseSpawnFailed: 'Échec de démarrage du worker',
        botsCauseReclaimed: 'Run repris par le noyau',
        botsChangesRequested: 'Modifications demandées par le relecteur',
        botsCauseUnknown: 'Inconnu / non classé',
                inboxSortedHint: 'Ordre API conservé (aucun réordre client)',
                inboxCopyTip: 'v1 en lecture seule : pas de navigation vers le board — copiez le résumé puis ouvrez la carte dans son board (champs autorisés uniquement)',
                inboxSnoozeTip: 'Le report est local et daté : la ligne revient après le délai. Il ne modifie jamais la carte Kanban.',
                inboxSnoozeHint: 'Enregistré dans ce navigateur uniquement. La carte Kanban n’est pas modifiée.',
                inboxSnoozeDismiss: 'Annuler',
                inboxSnooze1h: '1 h',
                inboxSnooze8h: '8 h',
                inboxSnooze1d: '1 jour',
                inboxSnooze7d: '7 jours',
                inboxTechnicalToggle: n => `${n} blocage(s) technique(s) — afficher`,
                inboxTechnicalHide: 'Masquer les blocages techniques',
                inboxFieldBoard: 'Board',
                inboxFieldId: 'ID',
                inboxFieldAssignee: 'Assigné',
                inboxFieldReason: 'Raison',
                inboxFieldWaiting: 'Attente depuis',
                inboxFieldDue: 'Échéance',
                inboxUntitled: 'Sans titre',
                inboxViewTitle: 'À décider',
                inboxViewSubtitle: 'file en lecture seule, tous boards — aucune action d’écriture en v1',
                inboxToSort: n => `${n} à trier`,
                inboxActionableCount: n => `${n} actionnable(s)`,
                inboxNoActionable: n => `Aucune attente humaine — ${n} élément(s) bloqué(s) en repli`,
                inboxNothingActionable: 'Aucun élément ne demande ton action maintenant',
                inboxRefresh: 'Rafraîchir',
                inboxSortTip: 'Ordre : le classement de l’API (action d’abord, puis attente, impact, priorité), groupé par raison. La liste n’est jamais réordonnée.',
                inboxLoading: 'Chargement de la file de décision…',
                inboxEmptyTitle: 'Rien n’attend ta décision',
                inboxEmptyHint: 'Chaque élément a été traité ou masqué localement.',
                inboxFilteredEmptyTitle: 'Aucun élément ne correspond aux filtres',
                inboxFilteredEmptyHint: 'Effacez la recherche, la raison ou le filtre de board.',
                inboxFilterSearch: 'Rechercher titre, ID ou board',
                inboxFilterGroup: 'Raison',
                inboxFilterBoard: 'Board',
                inboxFilterAll: 'Tous',
                inboxGroupAll: 'Toutes les raisons',
                'inboxGroup.needs_answer': 'À répondre',
                'inboxGroup.needs_decision': 'À décider',
                'inboxGroup.needs_review': 'À relire',
                'inboxGroup.external_wait': 'Attente externe',
                'inboxGroup.technical_blocked': 'Blocages techniques',
                'inboxGroup.other': 'Autres',
                inboxHideSnoozed: 'Masquer les reportées',
                inboxSnoozedHidden: n => `${n} élément(s) reporté(s) masqué(s)`,
                inboxShowSnoozed: 'Afficher les reportées',
                inboxClearSnoozes: 'Annuler les reportations',
                inboxUnassigned: 'Non assigné',
                inboxWaitingSince: a => `attend depuis ${a}`,
                inboxUnblocks: n => `débloque ${n} tâche(s)`,
                inboxBlockedByParents: n => `bloqué par ${n} parent(s) ouvert(s)`,
                inboxFailure: value => `échec : ${value}`,
                inboxDue: value => `échéance : ${value}`,
                inboxRecommended: 'Recommandé',
                inboxRec_open_card: 'Ouvrir la carte dans son board',
                inboxRec_comment_only_v2: 'Décider et commenter, puis débloquer — l’action d’écriture v2 n’est pas livrée',
                inboxRec_comment_then_unblock_v2: 'Répondre puis débloquer — l’action d’écriture v2 n’est pas livrée',
                inboxRec_wait_external: 'Attendre la partie externe',
                inboxRec_close_via_orchestrator: 'Clôturer via l’orchestrateur',
                inboxRec_open_card_monitor: 'Ouvrir et suivre',
                inboxNoWriteNotice: 'v1 est en lecture seule : cette file ne fait aucune écriture, réponse ni déblocage.',
                inboxCopy: 'Copier le résumé',
                inboxCopied: 'Copié',
                inboxCopyFailed: 'Copie indisponible — sélectionnez le texte ci-dessous',
                inboxSnooze: 'Reporter',
                inboxChangeSnooze: 'Changer le report',
                inboxSnoozeTitle: 'Reporter localement',
                inboxSnoozed: value => `reportée jusqu’au ${value}`,
                inboxUnsnooze: 'Annuler le report',
                inboxBoardsUnreadable: n => `${n} board(s) illisible(s) — les autres s’affichent`,
                inboxErrorTitle: 'Lecture de la file de décision impossible',
                inboxAllBoardsFailed: 'tous les boards ont échoué',
                inboxErrorHint: 'Le backend en lecture seule n’a pas répondu. Vérifiez que le plugin est actif et que la gateway est joignable.',
                footer: 'Lecture seule · aucune action d’écriture · aucun SSH · aucune lecture SQLite directe'
      }
    })

    ctx.registerMany([
      {
        id: 'page',
        area: ROUTES_AREA,
        data: { path: PAGE_PATH },
        render: () => jsx(MissionControlPage, {})
      },
      {
        id: 'nav',
        area: SIDEBAR_NAV_AREA,
        data: { path: PAGE_PATH, label: 'Mission Control', codicon: 'project' }
      },
      {
        id: 'open',
        area: PALETTE_AREA,
        data: {
          id: 'kanban-mission-control.open',
          label: 'Kanban Mission Control: open the board',
          keywords: ['kanban', 'board', 'mission', 'tasks', 'cards'],
          run: () => host.navigate(PAGE_PATH)
        }
      },
      {
        id: 'chip',
        area: 'statusBar.right',
        order: 130,
        render: () => jsx(MissionControlChip, {})
      }
    ])

    // Event-driven invalidation (throttled): gateway events mark the board
    // queries stale; the 15 s refetchInterval is only the safety net.
    let lastInvalidateAt = 0
    ctx.onEvent('*', () => {
      const now = Date.now()
      if (now - lastInvalidateAt < EVENT_INVALIDATE_THROTTLE_MS) return
      lastInvalidateAt = now
      void queryClient.invalidateQueries({ queryKey: [QUERY_ROOT] })
    })

    ctx.onDispose(() => {
      rest = null
      storage = null
      osDoor = null
    })
  }
}