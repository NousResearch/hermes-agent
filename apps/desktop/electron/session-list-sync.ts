/** Session list windows kept per backend, so a refresh reads only what changed and Load more reads only the
 *  next page.
 *
 *  The renderer marks a list read with `list_sync`. The transport that sends it to ONE backend strips the mark
 *  and answers from the window it holds for that backend and those filters, in the shape the plain read has.
 *  Everything above (merging machines, per-profile fan-out, reconciliation) is unchanged. A backend without
 *  cursor paging gets the plain read, and that is remembered for that backend alone. */

import { LIST_SYNC_PARAM, type ListSyncMode, markPagedByCursor, stripListSync as strip } from './session-list-sync-mark'

type Row = Record<string, any>
type Body = Record<string, any>
type Get = (path: string) => Promise<any>
/** `[recency, started_at, root id, profile]`, greatest first. */
type Key = [number, number, string, string]

const SLICES = ['recents', 'cron', 'messaging'] as const
type Slice = (typeof SLICES)[number]
const SLICE_DEFAULTS: Record<Slice, number> = { cron: 50, messaging: 100, recents: 20 }
const SIDEBAR = '/api/profiles/sessions/sidebar'
const MANY = '/api/profiles/sessions'
const ONE = '/api/sessions'
const UNSUPPORTED_PARAMS = [
  'search',
  'active_before',
  'max_messages',
  'exclude_pinned',
  'full',
  'cursor_paging',
  'before_cursor',
  'since'
]

const MAX_WINDOWS = 64
const MAX_CHANGE_ROUNDS = 5
/** More than any list needs: only a backend that never gets on reaches it. */
const MAX_PAGES = 100
const CHANGES_LIMIT = 200
/** Fields the change journal leaves out (token counters, heartbeats) are picked up this often. */
const FULL_READ_EVERY_MS = 30 * 60_000
/** A backend without cursor paging is asked again after this, in case it was updated. */
const REPROBE_AFTER_MS = 10 * 60_000
const ACTIVE_SECONDS = 300

interface Held {
  key: Key
  row: Row
}

/** One cursor walk: every row from the top down to `edge`, and the pins below it. */
interface Lane {
  /** The `archived` value of rows outside the list, which only a pin brings in. */
  stray?: boolean
  /** Stray pins trail the window instead of taking a place in it. */
  strayLast?: boolean
  cursor: null | string
  edge: Key | null
  held: Map<string, Held>
  /** The filters this lane is read on with, when the window joins two lanes. */
  filters?: URLSearchParams
  /** The cursor came from a broader list. */
  foreign?: boolean
  /** The token came from a broader list and is not this lane's yet. */
  narrowed?: boolean
  pins: Map<string, Held>
  slice?: Slice
  token: string
  totals: Record<string, number>
}

interface Window {
  body: Body
  lanes: Lane[]
  readAt: number
  route: string
  filters: URLSearchParams
}

interface Ask {
  filters: URLSearchParams
  get: Get
  limit: number
  limits: Record<Slice, number>
  mode: ListSyncMode
  offset: number
  plain: string
  route: string
}

class Unusable extends Error {}

const rowsOf = (body: any): Row[] => (Array.isArray(body?.sessions) ? body.sessions : [])
const failed = (body: any): boolean =>
  !body || typeof body !== 'object' || Boolean(body.failed) || Boolean(body.errors?.length)
const profileOf = (row: Row): string => String(row.profile || 'default')
const idOf = (profile: string, id: unknown) => `${profile}\0${String(id)}`
const rowId = (row: Row) => idOf(profileOf(row), row.id)
const lineage = (row: Row): string[] =>
  [row.id, ...(Array.isArray(row._lineage_ids) ? row._lineage_ids : [])].map(String)
const csv = (value: null | string): string[] =>
  (value ?? '')
    .split(',')
    .map(s => s.trim())
    .filter(Boolean)
const sum = (totals: Record<string, number>) => Object.values(totals).reduce((a, b) => a + (Number(b) || 0), 0)
const capOf = (route: string) => (route === ONE ? 100 : 500)

function compare(a: Key, b: Key): number {
  for (let i = 0; i < 4; i++) {
    if (a[i] !== b[i]) {
      return a[i] < b[i] ? -1 : 1
    }
  }

  return 0
}

const newestFirst = (a: Held, b: Held) => compare(b.key, a.key)

function withParams(route: string, filters: URLSearchParams, extra: Record<string, number | string>): string {
  const params = new URLSearchParams(filters)

  for (const [name, value] of Object.entries(extra)) {
    params.set(name, String(value))
  }

  return `${route}?${params}`
}

const isRecord = (value: unknown): value is Row => typeof value === 'object' && value !== null
const isSortKey = (key: unknown): boolean =>
  Array.isArray(key) && Number.isFinite(key[0]) && Number.isFinite(key[1]) && typeof key[2] === 'string'

function heldOf(body: any): Held[] {
  const rows = rowsOf(body)
  const keys = body?.sort_keys

  if (!Array.isArray(keys) || keys.length !== rows.length || !rows.every(isRecord) || !keys.every(isSortKey)) {
    throw new Unusable()
  }

  return rows.map((row, i) => ({ key: [keys[i][0], keys[i][1], String(keys[i][2]), profileOf(row)], row }))
}

function forget(lane: Lane, id: string): void {
  lane.held.delete(id)
  lane.pins.delete(id)
}

const isStray = (lane: Lane, item: Held) => lane.stray !== undefined && Boolean(item.row.archived) === lane.stray
const trails = (lane: Lane, item: Held) => Boolean(lane.strayLast) && isStray(lane, item)

function place(lane: Lane, item: Held): void {
  const profile = profileOf(item.row)
  lineage(item.row).forEach(id => forget(lane, idOf(profile, id)))
  const outside = (lane.cursor !== null && lane.edge !== null && compare(item.key, lane.edge) < 0) || trails(lane, item)

  if (!outside) {
    lane.held.set(rowId(item.row), item)
  } else if (item.row.pinned) {
    lane.pins.set(rowId(item.row), item)
  }
}

function applyChanges(lane: Lane, delta: any): void {
  const gone: Array<{ id: string; profile?: string }> = Array.isArray(delta?.deleted)
    ? delta.deleted
    : Array.isArray(delta?.deleted_ids)
      ? delta.deleted_ids.map((id: string) => ({ id }))
      : [null]

  if (!gone.every(isRecord)) {
    throw new Unusable()
  }

  for (const { id, profile } of gone) {
    if (profile !== undefined) {
      forget(lane, idOf(profile || 'default', id))
    } else {
      for (const map of [lane.held, lane.pins]) {
        for (const [at, item] of map) {
          if (String(item.row.id) === String(id)) {
            map.delete(at)
          }
        }
      }
    }
  }

  heldOf(delta).forEach(item => place(lane, item))
}

function takePage(lane: Lane, page: any, limit: number): void {
  const items = heldOf(page)
  const cursor = typeof page.next_cursor === 'string' ? page.next_cursor : null
  const stray = items.findIndex(item => isStray(lane, item))
  const inside = items.slice(0, stray >= 0 ? Math.min(stray, limit) : limit)

  for (const item of inside) {
    forget(lane, rowId(item.row))
    lane.held.set(rowId(item.row), item)
  }

  for (const item of items.slice(inside.length)) {
    forget(lane, rowId(item.row))
    lane.pins.set(rowId(item.row), item)
  }

  lane.cursor = cursor

  if (inside.length) {
    const last = inside[inside.length - 1].key
    lane.edge = lane.edge && compare(lane.edge, last) < 0 ? lane.edge : last
  } else if (cursor !== null && !lane.edge) {
    throw new Unusable()
  }

  // Later pages leave pins out: one the window has now passed takes its own place.
  for (const [id, pin] of lane.pins) {
    if (!trails(lane, pin) && (cursor === null || compare(pin.key, lane.edge!) >= 0)) {
      lane.pins.delete(id)
      lane.held.set(id, pin)
    }
  }
}

const newLane = (token: string, extra: Partial<Lane> = {}): Lane => ({
  cursor: null,
  edge: null,
  held: new Map(),
  pins: new Map(),
  token,
  totals: {},
  ...extra
})

function fresh(row: Row, now: number): Row {
  const copy = { ...row }

  if (copy.is_active && now - Number(copy.last_active || copy.started_at || 0) >= ACTIVE_SECONDS) {
    copy.is_active = false

    if (copy.turn_started_at != null) {
      copy.turn_started_at = null
    }
  }

  return copy
}

/** The rows a plain read of `[offset, offset + limit)` returns: that window, then the pins past it. */
function windowRows(lanes: Lane[], offset: number, limit: number): Row[] {
  const inside = lanes.flatMap(lane => [...lane.held.values()]).sort(newestFirst)
  const pins = [
    ...inside.slice(offset + limit).filter(item => item.row.pinned),
    ...lanes.flatMap(lane => [...lane.pins.values()])
  ]
  const now = Date.now() / 1000

  pins.sort(newestFirst)

  if (lanes[0].strayLast && lanes[0].stray === false) {
    pins.sort((a, b) => Number(trails(lanes[0], a)) - Number(trails(lanes[0], b)))
  }

  return [...inside.slice(offset, offset + limit), ...pins].map(item => fresh(item.row, now))
}

function withoutCursorFields(body: Body): Body {
  const { changes_token: _t, next_cursor: _c, sort_keys: _k, ...rest } = body

  return rest
}

// ── reading ──

function pageRequest(win: Window, lane: Lane, limit: number): string {
  const size = Math.max(1, Math.min(capOf(win.route), limit))

  if (win.route === SIDEBAR) {
    return withParams(SIDEBAR, win.filters, {
      [`${lane.slice}_limit`]: size,
      before_cursor: lane.cursor!,
      sort_keys: 1
    })
  }

  return withParams(win.route, lane.filters ?? win.filters, {
    before_cursor: lane.cursor!,
    limit: size,
    sort_keys: 1,
    ...(lane.foreign ? { narrow_cursor: 1 } : {})
  })
}

async function readOn(win: Window, lane: Lane, limit: number, get: Get): Promise<void> {
  const size = Math.max(1, Math.min(capOf(win.route), limit))
  const body = await get(pageRequest(win, lane, size))
  const page = win.route === SIDEBAR ? body?.[lane.slice!] : body

  if (failed(body) || failed(page) || !('next_cursor' in page)) {
    throw new Unusable()
  }

  lane.foreign = false
  takePage(lane, page, size)
}

function adopt(lane: Lane, token: unknown, totals: unknown): void {
  if (typeof token !== 'string') {
    throw new Unusable()
  }

  lane.token = token
  lane.narrowed = false
  lane.totals = { ...lane.totals, ...((totals as Record<string, number>) ?? {}) }
}

/** The open lane that ends first, and how many rows from the top all lanes vouch for. */
function shallowest(lanes: Lane[]): { have: number; lane: Lane } | null {
  const lane = lanes.filter(l => l.cursor !== null).sort((a, b) => compare(b.edge!, a.edge!))[0]

  if (!lane) {
    return null
  }

  const have =
    lanes.length === 1
      ? lane.held.size
      : lanes.reduce((n, l) => n + [...l.held.values()].filter(i => compare(i.key, lane.edge!) >= 0).length, 0)

  return { have, lane }
}

async function deepen(win: Window, lanes: Lane[], want: number, get: Get): Promise<void> {
  let pages = 0

  for (let at = shallowest(lanes); at && at.have < want; at = shallowest(lanes)) {
    if (++pages > MAX_PAGES) {
      throw new Unusable()
    }

    const open = lanes.filter(l => l.cursor !== null).length
    // Joined lanes share the missing rows, so neither reads far past the other's end.
    const share =
      open > 1
        ? Math.max(
            Math.ceil((want - at.have) * (at.lane.held.size / Math.max(1, at.have))),
            Math.ceil((want - at.have) / 4)
          )
        : want - at.have
    const { lane } = at
    const { cursor, edge } = lane
    const before = lane.held.size
    await readOn(win, lane, share, get)

    if (
      lane.cursor !== null &&
      lane.held.size <= before &&
      (lane.cursor === cursor || !lane.edge || (edge !== null && compare(lane.edge, edge) === 0))
    ) {
      throw new Unusable()
    }
  }
}

function changesRequest(win: Window, lane: Lane): string {
  if (win.route === SIDEBAR) {
    return withParams(SIDEBAR, win.filters, { changes_limit: CHANGES_LIMIT, since: lane.token, sort_keys: 1 })
  }

  if (win.route === ONE) {
    return withParams(`${ONE}/changes`, win.filters, { limit: 100, since: lane.token, sort_keys: 1, with_totals: 1 })
  }

  return withParams(MANY, lane.filters ?? win.filters, {
    limit: CHANGES_LIMIT,
    since: lane.token,
    sort_keys: 1,
    with_totals: 1,
    ...(lane.narrowed ? { narrow_cursor: 1 } : {})
  })
}

function applySidebarTotals(win: Window, body: Body): void {
  const usage = body.recents?.profiles_usage
  const totals = body.messaging?.profile_totals

  if (usage) {
    win.body.recents = { ...win.body.recents, profiles_usage: { ...win.body.recents.profiles_usage, ...usage } }
  }

  if (totals) {
    const merged = { ...win.body.messaging.profile_totals, ...totals }
    win.body.messaging = { ...win.body.messaging, profile_totals: merged, total: sum(merged) }
  }
}

const syncAll = (win: Window, get: Get) =>
  win.route === SIDEBAR ? catchUp(win, win.lanes, get) : Promise.all(win.lanes.map(lane => catchUp(win, [lane], get)))

/** Bring `lanes`, which share one token, up to date. */
async function catchUp(win: Window, lanes: Lane[], get: Get): Promise<void> {
  for (let round = 0; round < MAX_CHANGE_ROUNDS; round++) {
    const body = await get(changesRequest(win, lanes[0]))

    // A reset carries no token.
    if (failed(body) || typeof body.next_token !== 'string') {
      throw new Unusable()
    }

    for (const lane of lanes) {
      applyChanges(lane, win.route === SIDEBAR ? body[lane.slice!] : body)
      adopt(
        lane,
        body.next_token,
        win.route === ONE ? (typeof body.total === 'number' ? { '': body.total } : undefined) : body.profile_totals
      )
    }

    if (win.route === SIDEBAR) {
      applySidebarTotals(win, body)
    }

    if (!body.has_more) {
      return
    }
  }

  throw new Unusable()
}

function firstRequest(ask: Ask): string {
  if (ask.route === SIDEBAR) {
    const limits = Object.fromEntries(SLICES.map(s => [`${s}_limit`, Math.min(500, ask.limits[s])]))

    return withParams(SIDEBAR, ask.filters, { ...limits, cursor_paging: 1, sort_keys: 1 })
  }

  return withParams(ask.route, ask.filters, {
    cursor_paging: 1,
    limit: Math.min(capOf(ask.route), ask.offset + ask.limit),
    sort_keys: 1
  })
}

function totalsOf(route: string, body: Body): Record<string, number> {
  return route === ONE ? { '': Number(body.total) || 0 } : { ...(body.profile_totals ?? {}) }
}

function openWindow(ask: Ask, body: Body): Window {
  const win: Window = {
    body: withoutCursorFields(body),
    filters: ask.filters,
    lanes: [],
    readAt: Date.now(),
    route: ask.route
  }

  if (ask.route === SIDEBAR) {
    for (const slice of SLICES) {
      const lane = newLane(body.changes_token, { slice, stray: true })
      takePage(lane, body[slice], Math.min(500, ask.limits[slice]))
      win.lanes.push(lane)
      win.body[slice] = withoutCursorFields(body[slice])
    }
  } else {
    const archived = ask.filters.get('archived') || 'exclude'
    // `/api/sessions` appends every stray pin; `/api/profiles/sessions` only live pins in the archived view.
    const lane = newLane(body.changes_token, {
      stray: archived === 'include' ? undefined : archived !== 'only',
      strayLast: ask.route === ONE || archived === 'only',
      totals: totalsOf(ask.route, body)
    })
    takePage(lane, body, Math.min(capOf(ask.route), ask.offset + ask.limit))
    win.lanes.push(lane)
  }

  return win
}

// ── answering ──

async function answer(win: Window, ask: Ask): Promise<Body> {
  if (win.route !== SIDEBAR) {
    await deepen(win, win.lanes, ask.offset + ask.limit, ask.get)
    const totals: Record<string, number> = {}

    for (const lane of win.lanes) {
      for (const [name, n] of Object.entries(lane.totals)) {
        totals[name] = (totals[name] ?? 0) + n
      }
    }

    return {
      ...win.body,
      limit: ask.limit,
      offset: ask.offset,
      sessions: windowRows(win.lanes, ask.offset, ask.limit),
      total: sum(totals),
      ...(win.route === MANY ? { profile_totals: totals } : {})
    }
  }

  const body: Body = markPagedByCursor({ ...win.body })

  for (const lane of win.lanes) {
    const want = ask.limits[lane.slice!]
    await deepen(win, [lane], want, ask.get)
    body[lane.slice!] = { ...win.body[lane.slice!], sessions: windowRows([lane], 0, want) }
  }

  body.recents.profiles_truncated = truncatedFlags(win, body.recents, ask.limits.recents)

  return body
}

function truncatedFlags(win: Window, recents: Body, want: number): Record<string, boolean> {
  const lane = win.lanes.find(l => l.slice === 'recents')!
  const shown = new Map<string, number>()
  const left = new Set<string>()

  // `profiles_usage` leaves archived chats out, and a pin brings them in.
  for (const row of rowsOf(recents).filter(row => !row.archived)) {
    shown.set(profileOf(row), (shown.get(profileOf(row)) ?? 0) + 1)
  }

  ;[...lane.held.values()]
    .sort(newestFirst)
    .slice(want)
    .filter(item => !item.row.archived)
    .forEach(item => left.add(profileOf(item.row)))

  return Object.fromEntries(
    Object.keys(recents.profiles_truncated ?? {}).map(name => {
      const total = recents.profiles_usage?.[name]?.sessions
      const more = lane.cursor !== null && (typeof total === 'number' ? (shown.get(name) ?? 0) < total : true)

      return [name, more || left.has(name)]
    })
  )
}

// ── narrowing a broader window ──

interface Source {
  edge: Key | null
  cursor: null | string
  exclude: string[]
  items: Held[]
  pins: Held[]
  profile: string
  /** Null: every source but `exclude`. */
  sources: null | string[]
  token: string
}

function sourcesOf(win: Window): Source[] {
  const f = win.filters

  if (win.route === SIDEBAR) {
    const profile = f.get('recents_profile') || 'all'
    const messaging = csv(f.get('messaging_sources'))
    const shape: Record<Slice, Pick<Source, 'exclude' | 'sources'>> = {
      cron: { exclude: [], sources: ['cron'] },
      messaging: { exclude: csv(f.get('messaging_exclude')), sources: messaging.length ? messaging : null },
      recents: { exclude: csv(f.get('recents_exclude')), sources: null }
    }

    return win.lanes.map(lane => ({ ...part(lane), ...shape[lane.slice!], profile }))
  }

  if (win.route !== MANY || win.lanes.length !== 1 || !plainFilters(f) || f.get('include_internal')) {
    return []
  }

  const named = csv(f.get('source') || f.get('sources'))
  const exclude = csv(f.get('exclude_sources'))

  return [
    {
      ...part(win.lanes[0]),
      exclude: named.length ? exclude : [...exclude, 'tool'],
      profile: f.get('profile') || 'all',
      sources: named.length ? named : null
    }
  ]
}

const part = (lane: Lane) => ({
  cursor: lane.cursor,
  edge: lane.edge,
  items: [...lane.held.values()],
  pins: [...lane.pins.values()],
  token: lane.token
})

const plainFilters = (f: URLSearchParams) =>
  (f.get('archived') || 'exclude') === 'exclude' &&
  (f.get('order') || 'recent') === 'recent' &&
  f.get('min_messages') === '1'

const admits = (s: Pick<Source, 'exclude' | 'sources'>, source: string) =>
  (!s.sources || s.sources.includes(source)) && !s.exclude.includes(source)

function laneFrom(src: Source, profile: string, exclude: string[], sources: null | string[]): Lane {
  // A held `subagent` row means the backend lists delegate runs despite that exclusion.
  const shape = { exclude: sources ? exclude : exclude.filter(s => s !== 'subagent'), sources }
  const mine = (item: Held) =>
    (profile === 'all' || profileOf(item.row) === profile) && admits(shape, String(item.row.source))
  const lane = newLane(src.token, { cursor: src.cursor, edge: src.edge, foreign: true, narrowed: true, stray: true })
  src.items.filter(mine).forEach(item => lane.held.set(rowId(item.row), item))
  src.pins.filter(mine).forEach(item => lane.pins.set(rowId(item.row), item))

  return lane
}

function partOf(filters: URLSearchParams, name: 'exclude_sources' | 'sources', values: string[]): URLSearchParams {
  const out = new URLSearchParams(filters)
  out.delete('exclude_sources')
  out.set(name, values.join(','))

  return out
}

/** Lanes that together hold exactly the list `ask` names, cut from a broader window of the same backend. */
function narrowedLanes(ask: Ask, windows: Window[]): Lane[] {
  const f = ask.filters

  if (ask.route !== MANY || !plainFilters(f) || f.get('include_internal')) {
    return []
  }

  const profile = f.get('profile') || 'all'
  const named = csv(f.get('source') || f.get('sources'))
  const exclude = csv(f.get('exclude_sources'))
  const usable = (s: Source) => s.profile === 'all' || s.profile === profile

  // With several machines connected, each sidebar slice is a window of its own.
  const all = windows.flatMap(win => sourcesOf(win).map(s => ({ ...s, flat: win.route === MANY }))).filter(usable)

  if (named.length) {
    // Only a list by exclusion hides one-shot runs.
    const src = all.find(s => named.every(n => admits(s, n)) && (s.sources || !named.includes('oneshot')))

    return src ? [laneFrom(src, profile, exclude, named)] : []
  }

  for (const wide of all) {
    // A list by exclusion alone. `subagent` decides whether delegate runs are listed, so both sides must agree;
    // the sidebar's slices keep one-shot runs the list hides, so those must be excluded.
    const fits =
      !wide.sources &&
      wide.exclude.includes('subagent') &&
      exclude.includes('subagent') &&
      (exclude.includes('oneshot') || (wide.flat && !wide.exclude.includes('oneshot')))

    if (!fits) {
      continue
    }

    const want = [...new Set([...exclude, 'tool'])]
    const missing = wide.exclude.filter(s => !want.includes(s))

    if (!missing.length) {
      return [laneFrom(wide, profile, want, null)]
    }

    const rest = all.find(s => s.sources && missing.every(m => admits(s, m)))

    if (rest) {
      const others = [...new Set([...want, ...missing])]

      return [
        { ...laneFrom(wide, profile, others, null), filters: partOf(f, 'exclude_sources', others) },
        { ...laneFrom(rest, profile, [], missing), filters: partOf(f, 'sources', missing) }
      ]
    }
  }

  return []
}

// ── the cache ──

function parse(path: string, get: Get): Ask | null {
  const url = new URL(path, 'http://desktop.local')
  const route = url.pathname
  const filters = new URLSearchParams(url.searchParams)
  const mode = filters.get(LIST_SYNC_PARAM) as ListSyncMode
  filters.delete(LIST_SYNC_PARAM)
  const plain = strip(path)

  if (![SIDEBAR, MANY, ONE].includes(route) || UNSUPPORTED_PARAMS.some(p => filters.has(p))) {
    return null
  }

  const count = (name: string, fallback: number) => Math.max(0, Math.floor(Number(filters.get(name) ?? fallback) || 0))
  const limit = count('limit', 20)
  const offset = count('offset', 0)
  const limits = Object.fromEntries(
    SLICES.map(s => [s, Math.max(1, count(`${s}_limit`, SLICE_DEFAULTS[s]))])
  ) as Record<Slice, number>

  for (const name of ['limit', 'offset', 'per_connection', ...SLICES.map(s => `${s}_limit`)]) {
    filters.delete(name)
  }

  filters.sort()

  return limit < 1 ? null : { filters, get, limit, limits, mode, offset, plain, route }
}

const copyOf = (win: Window): Window => ({
  ...win,
  body: { ...win.body },
  lanes: win.lanes.map(lane => ({ ...lane, held: new Map(lane.held), pins: new Map(lane.pins) }))
})

export function createSessionListSync() {
  const windows = new Map<string, Window>()
  const unsupported = new Map<string, number>()
  const stored = new Map<string, number>()
  let reads = 0

  /** Keeps `win` unless a read that started later already stored its own. */
  const remember = (key: string, win: Window, turn: number) => {
    if ((stored.get(key) ?? 0) > turn) {
      return
    }

    stored.set(key, turn)
    windows.delete(key)
    windows.set(key, win)

    while (windows.size > MAX_WINDOWS) {
      const oldest = windows.keys().next().value!
      windows.delete(oldest)
      stored.delete(oldest)
    }
  }

  async function fromHeld(key: string, ask: Ask, turn: number): Promise<Body | null> {
    const kept = windows.get(key)

    if (!kept || Date.now() - kept.readAt > FULL_READ_EVERY_MS) {
      return null
    }

    const win = copyOf(kept)

    try {
      // A later chunk of one walk reads the window its first chunk brought up to date.
      if (ask.offset === 0) {
        await syncAll(win, ask.get)
      }

      const body = await answer(win, ask)

      if (ask.offset === 0) {
        remember(key, win, turn)
      } else if (windows.get(key) === kept) {
        // A continuation extends its snapshot, but did not catch up to a newer turn.
        remember(key, win, stored.get(key)!)
      }

      return body
    } catch (error) {
      // A dropped connection leaves the kept window for the next try.
      if (!recoverable(error)) {
        throw error
      }

      if (windows.get(key) === kept) {
        windows.delete(key)
      }

      return null
    }
  }

  async function fromBroader(backend: string, key: string, ask: Ask, turn: number): Promise<Body | null> {
    if (ask.mode !== 'more') {
      return null
    }

    const prefix = `${backend}\n`
    const held = [...windows]
      .filter(
        ([k, w]) =>
          k.startsWith(prefix) &&
          Date.now() - w.readAt <= FULL_READ_EVERY_MS &&
          !Object.keys(w.body.storage ?? {}).length
      )
      .map(([, w]) => w)
    const lanes = narrowedLanes(ask, held.reverse())

    if (!lanes.some(lane => lane.held.size)) {
      return null
    }

    const win: Window = {
      body: { errors: [], storage: {} },
      filters: ask.filters,
      lanes,
      readAt: Date.now(),
      route: MANY
    }

    try {
      await syncAll(win, ask.get)
      const body = await answer(win, ask)
      remember(key, win, turn)

      return body
    } catch (error) {
      if (!recoverable(error)) {
        throw error
      }

      return null
    }
  }

  async function fromTop(backend: string, key: string, ask: Ask, turn: number): Promise<any> {
    const probe = firstRequest(ask)
    const body = await ask.get(probe)
    const marked = ask.route === SIDEBAR ? body?.recents : body

    if (!marked || typeof marked !== 'object' || !('next_cursor' in marked)) {
      if (!failed(body) && !failed(marked)) {
        unsupported.set(backend, Date.now())
      }

      const whole =
        ask.route === SIDEBAR
          ? SLICES.every(s => ask.limits[s] <= 500)
          : ask.offset === 0 && ask.limit <= capOf(ask.route)

      return whole ? body : ask.get(ask.plain)
    }

    unsupported.delete(backend)

    if (failed(body) || typeof body.changes_token !== 'string') {
      return plainAgain(ask, body)
    }

    try {
      const win = openWindow(ask, body)
      const out = await answer(win, ask)
      remember(key, win, turn)

      return out
    } catch (error) {
      if (!recoverable(error)) {
        throw error
      }

      return ask.get(ask.plain)
    }
  }

  async function serve(backend: string, path: string, get: Get): Promise<any> {
    const ask = parse(path, get)

    if (!ask) {
      return get(strip(path))
    }

    const since = unsupported.get(backend)

    if (since !== undefined && Date.now() - since < REPROBE_AFTER_MS) {
      return get(ask.plain)
    }

    // Each read works on a copy of its own, so none waits behind another for a machine that does not answer.
    const key = `${backend}\n${ask.route}?${ask.filters}`
    // A continuation belongs to the read from the top it continues, also when a reset makes it start over.
    const turn = ask.offset === 0 ? ++reads : (stored.get(key) ?? 0)

    return (
      (await fromHeld(key, ask, turn)) ??
      (await fromBroader(backend, key, ask, turn)) ??
      fromTop(backend, key, ask, turn)
    )
  }

  return { serve }
}

function plainAgain(ask: Ask, body: Body): Promise<any> | any {
  if (ask.offset > 0 || (ask.route !== SIDEBAR && ask.limit > capOf(ask.route))) {
    return ask.get(ask.plain)
  }

  const out = withoutCursorFields(body)

  if (ask.route === SIDEBAR) {
    SLICES.forEach(s => (out[s] = withoutCursorFields(body[s] ?? {})))
  }

  return out
}

/** A refused cursor or token, or a failing changes read, means reading again; a dead connection, a refused
 *  sign-in, a rate limit or an unavailable backend is the caller's. */
function recoverable(error: unknown): boolean {
  if (error instanceof Unusable) {
    return true
  }

  const status =
    Number((error as any)?.statusCode ?? (error as any)?.status) ||
    Number(/^(?:Error: )?(\d{3})\b/.exec(String((error as any)?.message ?? ''))?.[1])

  return [400, 404, 405, 422, 500].includes(status)
}
