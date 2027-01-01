/** An in-memory backend that speaks the session list routes, with or without cursor paging. */

type Row = Record<string, any>

const csv = (v: null | string) => (v ? v.split(',').filter(Boolean) : [])
const keyOf = (r: Row): [number, number, string] => [
  r._key ?? r.last_active,
  r.started_at ?? 0,
  r._lineage_root_id ?? r.id
]

function cmp(a: Row, b: Row): number {
  const [x, y] = [
    [...keyOf(a), a.profile],
    [...keyOf(b), b.profile]
  ]

  for (let i = 0; i < 4; i++) {
    if (x[i] !== y[i]) {
      return x[i] < y[i] ? 1 : -1
    }
  }

  return 0
}

const at = (r: Row) => `${r.profile}/${r.id}`
const wire = (r: Row) => {
  const { _key, ...rest } = r

  return { ...rest }
}

export function fakeSessionBackend({ cursors = true, profiles = ['default'], subagents = false } = {}) {
  const rows = new Map<string, Row>()
  let log: Row[] = []
  let generation = 0
  const calls: URL[] = []
  const served: number[] = []

  const kept = (exclude: string[]) => (subagents ? exclude.filter(s => s !== 'subagent') : exclude)
  const touch = (r: Row) => log.push({ id: r.id, profile: r.profile })

  const backend = {
    calls,
    served,
    add(r: Row) {
      const row = {
        archived: false,
        message_count: 1,
        pinned: false,
        profile: profiles[0],
        source: 'cli',
        started_at: r.last_active,
        ...r
      }
      rows.set(at(row), row)
      touch(row)
    },
    edit(id: string, patch: Row, profile = profiles[0]) {
      const row = { ...rows.get(`${profile}/${id}`)!, ...patch }
      rows.delete(`${profile}/${id}`)
      rows.set(at(row), row)
      touch(row)
    },
    remove(id: string, profile = profiles[0]) {
      rows.delete(`${profile}/${id}`)
      touch({ id, profile })
    },
    restore() {
      generation += 1
      log = []
    },
    reset() {
      calls.length = 0
      served.length = 0
    },
    rowsServed: () => served.reduce((a, b) => a + b, 0),
    async get(path: string): Promise<any> {
      const url = new URL(path, 'http://backend.test')
      calls.push(url)
      const out = JSON.parse(JSON.stringify(handle(url)))
      served.push(
        (out.sessions ?? []).length +
          ['recents', 'cron', 'messaging'].reduce((n, s) => n + (out[s]?.sessions?.length ?? 0), 0)
      )

      return out
    }
  }

  const scopeOf = (profile: string) => (profile === 'all' ? profiles : [profile])
  const token = (scope: string) => JSON.stringify({ g: generation, n: log.length, scope })
  const open = (t: string) => JSON.parse(t)

  function list(profile: string, keep: (r: Row) => boolean, archived = 'exclude', one = false) {
    const mine = [...rows.values()].filter(r => scopeOf(profile).includes(r.profile) && keep(r)).sort(cmp)
    const inside = mine.filter(r => archived === 'include' || Boolean(r.archived) === (archived === 'only'))

    return { inside, mine, pins: mine.filter(r => r.pinned), trailing: one || archived === 'only', one }
  }

  const totals = (profile: string, inside: Row[]) =>
    Object.fromEntries(scopeOf(profile).map(p => [p, inside.filter(r => r.profile === p).length]))

  function page(l: ReturnType<typeof list>, q: URLSearchParams, limit: number, part = '') {
    const cursor = q.get('before_cursor')
    const after = cursor ? open(cursor).k : null
    const offset = Number(q.get('offset') || 0)
    const paged = cursors && (q.get('cursor_paging') || cursor)

    if (!paged) {
      const order = l.trailing ? l.inside : l.mine.filter(r => l.inside.includes(r) || r.pinned)
      const win = order.slice(offset, offset + limit)
      const tail = l.pins.filter(r => !order.slice(0, offset + limit).includes(r))

      const last = l.trailing && !l.one ? tail.filter(r => !l.inside.includes(r)) : []

      return { sessions: [...win, ...tail.filter(r => !last.includes(r)), ...last].map(wire) }
    }

    const rest = after
      ? l.inside.filter(
          r => !r.pinned && cmp(r, { _key: after[0], id: after[2], profile: after[3], started_at: after[1] }) > 0
        )
      : l.inside
    const win = rest.slice(0, limit)
    const all = after ? win : [...win, ...l.pins.filter(r => !win.includes(r))]
    const last = win[win.length - 1]

    return {
      next_cursor: rest.length > limit ? JSON.stringify({ k: [...keyOf(last), last.profile], part }) : null,
      sessions: all.map(wire),
      ...(q.get('sort_keys') ? { sort_keys: all.map(keyOf) } : {})
    }
  }

  function delta(l: ReturnType<typeof list>, changed: Row[], q: URLSearchParams) {
    const up: Row[] = []
    const gone: Row[] = []

    for (const c of changed) {
      const now = l.mine.find(r => at(r) === at(c) && (l.inside.includes(r) || r.pinned))

      if (now) {
        up.push(now)
      } else {
        gone.push(c)
      }
    }

    up.sort(cmp)

    return {
      deleted: gone,
      deleted_ids: gone.map(c => c.id),
      sessions: up.map(wire),
      ...(q.get('sort_keys') ? { sort_keys: up.map(keyOf) } : {})
    }
  }

  function changes(q: URLSearchParams, scope: string, limit: number, profile: string) {
    const t = open(q.get('since')!)

    if (t.g !== generation || (t.scope !== scope && !q.get('narrow_cursor'))) {
      return null
    }

    const span = log.slice(t.n, t.n + limit)
    const n = t.n + span.length
    const changed = [...new Map(span.filter(c => scopeOf(profile).includes(c.profile)).map(c => [at(c), c])).values()]

    return {
      changed,
      head: {
        errors: [],
        has_more: n < log.length,
        next_token: JSON.stringify({ g: generation, n, scope }),
        reset: false
      }
    }
  }

  const RESET = {
    deleted: [],
    deleted_ids: [],
    errors: [],
    has_more: false,
    next_token: null,
    reset: true,
    sessions: []
  }

  function flat(url: URL) {
    const q = url.searchParams
    const one = url.pathname.startsWith('/api/sessions')
    const profile = one ? profiles[0] : q.get('profile') || 'all'
    const named = csv(q.get('source') || q.get('sources'))
    const exclude = csv(q.get('exclude_sources'))
    const archived = q.get('archived') || 'exclude'
    const l = list(
      profile,
      r => (!named.length || named.includes(r.source)) && !kept(exclude).includes(r.source),
      archived,
      one
    )
    const scope = JSON.stringify([profile, named, exclude, archived])
    const limit = Number(q.get('limit') || 20)

    if (limit > (one ? 100 : 500)) {
      throw Object.assign(new Error('422: too many'), { statusCode: 422 })
    }

    if (cursors && q.get('since')) {
      const c = changes(q, scope, limit, profile)

      if (!c) {
        return RESET
      }

      const d: any = delta(l, c.changed, q)

      if (one) {
        delete d.deleted
      }

      const counted = q.get('with_totals') && (c.changed.length || q.get('narrow_cursor'))

      return {
        ...d,
        ...c.head,
        ...(counted ? (one ? { total: l.inside.length } : { profile_totals: totals(profile, l.inside) }) : {})
      }
    }

    const p: any = page(l, q, limit)

    return {
      ...p,
      errors: [],
      limit,
      offset: Number(q.get('offset') || 0),
      storage: {},
      total: l.inside.length,
      ...(one ? {} : { profile_totals: totals(profile, l.inside) }),
      ...('next_cursor' in p && !q.get('before_cursor') ? { changes_token: token(scope) } : {})
    }
  }

  function sidebar(q: URLSearchParams) {
    const profile = q.get('recents_profile') || 'all'
    const exclude = csv(q.get('recents_exclude'))
    const messaging = csv(q.get('messaging_sources'))
    const lists: Record<string, ReturnType<typeof list>> = {
      cron: list(profile, r => r.source === 'cron'),
      messaging: list(profile, r => messaging.includes(r.source)),
      recents: list(profile, r => !kept(exclude).includes(r.source))
    }
    const cap = (s: string) => Math.min(500, Number(q.get(`${s}_limit`) || 50))
    const scope = JSON.stringify(['side', profile, exclude, messaging])
    const usage = Object.fromEntries(
      Object.entries(totals(profile, lists.recents.inside)).map(([p, n]) => [
        p,
        { cost_usd: 0, sessions: n, tokens: 0 }
      ])
    )
    const mtotals = totals(profile, lists.messaging.inside)
    const names = Object.keys(lists)

    if (cursors && q.get('since')) {
      const c = changes(q, scope, Number(q.get('changes_limit') || 100), profile)

      if (!c) {
        return { ...RESET, cron: RESET, messaging: RESET, recents: RESET }
      }

      const body: any = {
        ...Object.fromEntries(names.map(s => [s, delta(lists[s], c.changed, q)])),
        ...c.head,
        storage: {}
      }

      if (c.changed.length) {
        body.recents.profiles_usage = usage
        Object.assign(body.messaging, { profile_totals: mtotals, total: lists.messaging.inside.length })
      }

      return body
    }

    if (cursors && q.get('before_cursor')) {
      const { part } = open(q.get('before_cursor')!)
      const body: any = Object.fromEntries(names.map(s => [s, { next_cursor: null, sessions: [] }]))
      body[part] = page(lists[part], q, cap(part), part)

      return { ...body, errors: [], storage: {} }
    }

    const body: any = Object.fromEntries(names.map(s => [s, page(lists[s], q, cap(s), s)]))
    const shown = (p: string) => lists.recents.inside.slice(0, cap('recents')).filter(r => r.profile === p).length
    Object.assign(body.recents, {
      profiles_truncated: Object.fromEntries(
        Object.entries(totals(profile, lists.recents.inside)).map(([p, n]) => [p, shown(p) < n])
      ),
      profiles_usage: usage
    })
    Object.assign(body.messaging, { profile_totals: mtotals, total: lists.messaging.inside.length })

    return {
      ...body,
      errors: [],
      storage: {},
      ...(cursors && q.get('cursor_paging') ? { changes_token: token(scope) } : {})
    }
  }

  function handle(url: URL) {
    return url.pathname.endsWith('/sidebar') ? sidebar(url.searchParams) : flat(url)
  }

  return backend
}
