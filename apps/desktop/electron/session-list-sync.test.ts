import { afterEach, describe, expect, it, vi } from 'vitest'

import { createBackendJsonFetcher } from './backend-json-fetch'
import { buildSidebarSessionSliceParams, fetchRegistrySessionRows } from './profile-session-routing'
import { createSessionListSync } from './session-list-sync'
import { fakeSessionBackend } from './session-list-sync.test-helpers'

const EXCLUDE = 'cron,oneshot,subagent,tool,telegram'
const side = (limit: number, profile = 'all') =>
  `/api/profiles/sessions/sidebar?recents_profile=${profile}&recents_limit=${limit}&cron_limit=5&messaging_limit=6&recents_exclude=${EXCLUDE}&messaging_sources=telegram`
const flat = (limit: number, extra = '', offset = 0) =>
  `/api/profiles/sessions?limit=${limit}&offset=${offset}&min_messages=1&archived=exclude&order=recent${extra}`

function filled(opts: Parameters<typeof fakeSessionBackend>[0] = {}, n = 40) {
  const b = fakeSessionBackend(opts)
  const profiles = opts.profiles ?? ['default']

  for (let i = 0; i < n; i++) {
    b.add({ id: `c${i}`, last_active: 1000 - Math.floor(i / 2), profile: profiles[i % profiles.length] })
    b.add({ id: `m${i}`, last_active: 1000 - i * 1.5, profile: profiles[i % profiles.length], source: 'telegram' })
  }

  b.add({ id: 'pin', last_active: 10, pinned: true })
  b.add({ id: 'midpin', last_active: 992.5, pinned: true })
  b.add({ id: 'k1', last_active: 500, source: 'cron' })

  return b
}

function client(b: ReturnType<typeof fakeSessionBackend>) {
  const sync = createSessionListSync()

  return {
    read: (path: string, mode = 'sync') => sync.serve('a', `${path}&list_sync=${mode}`, b.get),
    sync
  }
}

/** What the plain read answers, without touching the recorded calls. */
async function plain(b: ReturnType<typeof fakeSessionBackend>, path: string) {
  const [calls, served] = [b.calls.length, b.served.length]
  const out = await b.get(path)
  b.calls.length = calls
  b.served.length = served

  return out
}

afterEach(() => vi.useRealTimers())

describe('session list sync', () => {
  it('answers the first read as the plain read does', async () => {
    const b = filled({ profiles: ['default', 'work'] })
    const { read } = client(b)

    for (const path of [side(10), flat(10), '/api/sessions?limit=10&offset=0&order=recent']) {
      expect(await read(path)).toEqual(await plain(b, path))
    }
  })

  it('reads only the next page on load more and keeps it across refreshes', async () => {
    const b = filled()
    const { read } = client(b)
    await read(side(10))
    b.reset()

    expect(await read(side(20), 'more')).toEqual(await plain(b, side(20)))
    expect(b.rowsServed()).toBe(10)
    b.reset()
    expect(await read(side(20))).toEqual(await plain(b, side(20)))
    expect(b.rowsServed()).toBe(0)
    expect(b.calls).toHaveLength(1)
    expect(b.calls[0].searchParams.has('since')).toBe(true)
  })

  it('applies every kind of change', async () => {
    const b = filled({ profiles: ['default', 'work'] })
    const { read } = client(b)
    await read(side(12))
    await read(flat(12))
    const steps = [
      () => b.add({ id: 'new', last_active: 2000 }),
      () => b.edit('c2', { title: 'renamed' }),
      () => b.edit('c4', { archived: true }),
      () => b.edit('c4', { archived: false }),
      () => b.remove('c6'),
      () => b.edit('c30', { pinned: true }),
      () => b.edit('c30', { pinned: false }),
      () => b.edit('pin', { pinned: false }),
      () => b.edit('c8', { _lineage_ids: ['c8', 'c8b'], _lineage_root_id: 'c8', id: 'c8b' }),
      () => b.edit('c32', { last_active: 3000 }),
      () => b.edit('c34', { title: 'below the window' }),
      () => b.edit('c36', { _key: 2500, _lineage_ids: ['c36', 'c36b'], _lineage_root_id: 'c36', id: 'c36b' }),
      () => b.edit('m0', { archived: true }),
      () => b.add({ id: 'k2', last_active: 900, source: 'cron' })
    ]

    for (const step of steps) {
      step()
      expect(await read(side(12))).toEqual(await plain(b, side(12)))
      expect(await read(flat(12))).toEqual(await plain(b, flat(12)))
    }

    expect(b.calls.filter(c => c.searchParams.has('cursor_paging'))).toHaveLength(2)
  })

  it('keeps the edge row and reads on when rows leave the window', async () => {
    const b = filled()
    const { read } = client(b)
    const edge = (await read(flat(10))).sessions[9].id
    b.edit(edge, { title: 'edge' })
    b.reset()
    expect(await read(flat(10))).toEqual(await plain(b, flat(10)))
    expect(b.rowsServed()).toBe(1)
    b.remove('c0')
    b.edit('c38', { title: 'far below' })
    expect(await read(flat(10))).toEqual(await plain(b, flat(10)))
  })

  it('follows has_more and rereads when too much changed', async () => {
    const b = filled()
    const { read } = client(b)
    await read(flat(10))

    for (let i = 0; i < 450; i++) {
      b.edit('c1', { title: `t${i}` })
    }

    b.reset()
    expect(await read(flat(10))).toEqual(await plain(b, flat(10)))
    expect(b.calls.map(c => c.searchParams.has('since'))).toEqual([true, true, true])

    for (let i = 0; i < 1200; i++) {
      b.edit('c1', { title: `u${i}` })
    }

    b.reset()
    expect(await read(flat(10))).toEqual(await plain(b, flat(10)))
    expect(b.calls.at(-1)!.searchParams.has('cursor_paging')).toBe(true)
  })

  it('reads from the top after a reset or a refused token, and passes other failures on', async () => {
    const b = filled()
    const sync = createSessionListSync()
    let fail: Error | null = null
    const get = (p: string) => (fail && p.includes('since=') ? Promise.reject(fail) : b.get(p))
    const read = () => sync.serve('a', `${flat(10)}&list_sync=sync`, get)
    await read()
    b.restore()
    b.add({ id: 'new', last_active: 5000 })
    expect(await read()).toEqual(await plain(b, flat(10)))

    fail = new Error('400: invalid since')
    b.reset()
    expect(await read()).toEqual(await plain(b, flat(10)))
    expect(b.calls[0].searchParams.has('cursor_paging')).toBe(true)

    fail = new Error('401: no')
    await expect(read()).rejects.toThrow('401')
  })

  it('serves offset chunks of one walk with a single catch-up', async () => {
    const b = filled()
    const { read } = client(b)
    const path = (o: number) => `/api/sessions?limit=15&offset=${o}&order=recent`
    await read(path(0))
    b.reset()
    await read(path(0))
    expect(await read(path(15))).toEqual(await plain(b, path(15)))
    expect(b.calls.filter(c => c.pathname.endsWith('/changes'))).toHaveLength(1)
  })

  it('walks the archived list with live pins after the window', async () => {
    const b = filled()

    for (let i = 0; i < 20; i++) {
      b.edit(`c${i}`, { archived: true })
    }

    const { read } = client(b)
    const path = (o: number) => `/api/profiles/sessions?limit=8&offset=${o}&archived=only&order=recent`

    for (const o of [0, 8, 16]) {
      expect((await read(path(o))).sessions).toEqual((await plain(b, path(o))).sessions)
    }

    b.edit('c25', { archived: true })
    b.edit('c24', { last_active: 5000, pinned: true })
    b.edit('c0', { archived: false })
    expect((await read(path(0))).sessions).toEqual((await plain(b, path(0))).sessions)
  })

  it('goes past the 500-row cap', async () => {
    const b = fakeSessionBackend()

    for (let i = 0; i < 620; i++) {
      b.add({ id: `c${i}`, last_active: 5000 - i })
    }

    const { read } = client(b)
    expect((await read(side(600))).recents.sessions).toHaveLength(600)
    expect((await read(flat(600))).sessions).toHaveLength(600)
  })

  it('continues one agent and one platform from the shared window', async () => {
    const b = filled({ profiles: ['default', 'work'] }, 80)
    const { read } = client(b)
    await read(side(20))
    b.edit('c0', { title: 'moved on' })
    b.reset()

    const agent = flat(30, '&profile=default&exclude_sources=cron,oneshot,subagent,tool')
    const got = await read(agent, 'more')
    expect(got).toEqual(await plain(b, agent))
    expect(b.calls.some(c => c.searchParams.has('cursor_paging'))).toBe(false)
    expect(b.rowsServed()).toBeLessThan(30)

    const local = flat(25, '&profile=work&exclude_sources=cron,oneshot,subagent,tool,telegram')
    b.reset()
    expect(await read(local, 'more')).toEqual(await plain(b, local))
    expect(b.rowsServed()).toBe(15)

    const platform = flat(12, '&profile=all&source=telegram')
    b.reset()
    expect(await read(platform, 'more')).toEqual(await plain(b, platform))
    expect(b.rowsServed()).toBe(6)

    b.edit('m2', { archived: true })
    b.add({ id: 'late', last_active: 4000 })
    expect(await read(agent)).toEqual(await plain(b, agent))
  })

  it('continues one agent from slices held as separate windows', async () => {
    const b = filled({ profiles: ['default', 'work'] }, 80)
    const { read } = client(b)
    await read(flat(20, `&profile=all&exclude_sources=${EXCLUDE}`))
    await read(flat(10, '&profile=all&sources=telegram&exclude_sources=cron,tool,cli'))
    const agent = flat(30, '&profile=default&exclude_sources=cron,oneshot,subagent,tool')
    b.reset()
    expect(await read(agent, 'more')).toEqual(await plain(b, agent))
    expect(b.calls.some(c => c.searchParams.has('cursor_paging'))).toBe(false)
    expect(b.rowsServed()).toBeLessThan(30)
  })

  it('keeps delegate runs a backend lists when continuing from the shared window', async () => {
    const b = filled({ subagents: true })
    b.add({ id: 'sub', last_active: 999.5, source: 'subagent' })
    const { read } = client(b)
    await read(side(10))
    const local = flat(20, `&profile=default&exclude_sources=${EXCLUDE}`)
    b.reset()
    expect(await read(local, 'more')).toEqual(await plain(b, local))
    expect(b.rowsServed()).toBe(10)
  })

  it('places archived pins as each route does', async () => {
    const b = filled()
    b.add({ id: 'kept', archived: true, last_active: 998.5, pinned: true })
    b.add({ id: 'kept2', archived: true, last_active: 990.5, pinned: true })
    const { read } = client(b)
    const paths = (n: number) => [side(n), flat(n), `/api/sessions?limit=${n}&offset=0&order=recent`]

    for (const n of [10, 30]) {
      for (const path of paths(n)) {
        expect(await read(path)).toEqual(await plain(b, path))
      }
    }

    b.edit('kept', { title: 'renamed' })
    b.edit('c1', { archived: true, pinned: true })

    for (const path of paths(30)) {
      expect(await read(path)).toEqual(await plain(b, path))
    }
  })

  it('does not continue from a list that lacks rows the asked one holds', async () => {
    const b = filled()
    const { read } = client(b)
    await read(side(10))
    const wide = flat(20, '&profile=default&exclude_sources=oneshot,subagent')
    expect(await read(wide, 'more')).toEqual(await plain(b, wide))
  })

  it('remembers per backend whether cursors work', async () => {
    const [fresh, old] = [filled(), filled({ cursors: false })]
    const sync = createSessionListSync()
    const read = (name: string, b: typeof fresh, limit = 10) => sync.serve(name, `${side(limit)}&list_sync=sync`, b.get)
    await read('new', fresh)
    expect(await read('old', old)).toEqual(await plain(old, side(10)))
    fresh.reset()
    old.reset()
    await read('new', fresh, 20)
    expect(await read('old', old, 20)).toEqual(await plain(old, side(20)))
    expect(fresh.rowsServed()).toBe(10)
    expect(old.calls.map(c => c.pathname + c.search)).toEqual([
      new URL(side(20), 'http://x').pathname + new URL(side(20), 'http://x').search
    ])
  })

  it('lets is_active lapse and rereads a long-held window', async () => {
    vi.useFakeTimers({ now: 2_000_000_000_000 })
    const b = fakeSessionBackend()
    b.add({ id: 'live', is_active: true, last_active: 2_000_000_000, turn_started_at: 5 })
    const { read } = client(b)
    expect((await read(flat(5))).sessions[0].is_active).toBe(true)
    vi.advanceTimersByTime(301_000)
    expect((await read(flat(5))).sessions[0]).toMatchObject({ is_active: false, turn_started_at: null })
    vi.advanceTimersByTime(31 * 60_000)
    b.reset()
    await read(flat(5))
    expect(b.calls[0].searchParams.has('cursor_paging')).toBe(true)
  })

  it('hands out copies and serializes reads of one window', async () => {
    const b = filled()
    const { read } = client(b)
    const [one, two] = await Promise.all([read(flat(10)), read(flat(10))])
    expect(b.calls.filter(c => c.searchParams.has('cursor_paging'))).toHaveLength(1)
    one.sessions[0].connection_id = 'x'
    expect(two.sessions[0].connection_id).toBeUndefined()
    expect((await read(flat(10))).sessions[0].connection_id).toBeUndefined()
  })

  it('passes other reads through without the mark', async () => {
    const sync = createSessionListSync()
    const seen: string[] = []
    await sync.serve('a', '/api/profiles/sessions?limit=5&search=x&list_sync=sync', async p => seen.push(p))
    expect(seen).toEqual(['/api/profiles/sessions?limit=5&search=x'])
  })
})

describe('session list sync in the Electron transport', () => {
  function transport(backends: Record<string, ReturnType<typeof fakeSessionBackend>>, profiles = ['default']) {
    return createBackendJsonFetcher({
      ensureNativeAccessToken: async () => null,
      fetchJson: async url => {
        const u = new URL(url)

        return u.pathname === '/api/profiles'
          ? { profiles: profiles.map(name => ({ name })) }
          : backends[u.origin].get(u.pathname + u.search)
      },
      fetchJsonViaOauthSession: async () => null
    })
  }

  it('pages the per-profile fan-out of a native gateway', async () => {
    const b = filled({ profiles: ['default', 'work'] })
    const fetchJson = transport({ 'http://gw': b }, ['default', 'work'])
    const d = { baseUrl: 'http://gw', gatewayEndpoint: { instance_id: 'i', profile_id: 'p' } }
    await fetchJson(d, `${side(8)}&list_sync=sync`)
    b.reset()
    const got = await fetchJson(d, `${side(16)}&list_sync=more`)
    expect(b.calls.every(c => c.searchParams.has('since') || c.searchParams.has('before_cursor'))).toBe(true)
    expect(b.calls.every(c => !c.searchParams.has('list_sync'))).toBe(true)
    expect(got).toEqual(await fetchJson(d, side(16)))
  })

  it('mixes a new and an old remote machine under one merged read', async () => {
    const [fresh, old] = [filled({}, 150), filled({ cursors: false }, 150)]
    const fetchJson = transport({ 'http://new': fresh, 'http://old': old })
    const sources = ['new', 'old'].map(id => ({
      backends: [{ descriptor: { baseUrl: `http://${id}` }, profileLabel: null }],
      connectionId: id,
      kind: 'remote'
    }))
    const read = (limit: number, mark: string) =>
      fetchRegistrySessionRows(
        sources,
        buildSidebarSessionSliceParams(new URL(side(limit) + mark, 'http://x').searchParams).recents,
        (d, p) => fetchJson(d, p)
      )
    const ids = (rows: any[]) => rows.map(r => `${r.connection_id}/${r.id}`).sort()
    await read(100, '&list_sync=sync')
    fresh.reset()
    old.reset()
    const got = await read(150, '&list_sync=more')
    expect(fresh.rowsServed()).toBe(50)
    expect(old.rowsServed()).toBeGreaterThan(150)
    expect(ids(got)).toEqual(ids(await read(150, '')))
  })
})
