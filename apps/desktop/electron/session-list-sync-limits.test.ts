import { describe, expect, it } from 'vitest'

import { createBackendJsonFetcher } from './backend-json-fetch'
import { createSessionListSync } from './session-list-sync'
import { wantsListSync } from './session-list-sync-mark'
import { fakeSessionBackend } from './session-list-sync.test-helpers'

const side = (limit: number) =>
  `/api/profiles/sessions/sidebar?recents_profile=all&recents_limit=${limit}&cron_limit=5&messaging_limit=6&recents_exclude=cron,telegram&messaging_sources=telegram`
const flat = (limit: number, offset = 0) =>
  `/api/profiles/sessions?limit=${limit}&offset=${offset}&min_messages=1&archived=exclude&order=recent`

function many(n: number, profiles = ['default']) {
  const b = fakeSessionBackend({ profiles })

  for (let i = 0; i < n; i++) {
    b.add({ id: `c${i}`, last_active: 100_000 - i, profile: profiles[i % profiles.length] })
  }

  return b
}

function transport(get: (path: string) => Promise<any>, profiles = ['default']) {
  return createBackendJsonFetcher({
    ensureNativeAccessToken: async () => null,
    fetchJson: async url => {
      const u = new URL(url)

      return u.pathname === '/api/profiles'
        ? { profiles: profiles.map(name => ({ name })) }
        : get(u.pathname + u.search)
    },
    fetchJsonViaOauthSession: async () => null
  })
}

const tick = () => new Promise(resolve => setTimeout(resolve, 20))

/** A backend that holds every request until released. */
function gate() {
  const held: Array<() => void> = []

  return {
    held,
    pass: () => new Promise<void>(resolve => held.push(resolve)),
    open: () => held.splice(0).forEach(release => release())
  }
}

describe('session list sync limits', () => {
  it('merges native profile reads past 500 recents', async () => {
    const b = many(2100, ['default', 'work'])
    const fetchJson = transport(b.get, ['default', 'work'])
    const d = { baseUrl: 'http://gw', gatewayEndpoint: { instance_id: 'i', profile_id: 'p' } }
    const read = async (n: number) => (await fetchJson(d, `${side(n)}&list_sync=more`)).recents.sessions
    expect(await read(500)).toHaveLength(500)
    b.reset()
    expect(await read(550)).toHaveLength(550)
    expect(b.rowsServed()).toBe(100)
    const deep = await read(2000)
    expect(deep.map((r: any) => r.id)).toEqual(Array.from({ length: 2000 }, (_, i) => `c${i}`))
    expect((await fetchJson(d, side(550))).recents.sessions).toHaveLength(500)
  })

  it('fills the merged prefix in recency order on a gateway without cursors', async () => {
    const profiles = ['default', 'work']
    const b = fakeSessionBackend({ cursors: false, profiles })

    for (let i = 0; i < 700; i++) {
      b.add({ id: `c${i}`, last_active: 100_000 - i })
    }

    for (let i = 0; i < 100; i++) {
      b.add({ id: `w${i}`, last_active: 500 - i, profile: 'work' })
    }

    const fetchJson = transport(b.get, profiles)
    const d = { baseUrl: 'http://gw', gatewayEndpoint: { instance_id: 'i', profile_id: 'p' } }
    await fetchJson(d, `${side(500)}&list_sync=sync`)
    b.reset()
    const { recents } = await fetchJson(d, `${side(550)}&list_sync=more`)
    expect(recents.sessions[500]?.id).toBe('c500')
    expect(recents.sessions[549]?.id).toBe('c549')
    expect(recents.profiles_truncated.default).toBe(true)
    const tail = b.calls.filter(c => c.pathname === '/api/profiles/sessions')
    expect(tail.map(c => ['profile', 'offset', 'limit'].map(k => c.searchParams.get(k)))).toEqual([['default', '500', '50']])
  })

  it('walks one list to 2,000 rows in chunks', async () => {
    const b = many(2100)
    const sync = createSessionListSync()
    const rows: any[] = []

    for (let o = 0; o < 2000; o += 500) {
      rows.push(...(await sync.serve('a', `${flat(500, o)}&list_sync=more`, b.get)).sessions)
    }

    expect(new Set(rows.map(r => r.id)).size).toBe(2000)
  })

  it('starts overlapping reads at once and keeps each within its own time', async () => {
    const b = many(20)
    const g = gate()
    let hang = false
    const fetchJson = transport(async p => {
      if (hang) {
        await g.pass()
        throw new Error('timed out')
      }

      return b.get(p)
    })
    const read = () => fetchJson({ baseUrl: 'http://gw' }, `${flat(10)}&list_sync=sync`)
    await read()
    hang = true
    const all = Promise.allSettled([read(), read(), read(), read()])
    await tick()
    const started = g.held.length
    g.open()
    hang = false
    await all
    expect(started).toBe(4)
    b.reset()
    expect((await read()).sessions).toHaveLength(10)
    expect(b.calls.map(c => c.searchParams.has('since'))).toEqual([true])
  })

  it('keeps the new page boundary when an older walk reads its tail during catch-up', async () => {
    const b = many(600)
    const sync = createSessionListSync()
    const read = (offset: number, get = b.get) =>
      sync.serve('a', `${flat(offset ? 50 : 500, offset)}&list_sync=sync`, get)
    await read(0)
    await read(500)
    await read(0)
    b.add({ id: 'new', last_active: 200_000 })
    const g = gate()
    const fresh = read(0, async path => {
      await g.pass()

      return b.get(path)
    })
    const tail = read(500)
    await tick()
    g.open()
    await tail
    expect((await fresh).sessions[499].id).toBe('c498')
    expect((await read(500)).sessions[0].id).toBe('c499')
  })

  it('keeps the refreshed page boundary when an older continuation restarts during a reset', async () => {
    const b = many(600)
    const sync = createSessionListSync()
    const read = (offset: number, get = b.get) =>
      sync.serve('a', `${flat(offset ? 50 : 500, offset)}&list_sync=sync`, get)
    await read(0)
    b.restore()
    const restarting = gate()
    const ready = restarting.pass()
    const g = gate()
    const fresh = read(0, async path => {
      if (path.includes('cursor_paging=')) {
        restarting.open()
        await g.pass()
      }

      return b.get(path)
    })
    await ready
    const tail = read(500)
    await tick()
    b.add({ id: 'new', last_active: 200_000 })
    g.open()
    await tail
    expect((await fresh).sessions[499].id).toBe('c498')
    expect((await read(500)).sessions[0].id).toBe('c499')
  })

  it('gives overlapping reads whole answers', async () => {
    const b = many(40)
    const sync = createSessionListSync()
    const read = (n: number) => sync.serve('a', `${side(n)}&list_sync=sync`, b.get)
    await read(10)
    b.remove('c0')
    b.edit('c30', { last_active: 200_000 })
    const [one, two] = await Promise.all([read(20), read(30)])
    expect(one).toEqual(await b.get(side(20)))
    expect(two).toEqual(await b.get(side(30)))
    expect(await read(30)).toEqual(await b.get(side(30)))
  })

  it('does not let an older overlapping read replace a newer window', async () => {
    const b = many(40)
    const sync = createSessionListSync()
    const read = (n: number, get = b.get) => sync.serve('a', `${flat(n)}&list_sync=sync`, get)
    await read(10)
    const g = gate()
    const slow = read(10, async p => {
      const out = await b.get(p)
      await g.pass()

      return out
    })
    await tick()
    const quick = read(30)
    await tick()
    g.open()
    await Promise.all([slow, quick])
    b.reset()
    await read(30)
    expect(b.rowsServed()).toBe(0)
  })

  it('stops deepening when a page brings nothing and the cursor stays', async () => {
    const b = many(40)
    const sync = createSessionListSync()
    let stuck = 0
    const get = async (p: string) => {
      const cursor = new URL(p, 'http://x').searchParams.get('before_cursor')

      if (!cursor) {
        return b.get(p)
      }

      if (++stuck > 50) {
        throw new Error('endless')
      }

      return { next_cursor: cursor, sessions: [], sort_keys: [] }
    }
    await sync.serve('a', `${flat(10)}&list_sync=sync`, get)
    expect(await sync.serve('a', `${flat(20)}&list_sync=more`, get)).toEqual(await b.get(flat(20)))
    expect(stuck).toBeLessThan(5)
  })

  it('matches only the exact parameter name', async () => {
    const seen: string[] = []
    const fetchJson = transport(async p => seen.push(p))
    const other = '/api/profiles/sessions?limit=5&my_list_sync=1'
    expect(wantsListSync(other)).toBe(false)
    expect(wantsListSync('/api/sessions?q=list_sync=1')).toBe(false)
    expect(wantsListSync('/api/sessions?list_sync=sync')).toBe(true)
    await fetchJson({ baseUrl: 'http://gw' }, other)
    await fetchJson({ baseUrl: 'http://gw' }, '/api/sessions?search=x&list_sync&list_sync=a&list_sync=b&limit=5')
    expect(seen).toEqual([other, '/api/sessions?search=x&limit=5'])
  })
})

describe('session list sync under repetition and overlap', () => {
  it('stops deepening when every page repeats the last row under a new cursor', async () => {
    const b = many(40)
    const sync = createSessionListSync()
    let pages = 0
    let last: any
    const get = async (p: string) => {
      if (p.includes('before_cursor=')) {
        if (++pages > 50) {
          throw new Error('endless')
        }

        return { next_cursor: `again${pages}`, sessions: [last.sessions.at(-1)], sort_keys: [last.sort_keys.at(-1)] }
      }

      const out = await b.get(p)
      last = out.next_cursor ? out : last

      return out
    }
    await sync.serve('a', `${flat(10)}&list_sync=sync`, get)
    expect(await sync.serve('a', `${flat(20)}&list_sync=more`, get)).toEqual(await b.get(flat(20)))
    expect(pages).toBeLessThan(5)
  })

  it.each(Array.from({ length: 16 }, (_, i) => i + 1))('keeps the newest window across row 500 after overlapping walks (seed %i)', async seed => {
    let state = seed * 7919
    const rand = (n: number) => {
      state = (state * 48271) % 2147483647

      return state % n
    }
    const wait = async () => {
      for (let i = rand(6); i > 0; i--) {
        await new Promise(resolve => setImmediate(resolve))
      }
    }
    const b = many(560)
    const live = Array.from({ length: 560 }, (_, i) => `c${i}`)
    let clock = 200_000
    const change = () => {
      const op = rand(3)
      const at = rand(live.length)

      if (op === 0) {
        live.push(`n${clock}`)
        b.add({ id: `n${clock}`, last_active: clock++ })
      } else if (op === 1) {
        b.edit(live[at], { last_active: clock++ })
      } else {
        b.remove(live.splice(at, 1)[0])
      }
    }
    const sync = createSessionListSync()
    const slow = async (p: string) => {
      await wait()
      const out = await b.get(p)
      await wait()

      return out
    }
    const read = (offset: number, get = b.get) =>
      sync.serve('a', `${flat(offset ? 40 : 500, offset)}&list_sync=sync`, get)
    const ids = (body: any) => body.sessions.map((r: any) => r.id)
    const truth = async () => [...ids(await b.get(flat(500))), ...ids(await b.get(flat(40, 500)))]
    /** The newest read from the top, held at the request that brings its rows. */
    const newest = (restored: boolean) => {
      const g = gate()
      let held = true
      const head = read(0, async p => {
        if (held && (!restored || p.includes('cursor_paging='))) {
          held = false
          await g.pass()
        }

        return b.get(p)
      })

      return { head, open: g.open }
    }
    await read(0)

    for (let round = 0; round < 4; round++) {
      change()
      const older = Array.from({ length: 1 + rand(3) }, () => read(0, slow))
      await Promise.all(older)

      for (let i = 0; i <= rand(2); i++) {
        change()
      }

      const tails = older.map(async () => {
        await wait()
        await read(500, slow)
      })

      const restored = rand(2) === 1

      if (restored) {
        b.restore() // every token is refused, so each read starts over
      }

      const last = newest(restored)
      await Promise.all(tails.slice(0, 1 + rand(tails.length)))
      change() // the tails read before it, the newest head after it
      const want = await truth()
      last.open()
      const head = ids(await last.head)
      await Promise.all(tails)
      expect([...head, ...ids(await read(500))]).toEqual(want)
    }
  })

  it.each(Array.from({ length: 12 }, (_, i) => i + 1))('answers as the plain read when a reply is malformed (seed %i)', async seed => {
    let state = seed * 104_729
    const rand = (n: number) => {
      state = (state * 48271) % 2147483647

      return state % n
    }
    const b = many(60, ['default', 'work'])
    const broken: Array<(slice: any, body: any) => void> = [
      slice => (slice.sort_keys = slice.sort_keys?.map(() => null)),
      slice => (slice.sort_keys = slice.sort_keys?.map(() => [1])),
      slice => (slice.sort_keys = undefined),
      slice => (slice.sessions = slice.sessions.map(() => null)),
      slice => (slice.deleted = [null]),
      slice => Object.assign(slice, { deleted: undefined, deleted_ids: 7 }),
      (slice, body) => {
        slice.sessions = []
        slice.sort_keys = []
        slice.next_cursor = body.next_token ? undefined : `stuck${rand(1e6)}`
        body.next_token = undefined
      }
    ]
    const get = async (path: string) => {
      const body = await b.get(path)

      // Only the replies with cursor fields: a broken plain reply has nothing to fall back to.
      if (/cursor_paging=|before_cursor=|since=/.test(path) && rand(2)) {
        const slice = body.recents ?? body
        broken[rand(broken.length)](slice, body)
      }

      return body
    }
    const sync = createSessionListSync()

    for (let round = 0; round < 12; round++) {
      b.edit(`c${2 * rand(30)}`, { title: `t${round}` })
      const path = rand(2) ? flat(5 + rand(40)) : side(5 + rand(40))
      expect(await sync.serve('a', `${path}&list_sync=sync`, get)).toMatchObject(await b.get(path))
    }
  })

  it('stops after many pages when a backend never reaches the depth asked for', async () => {
    const b = many(40)
    let pages = 0
    const get = async (path: string) => {
      if (!path.includes('before_cursor=')) {
        return b.get(path)
      }

      pages += 1
      const at = 50_000 - pages

      // One new row a page: progress, but no end to it.
      return { next_cursor: `p${pages}`, sessions: [{ id: `x${pages}`, last_active: at }], sort_keys: [[at, at, `x${pages}`]] }
    }
    const sync = createSessionListSync()
    await sync.serve('a', `${flat(10)}&list_sync=sync`, get)
    expect(await sync.serve('a', `${flat(480)}&list_sync=more`, get)).toEqual(await b.get(flat(480)))
    expect(pages).toBeLessThanOrEqual(200)
  })

  it('shows a pin once when a later page repeats it, and counts archived pins out of what is shown', async () => {
    const b = many(40)
    b.add({ id: 'old', archived: true, last_active: 10, pinned: true })
    const pin = (await b.get(flat(5))).sessions.find((r: any) => r.id === 'old')
    const sync = createSessionListSync()
    const get = async (path: string) => {
      const body = await b.get(path)

      return path.includes('before_cursor=') && !path.includes('sidebar')
        ? { ...body, sessions: [...body.sessions, pin], sort_keys: [...body.sort_keys, [10, 10, 'old']] }
        : body
    }
    await sync.serve('a', `${flat(10)}&list_sync=sync`, get)
    const { sessions } = await sync.serve('a', `${flat(20)}&list_sync=more`, get)
    expect(sessions.filter((r: any) => r.id === 'old')).toHaveLength(1)

    for (const n of [39, 40]) {
      const path = side(n)
      const { recents } = await sync.serve('a', `${path}&list_sync=sync`, get)
      expect(recents.profiles_truncated).toEqual((await b.get(path)).recents.profiles_truncated)
    }
  })
})
