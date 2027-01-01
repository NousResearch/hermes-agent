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
