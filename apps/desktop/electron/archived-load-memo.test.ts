import assert from 'node:assert/strict'

import { afterEach, test, vi } from 'vitest'

import { type ArchivedLoadMemo, createArchivedLoadMemo } from './archived-load-memo'
import { createBackendJsonFetcher } from './backend-json-fetch'
import {
  composeUnifiedSessionResponse,
  fetchPrimaryProfileSessions,
  type RegistrySessionSource
} from './profile-session-routing'
import { mergeRegistrySessionRows } from './registry-session-merge'

interface Row {
  archived: boolean
  connection_id?: string
  id: string
  last_active: number
  pinned: boolean
  profile: string
}

const PAGE = 500

function archivedRows(prefix: string, count: number, newest: number, profile: string): Row[] {
  return Array.from({ length: count }, (_, index) => ({
    archived: true,
    id: `${prefix}${index}`,
    last_active: newest - index,
    pinned: false,
    profile
  }))
}

function window(rows: Row[], query: URLSearchParams) {
  const offset = Number(query.get('offset'))

  return {
    sessions: rows.slice(offset, offset + Number(query.get('limit'))).map(row => ({ ...row })),
    total: rows.length,
    profile_totals: { [rows[0]?.profile ?? 'default']: rows.length }
  }
}

/**
 * The real backend transport over two hosts: the primary answers its own cross-profile
 * list, the studio gateway is a native-ticket gateway, so the transport assembles its
 * list from one read per profile. Every request that reaches a host is logged.
 */
function hosts(local: () => Row[], studio: () => Record<string, Row[]>, memo: ArchivedLoadMemo) {
  const log: string[] = []

  const transport = createBackendJsonFetcher({
    ensureNativeAccessToken: async () => null,
    fetchJsonViaOauthSession: async () => {
      throw new Error('no OAuth here')
    },
    fetchJson: async rawUrl => {
      log.push(rawUrl)
      const url = new URL(rawUrl)

      if (url.host === 'primary') {
        return window(local(), url.searchParams)
      }

      const byProfile = studio()

      return url.pathname === '/api/profiles'
        ? { profiles: Object.keys(byProfile).map(name => ({ name })) }
        : window(byProfile[url.searchParams.get('profile') ?? ''] ?? [], url.searchParams)
    },
    readThrough: memo.read
  })

  return { log, transport }
}

const primary = { baseUrl: 'http://primary' }
const studio = { baseUrl: 'http://studio', gatewayEndpoint: { url: 'wss://studio/gateway' } }
const studioSource: RegistrySessionSource = {
  connectionId: 'studio',
  kind: 'remote',
  backends: [{ descriptor: studio, profileLabel: null }]
}

/** One renderer page, routed and merged the way main.ts does it. */
async function archivedPage(
  memo: ArchivedLoadMemo,
  transport: ReturnType<typeof createBackendJsonFetcher>,
  offset: number
) {
  const path = `/api/profiles/sessions?limit=${PAGE}&offset=${offset}&min_messages=0&archived=only&order=recent&profile=all`
  const searchParams = new URL(path, 'http://desktop.local').searchParams
  memo.notePage(path, null)

  return memo.during(searchParams, null, async () => {
    const base = await fetchPrimaryProfileSessions(searchParams, (_profile, p) => transport(primary, p), {
      prefixForMerge: true
    })
    const remoteParams = new URLSearchParams(searchParams)
    remoteParams.set('limit', String(PAGE + offset))
    remoteParams.set('offset', '0')

    const merged = [...base.sessions]
    const profileTotals = { ...base.profile_totals }
    const getJson = (descriptor: unknown, p: string) => transport(descriptor, p, { timeoutMs: 10_000 })
    const total =
      base.total + (await mergeRegistrySessionRows([studioSource], remoteParams, getJson, merged, profileTotals))
    merged.sort((a: any, b: any) => b.last_active - a.last_active)

    return composeUnifiedSessionResponse(base, merged, offset, PAGE, total, profileTotals, [], { archivedOnly: true })
  })
}

/** The renderer's Archived loader: page until every archived row arrived. */
async function loadArchive(memo: ArchivedLoadMemo, transport: ReturnType<typeof createBackendJsonFetcher>) {
  const seen = new Set<string>()

  for (let offset = 0; offset < 100 * PAGE; offset += PAGE) {
    const response = await archivedPage(memo, transport, offset)

    for (const row of response.sessions as Row[]) {
      seen.add(`${row.connection_id ?? ''}\0${row.id}`)
    }

    if (response.sessions.length === 0 || seen.size >= response.total) {
      return seen
    }
  }

  throw new Error('the archive never finished loading')
}

afterEach(() => {
  vi.useRealTimers()
})

test('an Archived load over a native-ticket gateway sends each session-list read once', async () => {
  const local = archivedRows('l', 40, 99_990, 'default')
  const remote = {
    default: archivedRows('d', 900, 100_000, 'default'),
    'cron-bot': archivedRows('c', 1_300, 99_999, 'cron-bot'),
    work: archivedRows('w', 430, 99_998, 'work')
  }
  const memo = createArchivedLoadMemo()
  const { log, transport } = hosts(
    () => local,
    () => remote,
    memo
  )

  const seen = await loadArchive(memo, transport)

  const remoteRows = Object.values(remote).flat()
  assert.equal(seen.size, local.length + remoteRows.length)
  assert.ok(remoteRows.every(row => seen.has(`studio\0${row.id}`)))
  // Every page re-reads each source's prefix, and the gateway re-reads each profile's prefix
  // for every sub-page; each of those reads still reaches a host once per load.
  const sessionReads = log.filter(url => new URL(url).pathname !== '/api/profiles')
  assert.deepEqual(sessionReads, [...new Set(sessionReads)])
  assert.ok(log.length < 200, `${log.length} requests for ${seen.size} rows`)

  // A sidebar list in the same process is never memoized.
  const sidebarPath = '/api/profiles/sessions?limit=50&offset=0&archived=exclude&profile=all'
  await transport(primary, sidebarPath)
  await memo.during(new URLSearchParams('archived=exclude'), null, () => transport(primary, sidebarPath))
  assert.equal(log.filter(url => url === `http://primary${sidebarPath}`).length, 2)
})

test('an Archived load never serves an earlier load, a failed read or a stale one', async () => {
  vi.useFakeTimers()
  const memo = createArchivedLoadMemo({ idleMs: 1_000 })
  const backend = {}
  const calls: string[] = []
  const reply: Record<string, () => Promise<unknown>> = {}

  const read = (path: string) =>
    memo.read(backend, path, {}, () => {
      calls.push(path)

      return (reply[path] ?? (async () => ({ sessions: [{ id: path }], total: 1 })))()
    })

  const page = <T>(offset: number, work: () => Promise<T>) => {
    const path = `/api/profiles/sessions?archived=only&profile=all&limit=500&offset=${offset}`
    memo.notePage(path, 'studio')

    return memo.during(new URL(path, 'http://x').searchParams, 'studio', work)
  }

  const sub = (offset: number) => `/api/sessions?archived=only&limit=100&offset=${offset}`

  // Reads in flight are shared; hits come back as copies the caller may tag in place.
  await page(0, async () => {
    const [first, second] = (await Promise.all([read(sub(0)), read(sub(0))])) as Array<{ sessions: any[] }>
    first.sessions[0].connection_id = 'tagged'
    assert.equal(second.sessions[0].connection_id, undefined)
  })
  await page(500, () => read(sub(0)))
  assert.deepEqual(calls, [sub(0)])

  // A timeout and a scan error are retried; an older backend's scope rejection is replayed.
  const scopeRejection = Object.assign(new Error('unknown profile'), { statusCode: 400 })
  reply[sub(100)] = async () => {
    throw new Error('timed out')
  }
  reply[sub(200)] = async () => ({ sessions: [], total: 0, errors: [{ profile: 'work', error: 'database is locked' }] })
  reply[sub(300)] = async () => {
    throw scopeRejection
  }

  for (const offset of [1_000, 1_500]) {
    await page(offset, async () => {
      await assert.rejects(read(sub(100)))
      await read(sub(200))
      await assert.rejects(read(sub(300)), scopeRejection)
    })
  }

  assert.equal(calls.filter(path => path === sub(100)).length, 2)
  assert.equal(calls.filter(path => path === sub(200)).length, 2)
  assert.equal(calls.filter(path => path === sub(300)).length, 1)

  // A first page starts a new load even when another route answers it, and the merge still
  // holding the replaced load reads straight through instead of filling it.
  await page(2_000, async () => {
    memo.notePage('/api/profiles/sessions?archived=only&profile=all&limit=500&offset=0', 'studio')
    await read(sub(400))
    await read(sub(400))
  })
  assert.equal(calls.filter(path => path === sub(400)).length, 2)
  await memo.during(new URLSearchParams('archived=only&profile=all&limit=500&offset=500'), 'studio', () => read(sub(0)))
  assert.equal(calls.filter(path => path === sub(0)).length, 2)
  assert.doesNotThrow(() => memo.notePage('//[bad', null))

  // A load idle past idleMs is gone; a different pinned connection never shares one.
  await vi.advanceTimersByTimeAsync(1_000)
  await page(2_500, () => read(sub(0)))
  await memo.during(new URLSearchParams('archived=only&profile=all&limit=500&offset=3000'), 'laptop', () =>
    read(sub(0))
  )
  assert.equal(calls.filter(path => path === sub(0)).length, 4)
})
