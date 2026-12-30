import assert from 'node:assert/strict'

import { test } from 'vitest'

import { type ArchivedLoadContext, createArchivedLoadContext } from './archived-load-context'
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
function hosts(local: () => Row[], studio: () => Record<string, Row[]>, memo: ArchivedLoadContext) {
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

const primaryConnection = { baseUrl: 'http://primary', headers: { 'X-Hermes': '1' } }
// The primary route hands out a fresh copy of its connection on every call, as ensureBackend does.
const primary = () => ({ ...primaryConnection, profile: 'default' })
const studio = { baseUrl: 'http://studio', gatewayEndpoint: { url: 'wss://studio/gateway' } }
const studioSource: RegistrySessionSource = {
  connectionId: 'studio',
  kind: 'remote',
  backends: [{ descriptor: studio, profileLabel: null }]
}

/** One renderer page, routed and merged the way main.ts does it. */
async function archivedPage(
  memo: ArchivedLoadContext,
  transport: ReturnType<typeof createBackendJsonFetcher>,
  offset: number
) {
  const path = `/api/profiles/sessions?limit=${PAGE}&offset=${offset}&min_messages=0&archived=only&order=recent&profile=all`
  const searchParams = new URL(path, 'http://desktop.local').searchParams

  return memo.around({ path }, null, async () => {
    const base = await fetchPrimaryProfileSessions(searchParams, (_profile, p) => transport(primary(), p), {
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
async function loadArchive(memo: ArchivedLoadContext, transport: ReturnType<typeof createBackendJsonFetcher>) {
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

test('an Archived load over a native-ticket gateway sends each session-list read once', async () => {
  const local = archivedRows('l', 40, 99_990, 'default')
  const remote = {
    default: archivedRows('d', 900, 100_000, 'default'),
    'cron-bot': archivedRows('c', 1_300, 99_999, 'cron-bot'),
    work: archivedRows('w', 430, 99_998, 'work')
  }
  const memo = createArchivedLoadContext()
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
  await transport(primary(), sidebarPath)
  await memo.around({ path: sidebarPath }, null, () => transport(primary(), sidebarPath))
  assert.equal(log.filter(url => url === `http://primary${sidebarPath}`).length, 2)
})

test('a pinned gateway answering its own Archived pages reads each profile sub-page once', async () => {
  const remote = { default: archivedRows('d', 1_400, 100_000, 'default'), work: archivedRows('w', 900, 99_999, 'work') }
  const memo = createArchivedLoadContext()
  const { log, transport } = hosts(
    () => [],
    () => remote,
    memo
  )
  const seen = new Set<string>()

  // No merge: the page goes straight to the gateway, whose transport assembles it per profile.
  for (let offset = 0; offset < 10 * PAGE; offset += PAGE) {
    const path = `/api/profiles/sessions?limit=${PAGE}&offset=${offset}&archived=only&order=recent&profile=all`
    const page = (await memo.around({ path }, 'studio', () => transport({ ...studio }, path))) as {
      sessions: Row[]
      total: number
    }

    page.sessions.forEach(row => seen.add(row.id))

    if (page.sessions.length === 0 || seen.size >= page.total) {
      break
    }
  }

  assert.equal(seen.size, 2_300)
  const profileReads = log.filter(
    url => new URL(url).searchParams.get('profile') !== 'all' && !url.endsWith('/api/profiles')
  )
  assert.deepEqual(profileReads, [...new Set(profileReads)])
})
