/**
 * Main-process memo for one Archived load on the Electron merge path (#160495).
 *
 * The renderer reads the archive as `archived=only` pages at offset 0, 500, 1000, ...
 * and the merge answers page k by re-reading every source's prefix through
 * offset + limit in backend-sized sub-pages; a native-ticket gateway answers each of
 * those by re-reading every profile's prefix in turn. The sub-page paths repeat
 * exactly from one page to the next, so without a memo page k re-sends every read of
 * pages 0..k-1: a 10k-row archive behind a remote gateway cost hundreds to thousands
 * of sequential requests, and a remote that timed out on one dropped its rows.
 *
 * While a merge runs `during` a load, the backend transport hands every archived
 * session-list GET to `read`, keyed by the resolved backend descriptor and the path,
 * so each read reaches a backend once per load. A re-dialed backend is a new
 * descriptor and reads fresh; any other request passes straight through.
 *
 * A load starts at a first page: `notePage` sees every renderer request, so one that
 * is answered off the merge path still starts a new load, and a load never reuses an
 * earlier load's rows (a row archived in between shifts every deeper sub-page). A
 * load is dropped `idleMs` after its last read. Reads in flight are shared. A read
 * that throws or reports scan `errors` is forgotten, so a later page retries it; a
 * 400/404 scope rejection is kept, because the older backend's fallback after it is
 * the same on every page. Responses are cloned on the way out: the merge tags rows
 * in place.
 */

import { AsyncLocalStorage } from 'node:async_hooks'

import { isRemoteProfileScopeError } from './profile-session-routing'

interface ReadOptions {
  body?: unknown
  method?: string
  profileScoped?: boolean
  upload?: unknown
}

export interface ArchivedLoadMemo {
  /** Every renderer API request, before it is routed: an archived first page starts
   *  a new load whichever route answers it. `scope` is the pinned connection. */
  notePage(path: unknown, scope: null | string): void
  /** Run one `/api/profiles/sessions` merge in its load; anything but an archived
   *  page runs as it is. */
  during<T>(searchParams: URLSearchParams, scope: null | string, merge: () => Promise<T>): Promise<T>
  /** The backend transport's read-through: `fetch` unless a load is running and this
   *  is one of its session-list reads. */
  read<T>(descriptor: object, path: string, opts: ReadOptions, fetch: () => Promise<T>): Promise<T>
}

interface Load {
  key: string
  reads: Map<string, Promise<unknown>>
  timer?: ReturnType<typeof setTimeout>
}

const MAX_LOADS = 4
const SESSION_LISTS = new Set(['/api/profiles/sessions', '/api/sessions'])

function archivedList(path: string): URL | null {
  let url: URL

  try {
    url = new URL(path, 'http://desktop.local')
  } catch {
    return null // a malformed renderer or plugin path is not an Archived page
  }

  return SESSION_LISTS.has(url.pathname) && url.searchParams.get('archived') === 'only' ? url : null
}

function loadKey(searchParams: URLSearchParams, scope: null | string): string {
  const params = new URLSearchParams(searchParams)
  params.delete('offset')
  params.sort()

  return `${scope ?? ''}\0${params}`
}

function reportsErrors(response: unknown): boolean {
  const errors = response && typeof response === 'object' ? (response as { errors?: unknown }).errors : undefined

  return Array.isArray(errors) && errors.length > 0
}

export function createArchivedLoadMemo({ idleMs = 60_000 }: { idleMs?: number } = {}): ArchivedLoadMemo {
  const loads = new Map<string, Load>()
  const current = new AsyncLocalStorage<Load>()
  const descriptorIds = new WeakMap<object, number>()
  let nextDescriptorId = 0

  const descriptorKey = (descriptor: object) => {
    let id = descriptorIds.get(descriptor)

    if (id === undefined) {
      id = nextDescriptorId++
      descriptorIds.set(descriptor, id)
    }

    return id
  }

  const live = (load: Load) => loads.get(load.key) === load

  // A dropped load holds nothing: the async context of whatever the merge started (a
  // keep-alive socket, a dial) keeps the Load itself reachable, and a merge still
  // holding it reads straight through.
  const drop = (load: Load | undefined) => {
    if (!load) {
      return
    }

    clearTimeout(load.timer)
    load.reads.clear()

    if (live(load)) {
      loads.delete(load.key)
    }
  }

  // Most recently used last; the idle timer never keeps the app alive.
  const touch = (load: Load) => {
    if (!live(load)) {
      return load
    }

    loads.delete(load.key)
    loads.set(load.key, load)
    clearTimeout(load.timer)
    load.timer = setTimeout(() => drop(load), idleMs)
    load.timer.unref?.()

    return load
  }

  const start = (key: string) => {
    drop(loads.get(key))
    const load: Load = { key, reads: new Map() }
    loads.set(key, load)

    for (const oldest of [...loads.keys()].slice(0, -MAX_LOADS)) {
      drop(loads.get(oldest))
    }

    return touch(load)
  }

  const isFirstPage = (searchParams: URLSearchParams) => !(Number(searchParams.get('offset')) > 0)

  return {
    notePage(path, scope) {
      const url = typeof path === 'string' ? archivedList(path) : null

      if (url?.pathname === '/api/profiles/sessions' && isFirstPage(url.searchParams)) {
        start(loadKey(url.searchParams, scope))
      }
    },
    during(searchParams, scope, merge) {
      if (searchParams.get('archived') !== 'only') {
        return merge()
      }

      // A first page takes the load notePage just started for it while that is still empty.
      const key = loadKey(searchParams, scope)
      const running = loads.get(key)
      const reuse = running && (!isFirstPage(searchParams) || running.reads.size === 0)

      return current.run(reuse ? touch(running) : start(key), merge)
    },
    async read(descriptor, path, opts, fetch) {
      const load = current.getStore()
      const method = (opts.method || 'GET').toUpperCase()

      if (!load || !live(load) || method !== 'GET' || opts.body !== undefined || opts.upload || !archivedList(path)) {
        return fetch()
      }

      touch(load)
      const id = `${descriptorKey(descriptor)}\0${opts.profileScoped ? 'scoped' : 'routed'}\0${path}`
      let read = load.reads.get(id)

      if (!read) {
        const pending = fetch()
        const forget = () => load.reads.get(id) === pending && load.reads.delete(id)
        load.reads.set(id, pending)
        pending.then(
          response => reportsErrors(response) && forget(),
          error => isRemoteProfileScopeError(error) || forget()
        )
        read = pending
      }

      const response = await read
      touch(load) // idle counts from the last read's end, so one slow read keeps its load

      return structuredClone(response) as Awaited<ReturnType<typeof fetch>>
    }
  }
}
