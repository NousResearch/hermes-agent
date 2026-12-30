/**
 * Electron's side of the Archived load memo (#160495, `archived-load-memo.ts`).
 *
 * An archived `/api/profiles/sessions` page reaches its backends through many call
 * paths (the merge's primary or global-remote aggregate, remote-override profiles and
 * registry gateways, a pinned gateway's direct read, and a native-ticket gateway's
 * per-profile reads inside the transport). Instead of threading the load through
 * each, the request runs `around` its load and the backend transport hands every
 * archived session-list GET to `read`.
 *
 * Reads are keyed by the backend a descriptor names, not by the descriptor object:
 * the primary route hands out a fresh `{ ...connection, profile }` on every call. Plain
 * fields count by value and nested objects (a gateway endpoint, headers) by
 * reference, so copies of one connection share reads while a re-dial, which mints new
 * nested objects or changes a value, reads fresh. Anything else runs as it is.
 */

import { AsyncLocalStorage } from 'node:async_hooks'

import { archivedListUrl, type ArchivedLoad, createArchivedLoads } from './archived-load-memo'
import { isRemoteProfileScopeError } from './profile-session-routing'

interface ReadOptions {
  body?: unknown
  method?: string
  profileScoped?: boolean
  upload?: unknown
}

export interface ArchivedLoadContext {
  /** Run one renderer API request; an archived `/api/profiles/sessions` page runs inside
   *  its load (a first page starts one). `scope` is the connection the request is pinned to. */
  around<T>(request: { method?: string; path?: unknown }, scope: null | string, work: () => T): T
  /** The backend transport's read-through. */
  read<T>(descriptor: object, path: string, opts: ReadOptions, fetch: () => Promise<T>): Promise<T>
}

export function createArchivedLoadContext(): ArchivedLoadContext {
  const loads = createArchivedLoads(isRemoteProfileScopeError)
  const current = new AsyncLocalStorage<ArchivedLoad>()
  const referenceIds = new WeakMap<object, number>()
  let nextReferenceId = 0

  const referenceKey = (value: object) => {
    let id = referenceIds.get(value)

    if (id === undefined) {
      id = nextReferenceId++
      referenceIds.set(value, id)
    }

    return `#${id}`
  }

  const descriptorKey = (descriptor: object) =>
    Object.entries(descriptor)
      .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
      .map(([field, value]) =>
        value !== null && (typeof value === 'object' || typeof value === 'function')
          ? `${field}=${referenceKey(value)}`
          : `${field}=${typeof value}:${String(value)}`
      )
      .join('\0')

  return {
    around(request, scope, work) {
      const method = (request.method || 'GET').toUpperCase()
      const url = method === 'GET' && typeof request.path === 'string' ? archivedListUrl(request.path) : null
      const load = url?.pathname === '/api/profiles/sessions' ? loads.begin(url.searchParams, scope ?? '') : null

      return load ? current.run(load, work) : work()
    },
    read(descriptor, path, opts, fetch) {
      const load = current.getStore()
      const method = (opts.method || 'GET').toUpperCase()

      if (!load || method !== 'GET' || opts.body !== undefined || opts.upload || !archivedListUrl(path)) {
        return fetch()
      }

      return load.read(`${descriptorKey(descriptor)}\0${opts.profileScoped ? 'scoped' : 'routed'}`, path, fetch)
    }
  }
}
