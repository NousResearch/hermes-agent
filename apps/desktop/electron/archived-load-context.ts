/**
 * Electron's side of the Archived load memo (#160495, `archived-load-memo.ts`).
 *
 * The main-process merge reaches its backends through many call paths (the primary
 * or global-remote aggregate, remote-override profiles, registry gateways, and a
 * native-ticket gateway's per-profile reads inside the transport), so instead of
 * threading the load through each, the merge runs `during` its load and the backend
 * transport hands every archived session-list GET to `read`. Reads are keyed by the
 * resolved backend descriptor: a re-dialed or re-pointed backend is a new descriptor
 * and reads fresh. Anything else, or anything outside a merge, runs as it is.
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
  /** Every renderer API request, before it is routed; `scope` is its pinned connection. */
  notePage(path: unknown, scope: null | string): void
  /** Run one `/api/profiles/sessions` merge in its load. */
  during<T>(searchParams: URLSearchParams, scope: null | string, merge: () => Promise<T>): Promise<T>
  /** The backend transport's read-through. */
  read<T>(descriptor: object, path: string, opts: ReadOptions, fetch: () => Promise<T>): Promise<T>
}

export function createArchivedLoadContext(): ArchivedLoadContext {
  const loads = createArchivedLoads(isRemoteProfileScopeError)
  const current = new AsyncLocalStorage<ArchivedLoad>()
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

  return {
    notePage: (path, scope) => loads.notePage(path, scope ?? ''),
    during(searchParams, scope, merge) {
      const load = loads.begin(searchParams, scope ?? '')

      return load ? current.run(load, merge) : merge()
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
