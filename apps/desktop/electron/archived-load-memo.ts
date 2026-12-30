/**
 * The read memo for one Archived load (#160495), shared by Electron's request path
 * (`archived-load-context.ts`) and the webapp's browser merge; it imports nothing, so
 * the renderer bundle can carry it.
 *
 * The renderer reads the archive as `archived=only` pages at offset 0, 500, 1000, ...
 * and both merges answer page k by re-reading every source's prefix through
 * offset + limit in backend-sized sub-pages (a native-ticket gateway re-reads every
 * profile's prefix for each of those). The sub-page paths repeat exactly from one
 * page to the next, so without a memo page k re-sends every read of pages 0..k-1: a
 * 10k-row archive behind a remote gateway cost hundreds to thousands of sequential
 * requests, and a remote that timed out on one dropped its rows. With the memo each
 * read reaches a backend once per load.
 *
 * A load starts at a first page, so a load never reuses an earlier load's rows (a row
 * archived in between shifts every deeper sub-page); `notePage` lets a caller whose
 * first page can be answered off the memoized path still start one. A load is dropped
 * a minute after its last read ends (never while a read runs) and then holds nothing:
 * a merge still holding it reads straight through. Reads in flight are
 * shared. A read that throws or reports scan `errors` is forgotten, so a later page
 * retries it; a rejection `keepRejection` accepts (an older backend's 400/404, whose
 * fallback is the same on every page) is replayed. Responses are cloned on the way
 * out: the merges tag rows in place.
 */

export interface ArchivedLoad {
  /** `fetch`, unless this load already read `path` from `owner` (the backend's identity). */
  read<T>(owner: string, path: string, fetch: () => Promise<T>): Promise<T>
}

export interface ArchivedLoads {
  /** The webapp's hook: every all-profiles list request, before it is routed, so a
   *  first page answered off the memoized path still starts a load. `scope` names the
   *  connection (and profile) the request belongs to. */
  notePage(path: unknown, scope: string): void
  /** The load an `/api/profiles/sessions` page reads through, or null when the page
   *  is not an Archived one. */
  begin(searchParams: URLSearchParams, scope: string): ArchivedLoad | null
}

interface Load {
  inFlight: number
  key: string
  reads: Map<string, Promise<unknown>>
  timer?: ReturnType<typeof setTimeout>
}

const IDLE_MS = 60_000
const MAX_LOADS = 4
const SESSION_LISTS = new Set(['/api/profiles/sessions', '/api/sessions'])

/** The parsed path when it is an archived session list, else null. */
export function archivedListUrl(path: string): URL | null {
  let url: URL

  try {
    url = new URL(path, 'http://desktop.local')
  } catch {
    return null // a malformed renderer or plugin path is not an Archived page
  }

  return SESSION_LISTS.has(url.pathname) && url.searchParams.get('archived') === 'only' ? url : null
}

function loadKey(searchParams: URLSearchParams, scope: string): string {
  const params = new URLSearchParams(searchParams)
  params.delete('offset')
  params.sort()

  return `${scope}\0${params}`
}

function reportsErrors(response: unknown): boolean {
  const errors = response && typeof response === 'object' ? (response as { errors?: unknown }).errors : undefined

  return Array.isArray(errors) && errors.length > 0
}

const isFirstPage = (searchParams: URLSearchParams) => !(Number(searchParams.get('offset')) > 0)

export function createArchivedLoads(keepRejection: (error: unknown) => boolean): ArchivedLoads {
  const loads = new Map<string, Load>()
  const live = (load: Load) => loads.get(load.key) === load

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

  // Most recently used last; the idle timer never keeps a process alive. A load with a read
  // still running is not idle: the read's end re-arms the timer.
  const touch = (load: Load) => {
    if (!live(load)) {
      return load
    }

    loads.delete(load.key)
    loads.set(load.key, load)
    clearTimeout(load.timer)
    load.timer = setTimeout(() => load.inFlight === 0 && drop(load), IDLE_MS)
    ;(load.timer as { unref?: () => void }).unref?.()

    return load
  }

  const start = (key: string) => {
    drop(loads.get(key))
    const load: Load = { inFlight: 0, key, reads: new Map() }
    loads.set(key, load)

    for (const oldest of [...loads.keys()].slice(0, -MAX_LOADS)) {
      drop(loads.get(oldest))
    }

    return touch(load)
  }

  const reader = (load: Load): ArchivedLoad => ({
    async read(owner, path, fetch) {
      if (!live(load)) {
        return fetch()
      }

      touch(load)
      const id = `${owner}\0${path}`
      let read = load.reads.get(id)

      if (!read) {
        const pending = fetch()
        const forget = () => load.reads.get(id) === pending && load.reads.delete(id)
        load.reads.set(id, pending)
        pending.then(
          response => reportsErrors(response) && forget(),
          error => keepRejection(error) || forget()
        )
        read = pending
      }

      load.inFlight += 1
      let response: unknown

      try {
        response = await read
      } finally {
        load.inFlight -= 1
        touch(load) // idle counts from the last read's end
      }

      return structuredClone(response) as Awaited<ReturnType<typeof fetch>>
    }
  })

  return {
    notePage(path, scope) {
      const url = typeof path === 'string' ? archivedListUrl(path) : null

      if (url?.pathname === '/api/profiles/sessions' && isFirstPage(url.searchParams)) {
        start(loadKey(url.searchParams, scope))
      }
    },
    begin(searchParams, scope) {
      if (searchParams.get('archived') !== 'only') {
        return null
      }

      // A first page starts a load, or takes the one notePage just started for it while empty.
      const key = loadKey(searchParams, scope)
      const running = loads.get(key)
      const reuse = running && (!isFirstPage(searchParams) || running.reads.size === 0)

      return reader(reuse ? touch(running) : start(key))
    }
  }
}
