/** The mark a renderer list read carries to the transport that holds its window (`session-list-sync`). */

export const LIST_SYNC_PARAM = 'list_sync'
/** `sync`: catch up, then read on to the depth asked. `more`: the same, and a list not held yet may continue
 *  from a broader one that is. */
export type ListSyncMode = 'more' | 'sync'

export const listSyncQuery = (mode?: ListSyncMode): string => (mode ? `&${LIST_SYNC_PARAM}=${mode}` : '')

const MARK = new RegExp(`([?&])${LIST_SYNC_PARAM}(?:=[^&]*)?(&|$)`)

export const wantsListSync = (path: unknown): path is string => typeof path === 'string' && MARK.test(path)

/** `path` without the mark. */
export function stripListSync(path: string): string {
  let out = path

  while (MARK.test(out)) {
    out = out.replace(MARK, (_m, lead, end) => (end ? lead : ''))
  }

  return out
}

/** Carry the mark of `from` onto params rebuilt from it. */
export function carryListSync(from: URLSearchParams, to: URLSearchParams): URLSearchParams {
  const mode = from.get(LIST_SYNC_PARAM)

  if (mode) {
    to.set(LIST_SYNC_PARAM, mode)
  }

  return to
}

const paged = new WeakSet<object>()

/** Note that `body` was read by cursor to the full depth asked for. */
export function markPagedByCursor<T extends object>(body: T): T {
  paged.add(body)

  return body
}

export const pagedByCursor = (body: unknown): boolean => paged.has(body as object)
