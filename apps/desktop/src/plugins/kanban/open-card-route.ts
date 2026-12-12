/**
 * Deep link to one card: `#/kanban?board=<slug>&task=<id>`.
 *
 * Anything that can navigate (a disk plugin's `host.navigate`, a palette row,
 * an OS deep link) opens a card's drawer this way, without importing the
 * kanban plugin. The page reads the request on mount and on every
 * `hashchange`, switches to the board, opens the drawer, then drops the query
 * from the URL so a reload or a later visit does not reopen it.
 */

export interface OpenCardRequest {
  /** Board slug; '' keeps the board the page already shows. */
  board: string
  task: string
}

const TASK_ID = /^[A-Za-z0-9_.:-]{1,80}$/
const BOARD_SLUG = /^[a-z0-9][a-z0-9_-]{0,63}$/

function splitHash(hash: string): [path: string, query: string] {
  const raw = hash.startsWith('#') ? hash.slice(1) : hash
  const at = raw.indexOf('?')

  return at < 0 ? [raw, ''] : [raw.slice(0, at), raw.slice(at + 1)]
}

const isKanbanPath = (path: string) => path === '/kanban' || path === '/kanban/'

/** The request carried by a location hash, or null (other page, no task, malformed ids). */
export function readOpenCardRequest(hash: string): null | OpenCardRequest {
  const [path, query] = splitHash(hash)

  if (!isKanbanPath(path) || !query) {
    return null
  }

  const params = new URLSearchParams(query)
  const task = params.get('task') ?? ''
  const board = params.get('board') ?? ''

  if (!TASK_ID.test(task) || (board !== '' && !BOARD_SLUG.test(board))) {
    return null
  }

  return { board, task }
}

/** The same hash without the request's `board`/`task` params (other params are kept). */
export function stripOpenCardRequest(hash: string): string {
  const [path, query] = splitHash(hash)
  const params = new URLSearchParams(query)

  params.delete('board')
  params.delete('task')
  const rest = params.toString()

  return `#${path}${rest ? `?${rest}` : ''}`
}
