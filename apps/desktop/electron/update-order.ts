import { type ConnectionTargetFields, connectionTargetKey } from './connection-target'

/**
 * A local update hands control to a detached updater that waits for the
 * Desktop window to exit, so every remote update transaction must settle
 * first — otherwise a managed SSH update can outlive the local updater's
 * exit deadline and abort the whole update.
 */
export async function updateConnectionsBeforeLocal<T extends { kind: string }, R>(
  connections: T[],
  update: (connection: T) => Promise<R>
): Promise<R[]> {
  const results = new Array<R>(connections.length)
  const indexed = connections.map((connection, index) => ({ connection, index }))

  const run = async ({ connection, index }: (typeof indexed)[number]) => {
    results[index] = await update(connection)
  }

  await Promise.all(indexed.filter(({ connection }) => connection.kind !== 'local').map(run))
  await Promise.all(indexed.filter(({ connection }) => connection.kind === 'local').map(run))

  return results
}

const idSet = (ids: unknown): null | Set<string> => (Array.isArray(ids) ? new Set(ids.map(id => String(id))) : null)

/** A row a confirm dialog listed: its id and where that id led when the dialog drew. */
export interface ListedConnectionTarget {
  id: string
  target: string
}

const listedTargets = (rows: unknown): Map<string, string> | null =>
  Array.isArray(rows)
    ? new Map(
        rows
          .filter((row): row is ListedConnectionTarget => typeof row?.id === 'string' && typeof row?.target === 'string')
          .map(row => [row.id, row.target])
      )
    : null

/**
 * The registry rows an update-all request reaches. `excludeIds`: the
 * everything-update flow dispatches the ACTIVE backend through its own
 * detailed-progress path and chains the local client apply LAST (it relaunches
 * the app), so it excludes those ids to avoid double-dispatch. `onlyTargets`:
 * the rows a confirm dialog listed, each bound to the endpoint it named. A
 * machine added after the dialog drew is not reached, and a listed id since
 * pointed at another endpoint is `changed`, never updated: the yes was for the
 * machine the dialog showed. No payload keeps every row.
 */
export function updateAllSelection<T extends ConnectionTargetFields & { id: string }>(
  connections: T[],
  payload: unknown
): { changed: T[]; run: T[] } {
  const options = (payload ?? {}) as { excludeIds?: unknown; onlyTargets?: unknown }
  const excluded = idSet(options.excludeIds)
  const listed = listedTargets(options.onlyTargets)
  const reached = connections.filter(connection => !excluded?.has(connection.id) && (!listed || listed.has(connection.id)))
  const moved = (connection: T) => listed !== null && listed.get(connection.id) !== connectionTargetKey(connection)

  return { changed: reached.filter(moved), run: reached.filter(connection => !moved(connection)) }
}

/** The update-all row for a listed id that now leads elsewhere: refused, never dispatched. */
function targetChangedResult(connection: { id: string; kind: string; label: string }) {
  return {
    connectionId: connection.id,
    kind: connection.kind,
    label: connection.label,
    ok: false,
    reason: 'target-changed',
    skipped: true
  }
}

/**
 * Run an update-all request: the selected rows go through `update` (remotes
 * before the local handoff, results in order), and a listed id since pointed
 * at another endpoint gets a `target-changed` row instead of an update — the
 * confirmation named the old machine.
 */
export async function updateAllConnections<T extends ConnectionTargetFields & { id: string; label: string }, R>(
  connections: T[],
  payload: unknown,
  update: (connection: T) => Promise<R>
): Promise<(R | ReturnType<typeof targetChangedResult>)[]> {
  const { changed, run } = updateAllSelection(connections, payload)

  return [...changed.map(targetChangedResult), ...(await updateConnectionsBeforeLocal(run, update))]
}

/** The update-all row for a URL machine's answer to `POST /api/hermes/update`. */
export function urlUpdateRow<T extends object>(base: T, body: unknown) {
  const answer = (body ?? {}) as { action_id?: unknown; error?: string; message?: string; ok?: boolean }

  if (answer.ok === false) {
    // The backend refused (docker/nix/externally-managed installs): surface ITS message, per row,
    // instead of failing the batch.
    return { ...base, detail: answer.message, ok: false, reason: answer.error || 'backend-refused', skipped: true }
  }

  return {
    ...base,
    // The run this started, or the one already under way: Desktop follows it by this id.
    ...(typeof answer.action_id === 'string' && answer.action_id ? { actionId: answer.action_id } : {}),
    detail: answer.message || 'update started',
    ok: true
  }
}
