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

/**
 * The registry rows an update-all request reaches. `excludeIds`: the
 * everything-update flow dispatches the ACTIVE backend through its own
 * detailed-progress path and chains the local client apply LAST (it relaunches
 * the app), so it excludes those ids to avoid double-dispatch. `onlyIds`: the
 * rows a confirm dialog listed, so a machine added after it drew (another
 * window's save) is never updated without being named. No payload keeps every
 * row.
 */
export function updateAllSelection<T extends { id: string }>(connections: T[], payload: unknown): T[] {
  const options = (payload ?? {}) as { excludeIds?: unknown; onlyIds?: unknown }
  const excluded = idSet(options.excludeIds)
  const only = idSet(options.onlyIds)

  return connections.filter(connection => !excluded?.has(connection.id) && (!only || only.has(connection.id)))
}
