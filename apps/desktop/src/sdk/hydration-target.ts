/** Which stored ids a hydration wait accepts as "this conversation".
 *
 * After an automatic reset the gateway's resume reply names the logical owner
 * while the caller opened the physical tip, so the selection can settle on
 * either id. */
export interface HydrationTarget {
  /** The id the caller opened. */
  storedSessionId: string
  /** The tile holding this conversation. The opened id wins over an alias. */
  findTile: <T extends { storedSessionId: string }>(tiles: readonly T[]) => T | undefined
  matches: (id: null | string | undefined) => boolean
  /** Selection fields for the wake-timeout log. */
  selectionDetails: (selectedId: null | string | undefined) => {
    selectedStoredSessionId: string
    selectionSettled: boolean
    storedSessionId: string
  }
}

export function hydrationTarget(storedSessionId: string, aliases: readonly string[] = []): HydrationTarget {
  // Runtime-loaded plugins are untyped, so an alias may not be a string.
  const names = aliases.map(alias => (typeof alias === 'string' ? alias.trim() : '')).filter(Boolean)
  const ids = new Set([storedSessionId, ...names])
  const matches = (id: null | string | undefined) => Boolean(id) && ids.has(id as string)

  return {
    storedSessionId,
    findTile: tiles =>
      tiles.find(tile => tile.storedSessionId === storedSessionId) ?? tiles.find(tile => matches(tile.storedSessionId)),
    matches,
    selectionDetails: selectedId => ({
      selectedStoredSessionId: selectedId ?? '',
      selectionSettled: matches(selectedId),
      storedSessionId
    })
  }
}
