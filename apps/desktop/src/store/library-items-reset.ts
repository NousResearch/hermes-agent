/**
 * The wipe a soft gateway switch runs over the Library's lists, and an edited connection over its own, kept in its own module with no imports so
 * `gateway-switch.ts` can reach it without pulling the list store (and `@/store/connections`) into its graph.
 */
const listeners = new Set<(owner?: string) => void>()

/** Register a wipe of one owner's lists, or of every owner's when none is named; returns its unsubscribe. */
export function onResetLibraryItems(listener: (owner?: string) => void): () => void {
  listeners.add(listener)

  return () => {
    listeners.delete(listener)
  }
}

/** Run every registered wipe: over `owner`'s lists, or over all of them. */
export function resetLibraryItems(owner?: string): void {
  for (const listener of listeners) {
    listener(owner)
  }
}
