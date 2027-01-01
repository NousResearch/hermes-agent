/**
 * The wipe a soft gateway switch runs over the Library's lists, kept in its own module with no imports so
 * `gateway-switch.ts` can reach it without pulling the list store (and `@/store/connections`) into its graph.
 */
const listeners = new Set<() => void>()

/** Register a wipe; returns its unsubscribe. */
export function onResetLibraryItems(listener: () => void): () => void {
  listeners.add(listener)

  return () => {
    listeners.delete(listener)
  }
}

/** Run every registered wipe. */
export function resetLibraryItems(): void {
  for (const listener of listeners) {
    listener()
  }
}
