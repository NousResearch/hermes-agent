/**
 * The wipe a soft gateway switch runs over the Library's history, kept in its own module with no imports so
 * `gateway-switch.ts` can reach it without pulling the item stores (and `@/store/session`) into its graph.
 */
const listeners = new Set<() => void>()

/** Register a wipe; returns its unsubscribe. */
export function onResetItemHistory(listener: () => void): () => void {
  listeners.add(listener)

  return () => {
    listeners.delete(listener)
  }
}

/** Run every registered wipe. */
export function resetItemHistory(): void {
  for (const listener of listeners) {
    listener()
  }
}
