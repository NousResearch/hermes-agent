// Neutral seam so `clearAllSessionStates` can reset the durable status
// projection without importing it (the projection itself depends on
// `$sessionStates`).
let resetHook: (() => void) | null = null

export function registerDurableStatusReset(hook: (() => void) | null): void {
  resetHook = hook
}

export function resetDurableStatusCaches(): void {
  resetHook?.()
}
