/** Login startup passes this so the app boots straight into the tray. */
export const START_HIDDEN_FLAG = '--start-hidden'

export function hasStartHiddenFlag(argv: readonly string[]): boolean {
  return argv.includes(START_HIDDEN_FLAG)
}

/** A relaunch the user asked for must come back visible. */
export function withoutStartHiddenFlag(argv: readonly string[]): string[] {
  return argv.filter(arg => arg !== START_HIDDEN_FLAG)
}

/** The flag describes the launch, so only the first window may claim it. */
export function createStartHiddenLatch(argv: readonly string[]): () => boolean {
  let pending = hasStartHiddenFlag(argv)

  return () => {
    const claimed = pending
    pending = false

    return claimed
  }
}
