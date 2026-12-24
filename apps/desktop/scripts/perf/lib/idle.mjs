// No chat mid-turn: the input of Electron's quit guard. A scenario that returns (or throws) while a
// turn is live leaves the next scenario, or the harness's SIGTERM, facing it; Electron then holds the
// quit behind a "Keep Running" prompt nobody answers headless. Every exit path waits for this.

import { sleep } from './cdp.mjs'

const NO_WORK = `import('/src/store/session-states.ts').then(m => m.$workingSessionIds.get().length === 0)`

/** Resolves true once no chat is mid-turn, false after `timeoutMs` (or if the page cannot answer). */
export async function waitIdle(cdp, timeoutMs) {
  const deadline = Date.now() + timeoutMs

  while (Date.now() < deadline) {
    try {
      if (await cdp.eval(NO_WORK)) {
        return true
      }
    } catch {
      return false
    }

    await sleep(100)
  }

  return false
}
