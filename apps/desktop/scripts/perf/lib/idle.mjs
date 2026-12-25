// No chat mid-turn: the input of Electron's quit guard. A scenario that returns (or throws) while a
// turn is live leaves the next scenario, or the harness's SIGTERM, facing it; Electron then holds the
// quit behind a "Keep Running" prompt nobody answers headless. Every exit path waits for this.

import { sleep } from './cdp.mjs'

// Through the bundled perf surface (perf-probe.tsx), so a production perf build answers too: its
// renderer loads from file://, where `/src/...` modules cannot be imported. A page without it throws,
// and an unreadable state is never taken as idle.
const NO_WORK = 'window.__PERF_DRIVE__.workingSessions().length === 0'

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
