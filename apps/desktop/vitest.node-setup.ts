import { setTimeout as nodeSetTimeout } from 'node:timers'

import { afterAll, afterEach, vi } from 'vitest'

import {
  captureBaselineNodeState,
  hasCapturedBaselineNodeState,
  resetDesktopNodeFileState,
  resetDesktopNodeTestState
} from './src/test/reset-desktop-node-state'

// Snapshot pristine Node worker descriptors on file #1. On file #2+, skip the pre-file reset
// when the previous file's afterAll already left this worker clean; otherwise reset globals
// and the Vite module graph before the next file's imports run (covers filtered `-t` runs
// whose skipped files never execute afterAll), then re-bind hooks to the fresh module graph.
const CLEAN_FOR_NEXT_FILE_SYMBOL = Symbol.for('vitest.desktopNodeCleanForNextFile')
const cleanHolder = globalThis as unknown as Record<symbol, boolean | undefined>
let activeReset = { resetDesktopNodeFileState, resetDesktopNodeTestState }

if (!hasCapturedBaselineNodeState()) {
  captureBaselineNodeState()
} else if (!cleanHolder[CLEAN_FOR_NEXT_FILE_SYMBOL]) {
  resetDesktopNodeFileState()
  activeReset = await import('./src/test/reset-desktop-node-state')
}

cleanHolder[CLEAN_FOR_NEXT_FILE_SYMBOL] = false

// Preload lazily-imported non-English locale catalogs in node unit tests so
// synchronous reads of `TRANSLATIONS.<locale>` keep passing (#174028).
const { loadAllBundledLocales } = await import('./src/i18n/catalog')
await loadAllBundledLocales()

afterEach(() => activeReset.resetDesktopNodeTestState())

afterAll(async () => {
  if (vi.isFakeTimers()) {
    vi.useRealTimers()
  }

  await new Promise<void>(resolve => nodeSetTimeout(resolve, 0))
  // Wait for any un-awaited dynamic import() started by this file to finish walking Vite's
  // shared module graph before resetting globals/modules for the next file on this worker.
  await vi.dynamicImportSettled()
  activeReset.resetDesktopNodeFileState()
  cleanHolder[CLEAN_FOR_NEXT_FILE_SYMBOL] = true
})
