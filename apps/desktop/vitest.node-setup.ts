import { setTimeout as nodeSetTimeout } from 'node:timers'

import { afterAll, afterEach, vi } from 'vitest'

import { TRANSLATIONS } from './src/i18n/catalog'
import { seedBundledLocalesForTest } from './src/i18n/catalog-lazy'
import { REDESIGN_OVERLAYS } from './src/i18n/redesign'
import { BOTS_NON_EN_LOCALES } from './src/plugins/hermes-bots/i18n-non-en'
import { seedBotsLocalesForTest } from './src/plugins/hermes-bots/i18n-test-seed'
import { BOTS_REDESIGN_WORDING } from './src/plugins/hermes-bots/redesign-wording'
import {
  captureBaselineNodeState,
  hasCapturedBaselineNodeState,
  resetDesktopNodeFileState,
  resetDesktopNodeTestState
} from './src/test/reset-desktop-node-state'

seedBundledLocalesForTest(TRANSLATIONS, REDESIGN_OVERLAYS)
seedBotsLocalesForTest(BOTS_NON_EN_LOCALES, BOTS_REDESIGN_WORDING)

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
