import { defineConfig } from 'vitest/config'

import { workerSlotLimit } from '../scripts/vitest-worker-slots.mjs'

export default defineConfig(async () => ({
  test: {
    maxWorkers: await workerSlotLimit(),
    setupFiles: ['./vitest.setup.ts'],
    exclude: ['dist/**', 'node_modules/**']
  }
}))
