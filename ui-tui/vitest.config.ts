import { defineConfig } from 'vitest/config'

import { workerSlotLimit } from '../scripts/vitest-worker-slots.mjs'

export default defineConfig(async () => ({
  test: {
    maxWorkers: await workerSlotLimit(),
    exclude: ['dist/**', 'node_modules/**']
  }
}))
