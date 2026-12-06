import { defineConfig } from 'oxlint'

import { createSharedConfig } from '../../oxlint.config.shared.mts'

export default defineConfig(
  createSharedConfig({
    tsRules: {
      'typescript/await-thenable': 'error',
      'typescript/no-floating-promises': 'error'
    }
  })
)
