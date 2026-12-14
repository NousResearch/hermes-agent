import { defineConfig } from 'oxlint'

import { createSharedConfig } from '../../../oxlint.config.shared.mts'

export default defineConfig(
  createSharedConfig({
    // oxlint 1.94 rejects every `options.*` key in a non-root config; the root
    // ui-tui config (and its hermes-ink overrides) carries the options.
    includeOptions: false,
    tsRules: {
      'typescript/await-thenable': 'error',
      'typescript/consistent-type-imports': 'off',
      'no-constant-condition': 'off',
      'no-empty': 'off',
      'no-redeclare': 'off',
      'react-hooks/exhaustive-deps': 'off'
    }
  })
)
