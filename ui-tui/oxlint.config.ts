import { defineConfig } from 'oxlint'

import { createSharedConfig } from '../oxlint.config.shared.mts'

export default defineConfig(
  createSharedConfig({
    tsRules: {
      'typescript/await-thenable': 'error'
    },
    overrides: [
      {
        files: ['packages/hermes-ink/**/*.{ts,tsx}'],
        rules: {
          'typescript/consistent-type-imports': 'off',
          'no-constant-condition': 'off',
          'no-empty': 'off',
          'no-redeclare': 'off',
          'react-hooks/exhaustive-deps': 'off'
        }
      }
    ]
  })
)
