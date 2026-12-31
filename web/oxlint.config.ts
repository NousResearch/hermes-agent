import { defineConfig } from 'oxlint'

import { recommendedJsRules } from '../oxlint.config.shared.mts'

export default defineConfig({
  plugins: ['eslint', 'typescript', 'react'],
  categories: { correctness: 'off' },
  env: { builtin: true, browser: true },
  options: { typeAware: true, reportUnusedDisableDirectives: 'error' },
  ignorePatterns: ['dist/**', '**/node_modules/**'],
  rules: {},
  overrides: [
    {
      files: ['**/*.{ts,tsx}'],
      rules: {
        ...recommendedJsRules,
        'no-undef': 'off',
        'no-unused-vars': 'off',
        // typescript-eslint recommended rules
        'no-var': 'error',
        'prefer-const': 'error',
        'prefer-rest-params': 'error',
        'prefer-spread': 'error',
        'typescript/ban-ts-comment': 'error',
        'typescript/no-array-constructor': 'error',
        'typescript/no-duplicate-enum-values': 'error',
        'typescript/no-empty-object-type': 'error',
        'typescript/no-explicit-any': 'error',
        'typescript/no-extra-non-null-assertion': 'error',
        'typescript/no-misused-new': 'error',
        'typescript/no-namespace': 'error',
        'typescript/no-non-null-asserted-optional-chain': 'error',
        'typescript/no-require-imports': 'error',
        'typescript/no-this-alias': 'error',
        'typescript/no-unnecessary-type-constraint': 'error',
        'typescript/no-unsafe-declaration-merging': 'error',
        'typescript/no-unsafe-function-type': 'error',
        'typescript/no-unused-expressions': 'error',
        'typescript/no-unused-vars': 'error',
        'typescript/no-wrapper-object-types': 'error',
        'typescript/prefer-as-const': 'error',
        'typescript/prefer-namespace-keyword': 'error',
        'typescript/triple-slash-reference': 'error',
        // Type-aware rules via oxlint-tsgolint
        'typescript/await-thenable': 'error',
        'typescript/no-array-delete': 'error',
        'typescript/no-duplicate-type-constituents': 'error',
        'typescript/no-floating-promises': 'warn',
        'typescript/no-for-in-array': 'error',
        'typescript/restrict-plus-operands': 'error',
        // React hooks + refresh rules (mirrors eslint-plugin-react-hooks recommended)
        'react-hooks/rules-of-hooks': 'error',
        'react-hooks/exhaustive-deps': 'warn',
        'react-hooks/immutability': 'error',
        'react-hooks/set-state-in-render': 'error',
        'react-hooks/use-memo': 'error',
        'react-hooks/globals': 'error',
        'react-hooks/error-boundaries': 'error',
        'react-hooks/purity': 'error',
        'react-hooks/incompatible-library': 'warn',
        'react-hooks/unsupported-syntax': 'warn',
        'react/only-export-components': ['warn', { allowConstantExport: true }],
        'react-hooks/set-state-in-effect': 'warn',
        'react-hooks/refs': 'warn',
        'react-hooks/preserve-manual-memoization': 'warn',
        'react-hooks/static-components': 'warn'
      }
    }
  ]
})
