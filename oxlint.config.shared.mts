import type { DummyRuleMap, OxlintConfig } from 'oxlint'

/**
 * Shared Oxlint configuration for all Hermes TS workspaces.
 *
 * Ports eslint.config.shared.mjs natively in Oxlint (plus JS plugins for
 * perfectionist sorting and unused-imports autofix, and type-aware rules via
 * oxlint-tsgolint).
 */

export const recommendedJsRules: DummyRuleMap = {
  'constructor-super': 'error',
  'for-direction': 'error',
  'getter-return': 'error',
  'no-async-promise-executor': 'error',
  'no-case-declarations': 'error',
  'no-class-assign': 'error',
  'no-compare-neg-zero': 'error',
  'no-cond-assign': 'error',
  'no-const-assign': 'error',
  'no-constant-binary-expression': 'error',
  'no-constant-condition': 'error',
  'no-control-regex': 'error',
  'no-debugger': 'error',
  'no-delete-var': 'error',
  'no-dupe-class-members': 'error',
  'no-dupe-else-if': 'error',
  'no-dupe-keys': 'error',
  'no-duplicate-case': 'error',
  'no-empty': 'error',
  'no-empty-character-class': 'error',
  'no-empty-pattern': 'error',
  'no-empty-static-block': 'error',
  'no-ex-assign': 'error',
  'no-extra-boolean-cast': 'error',
  'no-fallthrough': ['error', { allowEmptyCase: true }],
  'no-func-assign': 'error',
  'no-global-assign': 'error',
  'no-import-assign': 'error',
  'no-invalid-regexp': 'error',
  'no-irregular-whitespace': 'error',
  'no-loss-of-precision': 'error',
  'no-misleading-character-class': 'error',
  'no-new-native-nonconstructor': 'error',
  'no-nonoctal-decimal-escape': 'error',
  'no-obj-calls': 'error',
  'no-prototype-builtins': 'error',
  'no-redeclare': 'error',
  'no-regex-spaces': 'error',
  'no-self-assign': 'error',
  'no-setter-return': 'error',
  'no-shadow-restricted-names': 'error',
  'no-sparse-arrays': 'error',
  'no-this-before-super': 'error',
  'no-undef': 'error',
  'no-unexpected-multiline': 'error',
  'no-unsafe-finally': 'error',
  'no-unsafe-negation': 'error',
  'no-unsafe-optional-chaining': 'error',
  'no-unused-labels': 'error',
  'no-unused-private-class-members': 'error',
  'no-unused-vars': 'error',
  'no-useless-backreference': 'error',
  'no-useless-catch': 'error',
  'no-useless-escape': 'error',
  'no-with': 'error',
  'require-yield': 'error',
  'use-isnan': 'error',
  'valid-typeof': 'error'
}

export const sharedTsRules: DummyRuleMap = {
  curly: ['error', 'all'],
  'no-fallthrough': ['error', { allowEmptyCase: true }],
  'no-undef': 'off',
  'no-unused-vars': 'off',
  'perfectionist/sort-exports': ['error', { order: 'asc', type: 'natural' }],
  'perfectionist/sort-imports': [
    'error',
    {
      groups: ['side-effect', 'builtin', 'external', 'internal', 'parent', 'sibling', 'index'],
      order: 'asc',
      type: 'natural'
    }
  ],
  'perfectionist/sort-jsx-props': ['error', { order: 'asc', type: 'natural' }],
  'perfectionist/sort-named-exports': ['error', { order: 'asc', type: 'natural' }],
  'perfectionist/sort-named-imports': ['error', { order: 'asc', type: 'natural' }],
  'react-hooks/exhaustive-deps': 'warn',
  'react-hooks/rules-of-hooks': 'error',
  'typescript/consistent-type-imports': ['error', { prefer: 'type-imports' }],
  'typescript/no-array-delete': 'error',
  'typescript/no-duplicate-type-constituents': 'error',
  'typescript/no-floating-promises': 'warn',
  'typescript/no-for-in-array': 'error',
  'typescript/no-unused-vars': 'off',
  'typescript/restrict-plus-operands': 'error',
  'unused-imports/no-unused-imports': 'error'
}

export const sharedJsPlugins: NonNullable<OxlintConfig['jsPlugins']> = [
  'eslint-plugin-perfectionist',
  'eslint-plugin-unused-imports'
]

export const sharedIgnorePatterns: string[] = [
  '**/node_modules/**',
  '**/dist/**',
  'src/**/*.js',
  '**/package-lock.json',
  '**/*.generated.ts'
]

interface SharedConfigExtras {
  env?: OxlintConfig['env']
  ignorePatterns?: string[]
  jsPlugins?: NonNullable<OxlintConfig['jsPlugins']>
  /** oxlint 1.94 rejects every `options.*` key outside the root config; non-root
   *  consumers pass false to omit the whole block and inherit the root's. */
  includeOptions?: boolean
  options?: OxlintConfig['options']
  overrides?: NonNullable<OxlintConfig['overrides']>
  rules?: DummyRuleMap
  tsRules?: DummyRuleMap
}

export function createSharedConfig(extra: SharedConfigExtras = {}): OxlintConfig {
  // oxlint 1.94 rejects `options.typeAware` in any non-root config — even set
  // to false — so an explicit `typeAware: false` omits the key entirely and
  // only root configs (and consumers not opting out) carry it.
  const { typeAware: typeAwareOverride, ...restOptions } = extra.options ?? {}

  return {
    plugins: ['eslint', 'typescript', 'react'],
    categories: { correctness: 'off' },
    env: { builtin: true, node: true, ...extra.env },
    ...(extra.includeOptions === false
      ? {}
      : {
          options: {
            reportUnusedDisableDirectives: 'error',
            ...(typeAwareOverride === false ? {} : { typeAware: true }),
            ...restOptions
          }
        }),
    ignorePatterns: [...sharedIgnorePatterns, ...(extra.ignorePatterns ?? [])],
    jsPlugins: [...sharedJsPlugins, ...(extra.jsPlugins ?? [])],
    rules: {
      ...recommendedJsRules,
      ...extra.rules
    },
    overrides: [
      {
        files: ['**/*.{ts,tsx}'],
        rules: {
          ...sharedTsRules,
          ...extra.tsRules
        }
      },
      ...(extra.overrides ?? [])
    ]
  }
}
