import { defineConfig } from 'oxlint'

import { createSharedConfig } from '../../oxlint.config.shared.mts'

const SYNC_CHILD_PROCESS_LEGACY = [
  'electron/**/*.test.ts',
  'electron/bootstrap-runner.ts',
  'electron/gateway-stop-before-update.ts',
  'electron/hardening.ts',
  'electron/hermes-process.ts',
  'electron/mac-clt-git.ts',
  'electron/mac-lock-owner.ts',
  'electron/main.ts',
  'electron/no-console-git.ts',
  'electron/update-marker.ts',
  'electron/updater-process.ts',
  'electron/updater/appimage-client.ts',
  'electron/user-device/descriptor.ts',
  'electron/windows-user-env.ts',
  'electron/wsl-path-bridge.ts'
]

export default defineConfig(
  createSharedConfig({
    env: { browser: true, node: true },
    jsPlugins: ['./oxlint-plugins/desktop-rules.mjs'],
    overrides: [
      {
        // THE PLUGIN FENCE: plugins speak @hermes/plugin-sdk (+ react), never `@/…`
        // internals — enforced on bundled plugins so the SDK surface stays sufficient.
        files: ['src/plugins/**/*.{ts,tsx}'],
        rules: {
          'no-restricted-imports': [
            'error',
            {
              patterns: [
                {
                  group: ['@/**', '../**', '@hermes/shared', '@hermes/shared/**'],
                  message: 'Plugins import only @hermes/plugin-sdk (and react). Missing something? Add it to the SDK.'
                }
              ]
            }
          ]
        }
      },
      {
        // Plugin tests wire real host stores into their @hermes/plugin-sdk mocks.
        files: ['src/plugins/**/*.test.{ts,tsx}', 'src/plugins/**/*test-utils*.{ts,tsx}'],
        rules: {
          'no-restricted-imports': 'off'
        }
      },
      {
        // Redesign-only markup (mixed files with a classic branch are not judged yet).
        files: [
          'src/app/redesign/**/*.tsx',
          'src/app/chat/sidebar/portal/**/*.tsx',
          'src/app/agent-settings/**/*.tsx',
          'src/components/portal/**/*.tsx',
          'src/app/routines/**/*.tsx',
          'src/app/library/**/*.tsx',
          'src/app/discovery/**/*.tsx',
          'src/app/chat/items/**/*.tsx',
          'src/app/chat/sidebar/simplified-*.tsx',
          'src/**/portal-*.tsx',
          'src/app/settings/settings-card.tsx',
          'src/app/settings/appearance-overview.tsx'
        ],
        rules: { 'hermes-desktop/no-portal-arbitrary': 'error' }
      },
      {
        files: ['src/**/*.test.tsx', 'src/app/agent-settings/classic-settings.tsx'],
        rules: { 'hermes-desktop/no-portal-arbitrary': 'off' }
      },
      {
        files: ['**/*.test.tsx'],
        rules: {
          'no-restricted-globals': ['warn', 'document']
        }
      },
      {
        // crypto.randomUUID is secure-context-only; plain HTTP Webapp origins throw on it.
        files: ['src/**/*.{ts,tsx}'],
        rules: {
          'no-restricted-properties': [
            'error',
            {
              property: 'randomUUID',
              message: 'Use randomUuid from @hermes/shared (plugins: @hermes/plugin-sdk); it works on insecure origins.'
            }
          ],
          'hermes-desktop/no-atom-mirrored-ref': 'error',
          'hermes-desktop/no-bare-target-blank': 'error',
          'hermes-desktop/no-inline-render': 'error'
        }
      },
      {
        files: ['src/**/*.test.{ts,tsx}'],
        rules: {
          'no-restricted-properties': 'off'
        }
      },
      {
        // A synchronous child process in Electron's main process freezes every window until it exits.
        files: ['electron/**/*.ts'],
        rules: {
          'no-restricted-imports': [
            'error',
            {
              paths: ['child_process', 'node:child_process'].map(name => ({
                name,
                importNames: ['execFileSync', 'execSync', 'spawnSync'],
                message: 'This freezes every window until the process exits. Use execFile/spawn and await it.'
              }))
            }
          ]
        }
      },
      {
        // Callers from before that rule (startup, quit and update hand-off, plus probes still to be made
        // async). Remove a file here when its last synchronous call goes; do not add one.
        files: SYNC_CHILD_PROCESS_LEGACY,
        rules: { 'no-restricted-imports': 'off' }
      },
      {
        // Playwright test fixtures destructure `{}` and call `use(...)`, which are not React hooks.
        files: ['e2e/**/*.{ts,tsx}'],
        rules: {
          'no-empty-pattern': 'off',
          'react-hooks/rules-of-hooks': 'off'
        }
      }
    ]
  })
)
