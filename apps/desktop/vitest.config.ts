import type { TestProjectConfiguration } from 'vitest/config'
import { defineConfig } from 'vitest/config'

// Node-only tests under src/ that declare `@vitest-environment node` (mostly real loopback
// WebSocket wire contracts). Keeping them in their own project guarantees they never enter
// a shared jsdom worker when `isolate: false` is enabled on `ui`.
const UI_NODE_FILES = [
  'src/api/canonical-attach-admission.test.ts',
  'src/api/canonical-attach-snapshot.test.ts',
  'src/api/canonical-bot-relay-deliver.test.ts',
  'src/api/canonical-busy-control-attach.test.ts',
  'src/api/canonical-clarify-batch.test.ts',
  'src/api/canonical-clarify-prompt.test.ts',
  'src/api/canonical-create-options.test.ts',
  'src/api/canonical-producer-contract.test.ts',
  'src/api/canonical-profile-route.test.ts',
  'src/api/canonical-protocol-wire.test.ts',
  'src/api/canonical-reasoning-config-set.test.ts',
  'src/api/canonical-reasoning-generation-adoption.test.ts',
  'src/api/canonical-reconnect-replay-owner.test.ts',
  'src/api/canonical-rewind-redial-profile.test.ts',
  'src/api/canonical-watch-window-resume.test.ts',
  'src/api/oneshot-deadline.test.ts',
  'src/api/remote-authority-wire.test.ts',
  'src/api/remote-canonical-negotiation.test.ts',
  'src/app/capabilities/catalog/catalog-download.test.ts',
  'src/hover-variant.test.ts',
  'src/plugins/hermes-bots/canonical-group-send-windows.test.ts',
  'src/plugins/hermes-bots/canonical-group-send.test.ts',
  'src/touch-styles.test.ts'
]

const reactUi: TestProjectConfiguration = {
  extends: './vite.config.ts',
  test: {
    name: 'ui',
    environment: 'jsdom',
    isolate: false,
    sequence: { shuffle: true },
    // Keep padding regressions observable instead of mocking the stylesheet away.
    css: { include: [/status-stack\.css$/] },
    setupFiles: ['./vitest.setup.ts'],
    include: ['src/**/*.test.{ts,tsx}'],
    exclude: UI_NODE_FILES,
    globals: true,
    // React 19.1+ stubs `react`.act to undefined in the production build;
    // @testing-library/react's act() delegates to it and throws
    // "React.act is not a function" when NODE_ENV=production. Force the
    // development build for the test worker so `act` resolves to a real
    // function, regardless of any ambient NODE_ENV (e.g. a shell that
    // inherited NODE_ENV=production from a desktop launch).
    env: { NODE_ENV: 'development' },
    testTimeout: 30_000,
    hookTimeout: 30_000
  }
}

const uiNode: TestProjectConfiguration = {
  extends: './vite.config.ts',
  test: {
    name: 'ui-node',
    environment: 'node',
    isolate: false,
    sequence: { shuffle: true },
    include: UI_NODE_FILES,
    globals: true,
    env: { NODE_ENV: 'development' },
    testTimeout: 30_000,
    hookTimeout: 30_000
  }
}

const electronNative: TestProjectConfiguration = {
  test: {
    name: 'electron',
    environment: 'node',
    // `e2e/**/*.unit.test.ts` is the e2e HELPERS, not the specs: plain node
    // modules that should be provable without booting Electron. Playwright
    // ignores the same pattern so they run in exactly one runner.
    include: ['electron/**/*.test.ts', 'scripts/**.test.{ts,mjs}', 'e2e/**/*.unit.test.ts'],
    // Tests here shell out to real interpreters (python3, pwsh) over a 40+
    // case corpus; pwsh alone takes several seconds to start on a loaded CI
    // runner, so vitest's 5s default timed the Windows marker judge out.
    testTimeout: 30_000,
    // Only these contracts need the Hermes test interpreter; resolving it may
    // sync the Python environment, which UI-only runs must not wait for.
    globalSetup: ['./vitest.hermes-python.ts']
  }
}

export default defineConfig({
  test: {
    globalSetup: ['./vitest.run-tmp.ts'],
    projects: [reactUi, uiNode, electronNative]
  }
})
