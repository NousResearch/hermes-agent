import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

import type { TestProjectConfiguration, TestProjectInlineConfiguration } from 'vitest/config'
import { configDefaults, defineConfig } from 'vitest/config'

import { workerSlotLimit } from '../../scripts/vitest-worker-slots.mjs'

const DESKTOP_ROOT = path.dirname(fileURLToPath(import.meta.url))
// Match Vitest's `@vitest-environment jsdom` / `@jest-environment jsdom` comment directive
// anywhere in the file so a long leading header never hides a directive Vitest would honor.
const JSDOM_DIRECTIVE_RE = /(?:^|\r?\n)\s*(?:\/\/|\/\*+|\*)\s*@(?:vitest|jest)-environment\s+jsdom\b/

// Pure TypeScript unit tests (`src/**/*.test.ts`) default to plain `node` (`ui-node`) so they
// skip jsdom construction and @testing-library/react setup. Any `.test.ts` file that touches
// DOM/window/document/localStorage opts into `ui` via `// @vitest-environment jsdom`,
// keeping the partition self-maintaining with zero config edits.
export function discoverJsdomTsFiles(desktopRoot = DESKTOP_ROOT): string[] {
  const srcRoot = path.join(desktopRoot, 'src')
  const jsdomFiles: string[] = []

  for (const entry of fs.readdirSync(srcRoot, { recursive: true, withFileTypes: true })) {
    if (!entry.isFile() || !entry.name.endsWith('.test.ts')) {
      continue
    }

    const abs = path.join(entry.parentPath, entry.name)
    if (JSDOM_DIRECTIVE_RE.test(fs.readFileSync(abs, 'utf8'))) {
      jsdomFiles.push(path.relative(desktopRoot, abs).replaceAll('\\', '/'))
    }
  }

  return jsdomFiles.sort()
}

// Vitest loads node_modules through Node, which skips vite.config.ts's
// assistantUiPatches(). This hook applies the same edits, so tests run the code
// the app ships.
const uiExecArgv = ['--import', new URL('./scripts/assistant-ui-patches.register.mjs', import.meta.url).href]

export function createUiTestProjects(
  desktopRoot = DESKTOP_ROOT
): [TestProjectInlineConfiguration, TestProjectInlineConfiguration] {
  const jsdomTsFiles = discoverJsdomTsFiles(desktopRoot)

  const reactUi: TestProjectInlineConfiguration = {
    extends: './vite.config.ts',
    test: {
      name: 'ui',
      environment: 'jsdom',
      execArgv: uiExecArgv,
      isolate: false,
      sequence: { shuffle: true },
      // Keep layout and typography regressions observable instead of mocking the stylesheets away.
      css: {
        include: [
          /status-stack\.css$/,
          /github-pr-link\.css$/,
          /linear-issue-link\.css$/,
          /portal-sidebar\.css$/,
          /portal-controls\.css\?inline$/,
          /redesign\/tokens\/index\.css\?inline$/
        ]
      },
      // Inline Radix packages and cmdk so Vite's `@radix-ui/react-focus-guards` alias
      // applies to nested imports in Vitest (including cmdk's nested 1.1.6 copy).
      server: { deps: { inline: [/[/\\](radix-ui|@radix-ui|cmdk)[/\\]/] } },
      setupFiles: ['./vitest.setup.ts'],
      include: ['src/**/*.test.tsx', ...jsdomTsFiles],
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

  const uiNode: TestProjectInlineConfiguration = {
    extends: './vite.config.ts',
    test: {
      name: 'ui-node',
      environment: 'node',
      execArgv: uiExecArgv,
      // Exercise the real Tailwind output in the relational utilities test.
      css: { include: [/\/styles\.css\?inline$/] },
      isolate: false,
      sequence: { shuffle: true },
      setupFiles: ['./vitest.node-setup.ts'],
      include: ['src/**/*.test.ts'],
      exclude: [...configDefaults.exclude, ...jsdomTsFiles],
      globals: true,
      env: { NODE_ENV: 'development' },
      testTimeout: 30_000,
      hookTimeout: 30_000
    }
  }

  return [reactUi, uiNode]
}

const [reactUi, uiNode] = createUiTestProjects()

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

export default defineConfig(async () => ({
  test: {
    maxWorkers: await workerSlotLimit(),
    globalSetup: ['./vitest.run-tmp.ts'],
    projects: [reactUi, uiNode, electronNative]
  }
}))
