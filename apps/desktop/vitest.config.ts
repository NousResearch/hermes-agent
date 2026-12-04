import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

import type { TestProjectConfiguration } from 'vitest/config'
import { configDefaults, defineConfig } from 'vitest/config'

const DESKTOP_ROOT = path.dirname(fileURLToPath(import.meta.url))
// Match Vitest's own `@vitest-environment jsdom` / `@jest-environment jsdom` comment directive
// in the file header. Reading the first 2 KiB covers leading comments without loading whole files.
const JSDOM_DIRECTIVE_RE = /(?:^|\r?\n)\s*(?:\/\/|\/\*+|\*)\s*@(?:vitest|jest)-environment\s+jsdom\b/
const HEADER_READ_BYTES = 2048

// Pure TypeScript unit tests (`src/**/*.test.ts`) default to plain `node` (`ui-node`) so they
// skip jsdom construction and @testing-library/react setup. Any `.test.ts` file that touches
// DOM/window/document/localStorage opts into `ui` via `// @vitest-environment jsdom` at the top,
// keeping the partition self-maintaining with zero config edits.
function discoverJsdomTsFiles(): string[] {
  const srcRoot = path.join(DESKTOP_ROOT, 'src')
  const buf = Buffer.allocUnsafe(HEADER_READ_BYTES)
  const jsdomFiles: string[] = []

  for (const entry of fs.readdirSync(srcRoot, { recursive: true, withFileTypes: true })) {
    if (!entry.isFile() || !entry.name.endsWith('.test.ts')) {
      continue
    }

    const abs = path.join(entry.parentPath, entry.name)
    const fd = fs.openSync(abs, 'r')

    try {
      const bytesRead = fs.readSync(fd, buf, 0, HEADER_READ_BYTES, 0)

      if (JSDOM_DIRECTIVE_RE.test(buf.toString('utf8', 0, bytesRead))) {
        jsdomFiles.push(path.relative(DESKTOP_ROOT, abs).replaceAll('\\', '/'))
      }
    } finally {
      fs.closeSync(fd)
    }
  }

  return jsdomFiles.sort()
}

const UI_JSDOM_TS_FILES = discoverJsdomTsFiles()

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
    include: ['src/**/*.test.tsx', ...UI_JSDOM_TS_FILES],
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
    setupFiles: ['./vitest.node-setup.ts'],
    include: ['src/**/*.test.ts'],
    exclude: [...configDefaults.exclude, ...UI_JSDOM_TS_FILES],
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
