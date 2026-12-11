import { execFileSync } from 'node:child_process'
import { copyFileSync, mkdtempSync, mkdirSync, writeFileSync, readFileSync, readdirSync, existsSync, rmSync, symlinkSync, statSync, utimesSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'
import { afterEach, expect, test } from 'vitest'
import { buildTui } from '../scripts/build/tui.mjs'
import { buildWeb } from '../scripts/build/web.mjs'
import { productOutput, publishDirectory, withProduct } from '../scripts/build/frontend-common.mjs'

const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const require = createRequire(import.meta.url)
const temporary = []
afterEach(() => { for (const dir of temporary.splice(0)) rmSync(dir, { recursive: true, force: true }) })
function fixture() {
  const dir = mkdtempSync(path.join(tmpdir(), 'product builders '))
  temporary.push(dir)
  return dir
}
function put(root, name, content) {
  const file = path.join(root, name)
  mkdirSync(path.dirname(file), { recursive: true })
  writeFileSync(file, content)
}
function dependency(root, workspace, name) {
  const target = path.dirname(require.resolve(`${name}/package.json`))
  const link = path.join(root, workspace, 'node_modules', name)
  mkdirSync(path.dirname(link), { recursive: true })
  symlinkSync(target, link, 'junction')
}
function webSource(source) {
  put(source, 'package.json', '{"private":true,"type":"module"}')
  put(source, 'web/package.json', '{"type":"module"}')
  put(source, 'web/index.html', '<html><head><link rel="icon" href="/favicon.ico"></head><body><script type="module" src="/src/main.ts"></script></body></html>')
  put(source, 'web/src/main.ts', 'import { answer } from "./value"; document.body.textContent = answer;')
  put(source, 'web/src/value.ts', 'export const answer: string = "prepared web";')
  put(source, 'web/tsconfig.json', JSON.stringify({ files: [], references: [{ path: './tsconfig.app.json' }] }))
  put(source, 'web/tsconfig.app.json', JSON.stringify({ compilerOptions: { target: 'ES2022', module: 'ESNext', types: [], noEmit: true, tsBuildInfoFile: './node_modules/.tmp/app.tsbuildinfo' }, include: ['src'] }))
  put(source, 'web/vite.config.ts', 'import { defineConfig } from "vite"; export default defineConfig({base: "/dashboard/", build: {outDir: "should-not-be-used"}});')
  put(source, 'web/public/retained.txt', 'retained public asset')
  put(source, 'web/public/favicon.ico', 'stale source icon')
}

test('product outputs exclude the source tree except supported generated destinations', async () => {
  const inputs = ['ui-tui', 'apps/shared', 'node_modules']
  // Only call the read-only validator on real source paths: never publish here.
  for (const name of ['pm', 'hermes_cli', 'scripts', 'pyproject.toml', '.git', 'tools', '.build', 'apps/desktop/build/products']) {
    expect(() => productOutput(repo, path.join(repo, name), inputs), name).toThrow(/output/i)
  }
  const base = fixture()
  const source = path.join(base, 'source')
  mkdirSync(source)
  for (const name of ['new-source-file', 'pm/generated', 'hermes_cli/web_dist-copy', 'apps/desktop/dist-copy', 'apps/desktop/build/native-deps-copy', 'hermes_cli/web_dist/assets',
    'apps/desktop/build/native-deps-win32-x64/nested', 'apps/desktop/build/native-deps-freebsd-x64', 'apps/desktop/build/native-deps-win32-ia32']) {
    expect(() => productOutput(source, path.join(source, name), inputs), name).toThrow(/output/i)
  }
  for (const name of ['hermes_cli/web_dist', 'apps/desktop/dist', 'apps/desktop/build/native-deps', 'apps/desktop/build/native-deps-win32-x64',
    'apps/desktop/build/native-deps-darwin-arm64', 'apps/desktop/build/products/tui', 'apps/desktop/build/products/web', '.build/web', '.build/termux/tui']) {
    const out = path.join(source, name)
    expect(productOutput(source, out, inputs).out).toBe(out)
    expect(existsSync(out)).toBe(false)
    await withProduct(out, product => put(product, 'built.txt', 'product'))
    expect(productOutput(source, out, inputs).out).toBe(out)
  }
  const adjacent = path.join(base, 'web-product')
  expect(productOutput(source, adjacent, inputs).out).toBe(adjacent)
  // Ownership never exempts a directory from source/input protection.
  const sourceDir = path.join(source, 'pm')
  await withProduct(sourceDir, product => put(product, 'keep.txt', 'source'))
  expect(() => productOutput(source, sourceDir, inputs)).toThrow(/output/i)
  const generatedInput = path.join(source, '.build/web')
  expect(() => productOutput(source, generatedInput, ['.build/web'])).toThrow(/overlap/)
  symlinkSync(sourceDir, path.join(source, '.build/redirect'), 'junction')
  symlinkSync(sourceDir, path.join(base, 'source-alias'), 'junction')
  for (const alias of [path.join(source, '.build/redirect'), path.join(base, 'source-alias')]) {
    expect(() => productOutput(source, path.join(alias, 'output'), inputs)).toThrow(/output/i)
  }
})

test('publication replaces only builder-owned directories and rechecks ownership after compilation', async () => {
  const base = fixture()
  const source = path.join(base, 'source')
  mkdirSync(source)
  const unowned = path.join(base, 'unowned')
  put(unowned, 'keep.txt', 'not a product')
  mkdirSync(path.join(base, 'empty'))
  put(base, 'file', 'not a directory')
  symlinkSync(unowned, path.join(base, 'link'), 'junction')
  symlinkSync(path.join(base, 'absent'), path.join(base, 'dangling'), 'junction')
  const inTree = path.join(source, '.build/unowned')
  put(inTree, 'keep.txt', 'not a product either')
  for (const out of [unowned, path.join(base, 'empty'), path.join(base, 'file'), path.join(base, 'link'), path.join(base, 'dangling'), inTree]) {
    expect(() => productOutput(source, out, []), out).toThrow(/output/i)
    let compiled = false
    await expect(withProduct(out, () => { compiled = true })).rejects.toThrow(/output/i)
    expect(compiled).toBe(false)
  }
  const staged = path.join(base, 'staged')
  put(staged, 'new.txt', 'new product')
  expect(() => publishDirectory(staged, unowned)).toThrow(/output/i)
  expect(readFileSync(path.join(unowned, 'keep.txt'), 'utf8')).toBe('not a product')
  expect(readFileSync(path.join(staged, 'new.txt'), 'utf8')).toBe('new product')

  const out = path.join(base, 'product')
  await withProduct(out, product => put(product, 'old.txt', 'old product'))
  expect(productOutput(source, out, []).out).toBe(out)
  await withProduct(out, product => put(product, 'new.txt', 'new product'))
  expect(existsSync(path.join(out, 'old.txt'))).toBe(false)
  await expect(withProduct(out, () => { throw new Error('compile failed') })).rejects.toThrow('compile failed')
  expect(readFileSync(path.join(out, 'new.txt'), 'utf8')).toBe('new product')

  const occupied = path.join(base, 'occupied-during-build')
  await expect(withProduct(occupied, product => {
    put(product, 'new.txt', 'new product')
    put(occupied, 'keep.txt', 'created by someone else')
  })).rejects.toThrow(/output/i)
  expect(readFileSync(path.join(occupied, 'keep.txt'), 'utf8')).toBe('created by someone else')
})

test('existing npm build directories can be rebuilt without adopting arbitrary outputs', async () => {
  const source = fixture()
  for (const name of ['ui-tui/dist', 'hermes_cli/web_dist', 'apps/desktop/dist', 'apps/desktop/build/native-deps']) {
    const out = path.join(source, name)
    put(out, 'old-output', 'previous compiler output')
    await withProduct(out, product => put(product, 'new-output', 'rebuilt'), { source })
    expect(existsSync(path.join(out, 'old-output'))).toBe(false)
    expect(readFileSync(path.join(out, 'new-output'), 'utf8')).toBe('rebuilt')
  }
  const unrelated = path.join(source, 'pm')
  put(unrelated, 'keep', 'source')
  await expect(withProduct(unrelated, () => {}, { source })).rejects.toThrow(/output/i)
})

test('web compiles with prepared icons and workspace-local tools without writing source or tsbuildinfo', async () => {
  const { readdirSync, lstatSync } = await import('node:fs')
  function snapshot(dir) {
    return Object.fromEntries(readdirSync(dir, { recursive: true }).sort().map(name => {
      const file = path.join(dir, name)
      const stat = lstatSync(file)
      return [name, stat.isFile() ? readFileSync(file).toString('base64') : 'directory or link']
    }))
  }
  const base = fixture()
  const source = path.join(base, 'source with spaces')
  const icons = path.join(base, 'prepared icons')
  webSource(source)
  dependency(source, 'web', 'typescript')
  dependency(source, 'web', 'vite')
  put(icons, 'web/public/favicon.ico', 'prepared icon bytes')
  const before = snapshot(source)
  const out = path.join(base, 'web output')
  execFileSync(process.execPath, [path.join(repo, 'scripts/build/web.mjs'), '--source', source, '--icons', icons, '--out', out], { cwd: base })
  expect(readFileSync(path.join(out, 'favicon.ico'), 'utf8')).toBe('prepared icon bytes')
  expect(readFileSync(path.join(out, 'retained.txt'), 'utf8')).toBe('retained public asset')
  expect(readFileSync(path.join(out, 'index.html'), 'utf8')).toContain('/dashboard/assets/')
  expect(snapshot(source)).toEqual(before)
  const second = path.join(base, 'second output')
  await buildWeb({ source, icons, out: second })
  expect(readFileSync(path.join(second, 'index.html'))).toEqual(readFileSync(path.join(out, 'index.html')))
}, 30_000)

test('web rejects missing icons and compiler failures without publishing stale success', async () => {
  const base = fixture()
  const source = path.join(base, 'source')
  const icons = path.join(base, 'icons')
  const out = path.join(base, 'web')
  webSource(source)
  dependency(source, '', 'typescript')
  dependency(source, '', 'vite')
  await expect(buildWeb({ source, icons, out })).rejects.toThrow(/icon/i)
  expect(existsSync(out)).toBe(false)
  put(icons, 'web/public/favicon.ico', 'prepared icon')
  await buildWeb({ source, icons, out })
  const previous = readFileSync(path.join(out, 'index.html'))
  put(source, 'web/src/value.ts', 'export const answer: string = 42;')
  await expect(buildWeb({ source, icons, out })).rejects.toThrow(/TypeScript/)
  expect(readFileSync(path.join(out, 'index.html'))).toEqual(previous)
  put(source, 'web/src/value.ts', 'export const answer: string = "valid";')
  put(source, 'web/index.html', '<script type="module" src="/missing-entry.js"></script>')
  await expect(buildWeb({ source, icons, out })).rejects.toThrow()
  expect(readFileSync(path.join(out, 'index.html'))).toEqual(previous)
}, 30_000)

function tuiSource(source) {
  put(source, 'package.json', '{"private":true}')
  put(source, 'ui-tui/package.json', '{"type":"module"}')
  put(source, 'ui-tui/src/entry.tsx', '#!/usr/bin/env node\nimport { answer } from "@hermes/ink"; console.log(answer);')
  put(source, 'ui-tui/packages/hermes-ink/src/entry-exports.ts', 'import devtools from "react-devtools-core"; devtools.initialize(); export const answer: string = "prepared source";')
  for (const name of ['gateway_bootstrap.py', 'clipboard_image.py']) {
    put(source, `ui-tui/scripts/${name}`, `print(${JSON.stringify(name)})\n`)
  }
}

test('TUI uses prepared workspace-local tools from an unrelated cwd and publishes a relocatable module product', () => {
  const base = fixture()
  const source = path.join(base, 'source with spaces')
  tuiSource(source)
  copyFileSync(path.join(repo, 'ui-tui/src/lib/pythonHelpers.ts'), path.join(source, 'ui-tui/src/pythonHelpers.ts'))
  put(source, 'ui-tui/src/entry.tsx', `#!/usr/bin/env node
import { readFileSync } from 'node:fs'
import { answer } from '@hermes/ink'
import { pythonHelperPath } from './pythonHelpers'
console.log(JSON.stringify({ answer, helpers: ['gateway_bootstrap.py', 'clipboard_image.py'].map(name =>
  readFileSync(pythonHelperPath(name, process.env.HERMES_PYTHON_SRC_ROOT), 'utf8')) }))`)
  dependency(source, 'ui-tui', 'esbuild')
  const out = path.join(base, 'product one')
  execFileSync(process.execPath, [path.join(repo, 'scripts/build/tui.mjs'), '--source', source, '--out', out], { cwd: base })
  expect(JSON.parse(readFileSync(path.join(out, 'package.json'), 'utf8')).type).toBe('module')
  const entry = path.join(out, 'dist/entry.js')
  expect(readFileSync(entry, 'utf8').startsWith('#!')).toBe(false)
  rmSync(source, { recursive: true })
  // Nix keeps Python's site-packages separate from the compiled TUI (#139208).
  const pythonRoot = path.join(base, 'site-packages')
  mkdirSync(pythonRoot)
  const result = execFileSync(process.execPath, [entry], {
    cwd: base, encoding: 'utf8', env: { ...process.env, HERMES_PYTHON_SRC_ROOT: pythonRoot },
  })
  expect(JSON.parse(result)).toEqual({
    answer: 'prepared source',
    helpers: ['gateway_bootstrap.py', 'clipboard_image.py'].map(name => `print(${JSON.stringify(name)})\n`),
  })
})

test('TUI failure does not publish or disturb a previous product, and missing prepared tools fail clearly', async () => {
  const base = fixture()
  const source = path.join(base, 'source')
  tuiSource(source)
  const out = path.join(base, 'out')
  await expect(buildTui({ source, out })).rejects.toThrow(/esbuild.*prepared|prepared.*esbuild/i)
  expect(existsSync(out)).toBe(false)
  dependency(source, '', 'esbuild')
  await buildTui({ source, out })
  const { productCurrent } = await import('../scripts/build/freshness.mjs')
  expect(productCurrent({ source, product: 'tui', out: path.join(out, 'dist') })).toBe(true)
  const previous = readFileSync(path.join(out, 'dist/entry.js'))
  put(source, 'ui-tui/src/entry.tsx', 'const broken = ;')
  await expect(buildTui({ source, out })).rejects.toThrow()
  expect(productCurrent({ source, product: 'tui', out: path.join(out, 'dist') })).toBe(false)
  expect(readFileSync(path.join(out, 'dist/entry.js'))).toEqual(previous)
  await expect(buildTui({ source, out: source })).rejects.toThrow(/output/i)
  expect(existsSync(path.join(source, 'ui-tui/src/entry.tsx'))).toBe(true)
})

test('web --no-typecheck skips TypeScript checking while tsrs checks without writing source', async () => {
  const base = fixture()
  const source = path.join(base, 'source')
  const icons = path.join(base, 'icons')
  const out = path.join(base, 'web')
  webSource(source)
  dependency(source, '', 'vite')
  put(icons, 'web/public/favicon.ico', 'prepared icon')
  put(source, 'web/src/value.ts', 'export const answer: string = 42;')
  // Without typescript installed, --no-typecheck still compiles via Vite/Oxc.
  execFileSync(process.execPath, [
    path.join(repo, 'scripts/build/web.mjs'),
    '--source', source, '--icons', icons, '--out', out, '--no-typecheck',
  ], { cwd: base })
  expect(existsSync(path.join(out, 'index.html'))).toBe(true)
  // Direct API opt-out matches the CLI flag.
  const outApi = path.join(base, 'web-api')
  await buildWeb({ source, icons, out: outApi, typecheck: false })
  expect(existsSync(path.join(outApi, 'index.html'))).toBe(true)
  // With tsrs installed in source, default typecheck rejects the type error without writing buildinfo.
  dependency(source, '', 'tsrs')
  await expect(buildWeb({ source, icons, out })).rejects.toThrow(/TypeScript/)
  expect(existsSync(path.join(source, 'web/node_modules/.tmp'))).toBe(false)
  // If tsrs cannot execute (e.g. Nix sandbox missing dynamic loader), typecheck falls back to JS tsc.
  dependency(source, '', 'typescript')
  const prevTsrs = process.env.TSRS_BINARY
  process.env.TSRS_BINARY = path.join(base, 'nonexistent-tsrs-binary')
  try {
    put(source, 'web/src/value.ts', 'export const answer: string = "valid";')
    await buildWeb({ source, icons, out })
    expect(existsSync(path.join(out, 'index.html'))).toBe(true)
  } finally {
    if (prevTsrs === undefined) delete process.env.TSRS_BINARY
    else process.env.TSRS_BINARY = prevTsrs
  }
}, 30_000)

test('built web freshness follows shared sources and build inputs, not mtimes or generated trees', async () => {
  const { productCurrent } = await import('../scripts/build/freshness.mjs')
  const base = fixture()
  const source = path.join(base, 'source')
  const icons = path.join(base, 'icons')
  const out = path.join(base, 'web')
  webSource(source)
  dependency(source, '', 'typescript')
  dependency(source, '', 'vite')
  put(icons, 'web/public/favicon.ico', 'icon')
  put(source, 'apps/shared/src/client.ts', 'export const version = 1')
  put(source, 'scripts/build/web.mjs', '// build input')
  await buildWeb({ source, icons, out })
  expect(productCurrent({ source, product: 'web', out })).toBe(true)
  put(source, 'web/node_modules/.tmp/tsbuildinfo', 'generated')
  put(source, '.cache/hermes-react-compiler-web/entry.js', 'cached')
  expect(productCurrent({ source, product: 'web', out })).toBe(true)
  // macOS Finder metadata written into hashed input dirs must not invalidate the build (#122632).
  put(source, 'web/public/.DS_Store', 'finder metadata')
  put(source, 'apps/shared/src/._client.ts', 'apple double sidecar')
  put(source, 'web/.localized', '')
  // Windows file-manager metadata is the same class of noise (#122803).
  put(source, 'web/public/Thumbs.db', 'thumb cache')
  put(source, 'web/Desktop.ini', 'folder view settings')
  expect(productCurrent({ source, product: 'web', out })).toBe(true)
  // Install completion rewrites the runtime identity after building products.
  put(source, 'install-stamp.json', '{"builtAt": "later"}')
  expect(productCurrent({ source, product: 'web', out })).toBe(true)
  // Unrelated Python, release metadata, raw icon assets, docs, tests, Node-only shared code,
  // and other products' build recipes must not force a web UI rebuild.
  for (const nonInput of [
    'assets/icon.svg', 'pyproject.toml', 'uv.lock',
    'scripts/build/tui.mjs', 'scripts/build/desktop.mjs', 'scripts/build/webapp.mjs', 'scripts/build/node-deps.mjs',
    'scripts/generate-icons.mjs', 'scripts/generate_icons.py',
    'web/README.md', 'web/AGENTS.md', 'web/oxlint.config.ts', 'web/vitest.config.ts',
    'web/src/value.test.ts', 'web/src/__tests__/helper.ts',
    'apps/shared/src/client.test.ts', 'apps/shared/src/node/client.ts',
  ]) {
    put(source, nonInput, 'export const unrelated = true\n')
    expect(productCurrent({ source, product: 'web', out }), nonInput).toBe(true)
  }
  put(icons, 'web/public/favicon.ico', 'changed prepared icon')
  expect(productCurrent({ source, product: 'web', out })).toBe(false)
  await buildWeb({ source, icons, out })
  expect(readFileSync(path.join(out, 'favicon.ico'), 'utf8')).toBe('changed prepared icon')
  for (const input of ['apps/shared/src/client.ts', 'scripts/build/web.mjs', 'scripts/build/run-tsrs.mjs', 'scripts/build/react-compiler-cache.mjs', 'pnpm-lock.yaml', 'pnpm-workspace.yaml']) {
    put(source, input, 'changed input')
    expect(productCurrent({ source, product: 'web', out }), input).toBe(false)
    await buildWeb({ source, icons, out })
    expect(productCurrent({ source, product: 'web', out })).toBe(true)
  }
  expect(productCurrent({ source, product: 'desktop', out })).toBe(false)
  rmSync(path.join(out, 'favicon.ico'))
  expect(productCurrent({ source, product: 'web', out })).toBe(false)
}, 30_000)

test('built TUI stays current after documentation, test and unrelated recipe changes', async () => {
  const { productCurrent } = await import('../scripts/build/freshness.mjs')
  const base = fixture()
  const source = path.join(base, 'source')
  const out = path.join(base, 'tui')
  tuiSource(source)
  dependency(source, '', 'esbuild')
  put(source, 'apps/shared/src/value.ts', 'export const value: string = "shared source";')
  await buildTui({ source, out })
  const entry = path.join(out, 'dist/entry.js')
  const before = readFileSync(entry)
  for (const name of [
    'ui-tui/README.md', 'ui-tui/src/__tests__/new.test.ts', 'ui-tui/src/value.spec.ts',
    'ui-tui/packages/hermes-ink/src/value.test.ts', 'apps/shared/src/value.test.ts',
    'apps/shared/README.md', 'scripts/build/web.mjs', 'scripts/build/desktop.mjs',
    'scripts/build/README.md', 'scripts/build/node-deps.mjs',
  ]) {
    put(source, name, 'not a compiler input')
    expect(productCurrent({ source, product: 'tui', out: path.join(out, 'dist') }), name).toBe(true)
  }
  await buildTui({ source, out })
  expect(readFileSync(entry)).toEqual(before)
  expect(execFileSync(process.execPath, [entry], { encoding: 'utf8' }).trim()).toBe('prepared source')
})

test('TUI freshness invalidates source, configuration and compiler inputs and damaged outputs', async () => {
  const { productCurrent } = await import('../scripts/build/freshness.mjs')
  const base = fixture()
  const source = path.join(base, 'source')
  const out = path.join(base, 'tui')
  tuiSource(source)
  dependency(source, '', 'esbuild')
  // Include the shared workspace in the real compiler graph, not just the receipt.
  put(source, 'ui-tui/src/value.ts', 'export const value: string = "shared source";')
  put(source, 'apps/shared/src/value.ts', 'export { value } from "../../../ui-tui/src/value";')
  put(source, 'ui-tui/src/entry.tsx', 'import { value } from "../../apps/shared/src/value"; console.log(value);')
  put(source, 'pnpm-lock.yaml', "lockfileVersion: '9.0'\n")
  const preservedTimes = new Date('2020-01-01T00:00:00Z')
  const sameLengthChanges = [
    ['ui-tui/src/value.ts', 'shared', 'edited'],
    ['apps/shared/src/value.ts', 'value', 'VALUE'],
    ['package.json', 'true', 'null'],
    ['pnpm-lock.yaml', '9.0', '6.0'],
  ]
  for (const [name] of sameLengthChanges) utimesSync(path.join(source, name), preservedTimes, preservedTimes)
  await buildTui({ source, out })
  const current = () => productCurrent({ source, product: 'tui', out: path.join(out, 'dist') })
  expect(current()).toBe(true)
  for (const [name, from, to] of sameLengthChanges) {
    const file = path.join(source, name), previous = readFileSync(file, 'utf8'), before = statSync(file)
    expect(previous).toContain(from)
    writeFileSync(file, previous.replace(from, to))
    utimesSync(file, preservedTimes, preservedTimes)
    expect([statSync(file).size, statSync(file).mtimeMs]).toEqual([before.size, before.mtimeMs])
    expect(current(), `same-size and same-mtime change in ${name}`).toBe(false)
    writeFileSync(file, previous)
    utimesSync(file, preservedTimes, preservedTimes)
    expect(current(), `restored ${name}`).toBe(true)
  }
  for (const name of [
    'ui-tui/src/value.ts', 'apps/shared/src/value.ts',
    'ui-tui/scripts/gateway_bootstrap.py', 'ui-tui/scripts/clipboard_image.py',
    'ui-tui/packages/hermes-ink/src/entry-exports.ts',
    'ui-tui/tsconfig.json', 'ui-tui/packages/hermes-ink/tsconfig.json', 'apps/shared/tsconfig.json',
    'ui-tui/package.json', 'ui-tui/packages/hermes-ink/package.json', 'apps/shared/package.json',
    'tsconfig.json', 'package.json', 'pnpm-lock.yaml', 'pnpm-workspace.yaml', '.npmrc', 'pm/lock.json',
    'scripts/build/tui.mjs', 'scripts/build/frontend-common.mjs', 'scripts/build/freshness.mjs',
  ]) {
    const file = path.join(source, name)
    const previous = existsSync(file) ? readFileSync(file) : null
    put(source, name, 'changed input')
    expect(current(), name).toBe(false)
    if (previous) writeFileSync(file, previous)
    else rmSync(file)
    expect(current(), `restored ${name}`).toBe(true)
  }
  put(source, 'ui-tui/src/value.ts', 'export const value: string = "rebuilt source";')
  await buildTui({ source, out })
  expect(current()).toBe(true)
  const entry = path.join(out, 'dist/entry.js')
  expect(execFileSync(process.execPath, [entry], { encoding: 'utf8' }).trim()).toBe('rebuilt source')
  writeFileSync(entry, 'damaged output')
  expect(current()).toBe(false)
})

test('a browser renderer publish, unrelated Python/product files, and desktop tests/docs never invalidate native Desktop inputs', async () => {
  const { sourceHash } = await import('../scripts/build/freshness.mjs')
  const source = fixture()
  put(source, 'apps/desktop/package.json', '{}')
  put(source, 'apps/desktop/src/main.ts', 'export {}')
  const before = sourceHash(source, 'desktop')
  for (const nonInput of [
    'apps/desktop/dist-webapp/index.html',
    'apps/desktop/.dist-webapp-build-1/product/index.html',
    'pyproject.toml', 'uv.lock', 'assets/icon.svg',
    'scripts/build/tui.mjs', 'scripts/build/web.mjs', 'scripts/build/webapp.mjs',
    'apps/desktop/src/main.test.ts', 'apps/desktop/src/__tests__/helper.ts',
    'apps/desktop/e2e/smoke.spec.ts', 'apps/desktop/docs/guide.md', 'apps/desktop/pr-assets/shot.png',
  ]) {
    put(source, nonInput, 'not a native desktop build input')
    expect(sourceHash(source, 'desktop'), nonInput).toBe(before)
  }
  for (const realInput of ['apps/desktop/src/main.ts', 'apps/desktop/packaging/linux.desktop', 'apps/docs/public/img/catalog/official-art.jpg', 'scripts/msix-shared.mjs', 'scripts/build/desktop.mjs']) {
    put(source, realInput, `changed ${realInput}`)
    expect(sourceHash(source, 'desktop'), realInput).not.toBe(before)
  }
})

function webappSource(source) {
  put(source, 'package.json', JSON.stringify({ private: true, type: 'module' }))
  put(source, 'pnpm-workspace.yaml', "packages:\n  - apps/*\n  - web\nengineStrict: true\n")
  put(source, 'pnpm-lock.yaml', ["lockfileVersion: '9.0'", '', 'importers:', '',
    ...['.', 'apps/desktop', 'apps/shared', 'web'].flatMap(dir => [`  ${dir}: {}`, '']),
  ].join('\n'))
  put(source, '.npmrc', 'registry=https://registry.invalid/\n')
  put(source, 'apps/desktop/package.json', '{"name":"desktop","type":"module"}')
  put(source, 'apps/desktop/index.html', '<html><body><script type="module" src="/src/main.ts"></script></body></html>')
  put(source, 'apps/desktop/src/main.ts', 'import { answer } from "../../shared/src/value"; document.body.textContent = answer;')
  put(source, 'apps/desktop/scripts/preload-main-bundle.mjs',
    readFileSync(path.join(repo, 'apps/desktop/scripts/preload-main-bundle.mjs'), 'utf8'))
  put(source, 'apps/shared/package.json', '{"name":"shared"}')
  put(source, 'apps/shared/src/value.ts', 'export const answer: string = "browser renderer";')
  put(source, 'web/package.json', '{"name":"web"}')
}

test('the Webapp receipt certifies its checkout inputs, not the workspace it compiled in', async () => {
  const { productCurrent } = await import('../scripts/build/freshness.mjs')
  const { buildWebapp } = await import('../scripts/build/webapp.mjs')
  const { mirrorWebappInputs } = await import('../apps/desktop/scripts/build-webapp.mjs')
  const base = fixture()
  const source = path.join(base, 'source')
  const workspace = path.join(base, 'workspace')
  const out = path.join(source, 'apps/desktop/dist-webapp')
  webappSource(source)
  // Only the private workspace has installed dependencies.
  dependency(workspace, '', 'vite')
  const build = async () => {
    mirrorWebappInputs(source, workspace)
    await buildWebapp({ source, workspace, out })
  }
  const current = () => productCurrent({ source, product: 'webapp', out })
  await build()
  expect(current()).toBe(true)
  expect(readFileSync(path.join(out, 'index.html'), 'utf8')).toContain('<script')
  // Other products' sources, native outputs, desktop tests/docs and release metadata never rebuild the renderer.
  for (const name of [
    'web/src/unrelated.ts', 'pyproject.toml', 'assets/icon.svg', 'apps/desktop/dist/index.html', 'scripts/build/tui.mjs',
    'apps/desktop/src/unrelated.test.ts', 'apps/desktop/src/__tests__/helper.ts',
    'apps/desktop/e2e/helpers.ts', 'apps/desktop/docs/guide.md', 'apps/desktop/pr-assets/shot.png', 'apps/desktop/packaging/linux.desktop',
  ]) {
    put(source, name, 'not a Webapp input')
    expect(current(), name).toBe(true)
  }
  for (const [input, content] of [
    ['apps/shared/src/value.ts', 'export const answer: string = "edited shared";'],
    ['apps/desktop/src/main.ts', 'document.body.textContent = "edited desktop";'],
    ['apps/docs/public/img/catalog/official-art.jpg', 'updated catalog artwork'],
    ['pnpm-lock.yaml', `${readFileSync(path.join(source, 'pnpm-lock.yaml'), 'utf8')}\nsettings:\n  autoInstallPeers: true\n`],
    ['pnpm-workspace.yaml', "packages:\n  - apps/*\n  - web\nengineStrict: false\n"],
    ['.npmrc', 'registry=https://mirror.invalid/\n'],
    ['pm/lock.json', '{}'],
    ['scripts/build/webapp.mjs', '// compiler changed'],
    ['scripts/build/react-compiler-cache.mjs', '// shared cache changed'],
  ]) {
    put(source, input, content)
    expect(current(), input).toBe(false)
    await build()
    expect(current(), `rebuilt after ${input}`).toBe(true)
  }
  // Upgrading from an older workspace mirror prunes stale test/e2e/docs/packaging files
  // while leaving node_modules intact (so Tailwind Oxide never scans stale tests).
  for (const stale of [
    'apps/desktop/src/legacy.test.ts', 'apps/desktop/src/__tests__/legacy.ts',
    'apps/desktop/e2e/legacy.ts', 'apps/desktop/docs/legacy.md', 'apps/desktop/packaging/legacy.desktop',
  ]) put(workspace, stale, 'stale from older mirror')
  mirrorWebappInputs(source, workspace)
  for (const stale of [
    'apps/desktop/src/legacy.test.ts', 'apps/desktop/src/__tests__/legacy.ts',
    'apps/desktop/e2e', 'apps/desktop/docs', 'apps/desktop/packaging',
  ]) expect(existsSync(path.join(workspace, stale)), stale).toBe(false)
  expect(existsSync(path.join(workspace, 'node_modules/vite/package.json'))).toBe(true)
  // A workspace that no longer mirrors the checkout must not publish under a current receipt.
  put(workspace, 'apps/desktop/src/main.ts', 'document.body.textContent = "stale mirror";')
  await expect(buildWebapp({ source, workspace, out })).rejects.toThrow(/does not match/)
  expect(current()).toBe(true)
  // A fresh file mirrored in the same timestamp tick as a same-size edit must still recopy
  // once wall time moves >2s ahead (simulated by shifting both mtimes back equally).
  const { statSync, utimesSync } = await import('node:fs')
  const mainSrc = path.join(source, 'apps/desktop/src/main.ts')
  const mainDst = path.join(workspace, 'apps/desktop/src/main.ts')
  put(source, 'apps/desktop/src/main.ts', 'document.body.textContent = "tick-A";')
  mirrorWebappInputs(source, workspace)
  const srcMtime = statSync(mainSrc).mtimeMs
  const dstMtime = statSync(mainDst).mtimeMs
  put(source, 'apps/desktop/src/main.ts', 'document.body.textContent = "tick-B";')
  utimesSync(mainSrc, (srcMtime - 10_000) / 1000, (srcMtime - 10_000) / 1000)
  utimesSync(mainDst, (dstMtime - 10_000) / 1000, (dstMtime - 10_000) / 1000)
  mirrorWebappInputs(source, workspace)
  expect(readFileSync(mainDst, 'utf8')).toBe('document.body.textContent = "tick-B";')
  await build()
  expect(current()).toBe(true)
  // Even if an edit preserves BOTH size and mtime (e.g. `cp -p` / `touch -r`),
  // buildSourceWebapp recovers by retrying mirrorWebappInputs with trustMtime: false.
  const { buildSourceWebapp } = await import('../apps/desktop/scripts/build-webapp.mjs')
  const oldSec = (Date.now() - 60_000) / 1000
  put(source, 'apps/desktop/src/main.ts', 'document.body.textContent = "same-1";')
  utimesSync(mainSrc, oldSec, oldSec)
  mirrorWebappInputs(source, workspace)
  put(source, 'apps/desktop/src/main.ts', 'document.body.textContent = "same-2";')
  utimesSync(mainSrc, oldSec, oldSec)
  let prepareCalls = 0
  await buildSourceWebapp({ source, workspace, prepare: () => { prepareCalls++ } })
  expect(prepareCalls).toBe(2)
  expect(readFileSync(mainDst, 'utf8')).toBe('document.body.textContent = "same-2";')
  expect(current()).toBe(true)
  writeFileSync(path.join(out, 'index.html'), 'damaged output')
  expect(current()).toBe(false)
}, 60_000)

test('a Webapp rebuild keeps the previous generation for tabs that booted it, never an older one', async () => {
  const { productCurrent } = await import('../scripts/build/freshness.mjs')
  const { buildWebapp, keepPreviousGeneration } = await import('../scripts/build/webapp.mjs')
  const { mirrorWebappInputs } = await import('../apps/desktop/scripts/build-webapp.mjs')
  const base = fixture()
  const source = path.join(base, 'source')
  const workspace = path.join(base, 'workspace')
  const out = path.join(source, 'apps/desktop/dist-webapp')
  webappSource(source)
  dependency(workspace, '', 'vite')
  const chunk = marker => readdirSync(path.join(out, 'assets'))
    .find(name => readFileSync(path.join(out, 'assets', name), 'utf8').includes(marker))
  for (const generation of ['gen-one', 'gen-two', 'gen-three']) {
    // The lazy chunk an open tab loads only when it needs it.
    put(source, 'apps/desktop/src/lazy.ts', `export const text = '${generation}-marker'`)
    put(source, 'apps/desktop/src/main.ts', 'import("./lazy").then(m => { document.body.textContent = m.text })')
    mirrorWebappInputs(source, workspace)
    await buildWebapp({ source, workspace, out })
    expect(productCurrent({ source, product: 'webapp', out }), generation).toBe(true)
    if (generation === 'gen-two') {
      // An update that could not rebuild gen-two marks it (hermes_cli/webapp.py mark_webapp_stale):
      // the marker still forces the rebuild, and must not cost gen-two's tabs their chunks.
      writeFileSync(path.join(out, '.hermes-stale'), 'hermes update could not rebuild this bundle\n')
      expect(productCurrent({ source, product: 'webapp', out })).toBe(false)
    }
  }
  // A tab booted on gen-two still finds its chunk after gen-three published; gen-one's is gone.
  expect(chunk('gen-three-marker')).toBeTruthy()
  expect(chunk('gen-two-marker')).toBeTruthy()
  expect(chunk('gen-one-marker')).toBeUndefined()
  // Only regular files inside an intact previous generation are kept, never over a new file, and a
  // bad entry is skipped rather than failing the build.
  const { buildInputs, outputIntact, recordProduct } = await import('../scripts/build/freshness.mjs')
  const [previous, next, outside] = [fixture(), fixture(), fixture()]
  put(outside, 'secret.txt', 'outside')
  symlinkSync(outside, path.join(previous, 'linked'), 'junction')
  // ``x`` is a directory in the previous generation and a file in the new one.
  for (const [name, content] of [['index.html', 'old'], ['assets/ok.js', 'old chunk'], ['assets/same.js', 'old same'], ['x/kept.js', 'old']]) put(previous, name, content)
  for (const [name, content] of [['index.html', 'new'], ['assets/same.js', 'new same'], ['assets/only-new.js', 'new'], ['x', 'new file']]) put(next, name, content)
  put(previous, 'renderer-manifest.json', JSON.stringify({ a: { file: 'assets/ok.js', css: ['../escape.css', '/abs.css'],
    assets: ['index.html', 'assets/same.js', 'assets/only-new.js', 'linked/secret.txt', 'bad\0name.js', 'assets/ok.js/child', 'x/kept.js'] } }))
  const keep = () => keepPreviousGeneration(previous, next)
  recordProduct({ source: base, product: 'webapp', out: previous, inputs: buildInputs(base, 'webapp') })
  expect(keep()).toEqual(['assets/ok.js'])
  expect(['index.html', 'assets/same.js', 'assets/only-new.js', 'x'].map(name => readFileSync(path.join(next, name), 'utf8'))).toEqual(['new', 'new same', 'new', 'new file'])
  expect(existsSync(path.join(next, 'linked'))).toBe(false)
  recordProduct({ source: base, product: 'webapp', out: next, inputs: buildInputs(base, 'webapp') })
  expect(outputIntact(next, 'webapp')).toBe(true)
  // A previous generation whose bytes no longer match its receipt gives nothing.
  rmSync(path.join(next, 'assets/ok.js'))
  put(previous, 'assets/ok.js', 'damaged')
  expect(keep()).toEqual([])
}, 120_000)

test('Webapp builds install privately and never disturb the native Desktop installation', async () => {
  const { buildSourceWebapp } = await import('../apps/desktop/scripts/build-webapp.mjs')
  const base = fixture()
  const source = path.join(base, 'source')
  const workspace = path.join(base, 'workspace')
  webappSource(source)
  put(source, 'node_modules/electron/dist/electron', 'native install')
  put(source, 'apps/desktop/dist/index.html', 'native renderer')
  put(source, 'apps/desktop/src/removed-later.ts', 'export {}')
  const installs = []
  const prepare = options => {
    installs.push(options.install)
    expect(options.source).toBe(workspace)
    expect(options.env.pnpm_config_ignore_scripts).toBe('true')
    // The browser bundle never runs Electron, so its binary is never downloaded.
    expect(options.electron).toBe(false)
    if (!existsSync(path.join(workspace, 'node_modules/vite'))) dependency(workspace, '', 'vite')
  }
  await buildSourceWebapp({ source, workspace, prepare, install: false })
  rmSync(path.join(source, 'apps/desktop/src/removed-later.ts'))
  await buildSourceWebapp({ source, workspace, prepare })
  expect(installs).toEqual([false, true])
  expect(existsSync(path.join(workspace, 'apps/desktop/src/removed-later.ts'))).toBe(false)
  expect(existsSync(path.join(workspace, 'node_modules/vite/package.json'))).toBe(true)
  expect(readFileSync(path.join(source, 'node_modules/electron/dist/electron'), 'utf8')).toBe('native install')
  expect(readFileSync(path.join(source, 'apps/desktop/dist/index.html'), 'utf8')).toBe('native renderer')
  expect(existsSync(path.join(source, 'apps/desktop/dist-webapp/hermes-build.json'))).toBe(true)
}, 60_000)

test('a desktop bundle build compiles the Webapp in its prepared checkout, beside its other products', async () => {
  const { productCurrent } = await import('../scripts/build/freshness.mjs')
  const source = path.join(fixture(), 'source')
  webappSource(source)
  // scripts/bundles/desktop.py installed the Desktop workspace's dependencies into the checkout itself.
  dependency(source, 'apps/desktop', 'vite')
  const out = path.join(source, 'apps/desktop/build/products/webapp')
  execFileSync(process.execPath, [path.join(repo, 'scripts/build/webapp.mjs'), '--source', source, '--out', out],
    { stdio: 'pipe' })
  expect(readFileSync(path.join(out, 'index.html'), 'utf8')).toContain('<script')
  expect(productCurrent({ source, product: 'webapp', out })).toBe(true)
  expect(existsSync(path.join(source, 'apps/desktop/dist-webapp'))).toBe(false)
}, 60_000)

test('Webapp builds preload the dynamic main bundle and its static CSS without preloading lazy chunks or altering Electron', async () => {
  const { buildWebapp } = await import('../scripts/build/webapp.mjs')
  const { mirrorWebappInputs } = await import('../apps/desktop/scripts/build-webapp.mjs')
  const base = fixture()
  const source = path.join(base, 'source')
  const workspace = path.join(base, 'workspace')
  const out = path.join(source, 'apps/desktop/dist-webapp')
  webappSource(source)
  put(source, 'apps/desktop/vite.config.mjs', 'export default { base: "./", build: { minify: false } }\n')
  put(source, 'apps/desktop/index.html', '<!doctype html><html><head><title>Hermes</title></head><body><div id="root"></div><script type="module" src="/src/entry.ts"></script></body></html>')
  put(source, 'apps/desktop/src/entry.ts', 'export const boot = () => import("./main")\nvoid boot()\n')
  put(source, 'apps/desktop/src/styles.css', `body { color: #111; /* ${'x'.repeat(2048)} */ }\n`)
  put(source, 'apps/desktop/src/heavy.ts', `export const heavy = "${'h'.repeat(4096)}"\n`)
  put(source, 'apps/desktop/src/lazy.ts', `export const lazy = "${'l'.repeat(8192)}"\n`)
  put(source, 'apps/desktop/src/main.ts', 'import "./styles.css"\nimport { heavy } from "./heavy"\nexport const loadLazy = () => import("./lazy")\ndocument.body.textContent = heavy\n')
  dependency(workspace, '', 'vite')
  mirrorWebappInputs(source, workspace)
  await buildWebapp({ source, workspace, out })

  const html = readFileSync(path.join(out, 'index.html'), 'utf8')
  const manifest = JSON.parse(readFileSync(path.join(out, 'renderer-manifest.json'), 'utf8'))
  const mainChunk = manifest['src/main.ts']
  const lazyChunk = manifest['src/lazy.ts']
  const mainCss = mainChunk.css[0]

  expect(html).toContain(`<link rel="modulepreload" crossorigin href="./${mainChunk.file}">`)
  expect(html).toContain(`<link rel="preload" as="style" crossorigin href="./${mainCss}">`)
  expect(html).not.toContain('<link rel="stylesheet"')
  expect(html).not.toContain(lazyChunk.file)
}, 60_000)

test('a Webapp checkout without its preload plugin fails the build, whatever its Vite config is named', async () => {
  const { buildWebapp } = await import('../scripts/build/webapp.mjs')
  const { mirrorWebappInputs } = await import('../apps/desktop/scripts/build-webapp.mjs')
  const base = fixture()
  const source = path.join(base, 'source')
  const workspace = path.join(base, 'workspace')
  const out = path.join(source, 'apps/desktop/dist-webapp')
  webappSource(source)
  put(source, 'apps/desktop/vite.config.mjs', 'export default { base: "./" }\n')
  rmSync(path.join(source, 'apps/desktop/scripts/preload-main-bundle.mjs'))
  dependency(workspace, '', 'vite')
  mirrorWebappInputs(source, workspace)
  await expect(buildWebapp({ source, workspace, out })).rejects.toThrow(/preload-main-bundle\.mjs/)
  expect(existsSync(path.join(out, 'index.html'))).toBe(false)
}, 60_000)
