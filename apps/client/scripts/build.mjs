#!/usr/bin/env node
// Stages the publishable package in <out> (default dist/package): one bundled ESM file with the shared
// transport inlined (no runtime dependencies), declarations for the supported surface only, and a
// manifest without the workspace's private fields. `npm pack <out>` makes the tarball.
import { execFileSync } from 'node:child_process'
import { globSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { build } from 'esbuild'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const out = resolve(process.argv[2] ?? join(root, 'dist', 'package'))
const workspace = JSON.parse(readFileSync(join(root, 'package.json'), 'utf8'))

rmSync(out, { force: true, recursive: true })
mkdirSync(out, { recursive: true })

await build({
  bundle: true,
  entryPoints: [join(root, 'src', 'index.ts')],
  format: 'esm',
  logLevel: 'warning',
  outfile: join(out, 'index.js'),
  platform: 'node',
  target: 'node22'
})

const tsc = createRequire(import.meta.url).resolve('typescript/bin/tsc')

execFileSync(process.execPath, [tsc, '-p', join(root, 'tsconfig.build.json'), '--outDir', join(out, 'types')], { stdio: 'inherit' })

// The declarations are the supported surface: a type that leaks a workspace-internal import would not
// resolve for anyone installing the tarball.
const leaks = globSync('**/*.d.ts', { cwd: join(out, 'types') })
  .filter(file => readFileSync(join(out, 'types', file), 'utf8').includes('@hermes/'))

if (leaks.length) {
  throw new Error(`declarations import workspace-internal modules: ${leaks.join(', ')}`)
}

writeFileSync(join(out, 'package.json'), `${JSON.stringify({
  description: workspace.description,
  engines: { node: workspace.engines.node },
  exports: { '.': { default: './index.js', types: './types/index.d.ts' } },
  homepage: 'https://github.com/NousResearch/hermes-agent/tree/main/apps/client#readme',
  license: workspace.license,
  name: workspace.name,
  repository: { directory: 'apps/client', type: 'git', url: 'git+https://github.com/NousResearch/hermes-agent.git' },
  type: 'module',
  types: './types/index.d.ts',
  version: workspace.version
}, null, 2)}\n`)
// Contents, not modes: a checkout's file permissions must not decide what the tarball grants.
for (const [from, name] of [[join(root, 'README.md'), 'README.md'], [join(root, '..', '..', 'LICENSE'), 'LICENSE']]) {
  writeFileSync(join(out, name), readFileSync(from))
}
