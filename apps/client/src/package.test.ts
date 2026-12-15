// The package as a stranger gets it: build, `npm pack`, install the tarball into an empty Node project
// outside this checkout, then import it with plain Node and typecheck a consumer against its types.
import { execFileSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'

import { afterAll, expect, it } from 'vitest'

const root = resolve(import.meta.dirname, '..')
const scratch = mkdtempSync(join(tmpdir(), 'hermes-client-pack-'))
const tsc = createRequire(import.meta.url).resolve('typescript/bin/tsc')

afterAll(() => rmSync(scratch, { force: true, recursive: true }))

// npm runs outside the checkout: the workspace manifests refuse it on purpose.
const npm = (cwd: string, ...args: string[]) => execFileSync('npm', args, {
  cwd, encoding: 'utf8', env: { ...process.env, npm_config_audit: 'false', npm_config_cache: join(scratch, 'npm-cache'),
    npm_config_fund: 'false', npm_config_offline: 'true', npm_config_update_notifier: 'false' },
  shell: process.platform === 'win32'
})

it('installs from its tarball into a clean project and works there with plain Node and tsc', () => {
  const app = join(scratch, 'app')

  execFileSync(process.execPath, [join(root, 'scripts', 'build.mjs'), join(scratch, 'package')], { stdio: 'pipe' })
  npm(scratch, 'pack', join(scratch, 'package'), '--pack-destination', scratch)
  const tarball = readdirSync(scratch).find(name => name.endsWith('.tgz'))!

  mkdirSync(app)
  writeFileSync(join(app, 'package.json'), '{"name":"clean-app","private":true,"type":"module"}\n')
  npm(app, 'install', join(scratch, tarball))
  // No runtime dependencies: the tarball is the whole install.
  expect(readdirSync(join(app, 'node_modules')).filter(name => !name.startsWith('.'))).toEqual(['@nousresearch'])

  const loaded = execFileSync(process.execPath, ['--input-type=module', '-e',
    "const m = await import('@nousresearch/hermes-client'); console.log(JSON.stringify([Object.keys(m).sort(), m.SUPPORTED.minimumHermes]))"],
  { cwd: app, encoding: 'utf8' })

  expect(JSON.parse(loaded)).toEqual([['AttachError', 'COMPATIBILITY', 'HermesClient', 'IncompatibleGatewayError',
    'LostTurnError', 'ProfileMismatchError', 'SUPPORTED', 'Thread', 'hermesAttach', 'incompatibility'], 'v0.23.1'])

  writeFileSync(join(app, 'consumer.ts'), [
    "import { HermesClient, LostTurnError, type TurnResult } from '@nousresearch/hermes-client'",
    "const client = await HermesClient.connect({ profile: 'work', onApproval: request => request.choices.includes('deny') ? 'deny' : 'once' })",
    'const thread = await client.startThread({ cwd: process.cwd() })',
    "const result: TurnResult = await thread.run('hi', { signal: AbortSignal.timeout(1000), onText: text => void text })",
    "  .catch(async (error: unknown) => { if (error instanceof LostTurnError) { await thread.discardLostTurn(error) } throw error })",
    'thread.release()',
    'console.log(result.outcome, client.reconnects)'
  ].join('\n'))
  writeFileSync(join(app, 'tsconfig.json'), JSON.stringify({ compilerOptions: {
    lib: ['ES2023', 'DOM'], module: 'NodeNext', noEmit: true, skipLibCheck: false, strict: true, target: 'ES2023', types: []
  }, files: ['consumer.ts', 'process.d.ts'] }))
  // `process` comes from @types/node in a real project; a declaration keeps this one dependency-free.
  writeFileSync(join(app, 'process.d.ts'), 'declare const process: { cwd(): string }\n')
  execFileSync(process.execPath, [tsc, '-p', app], { cwd: app, encoding: 'utf8' })
}, 180_000)
