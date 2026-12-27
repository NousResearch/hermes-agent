import { spawn } from 'node:child_process'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { resolveTypechecker, withIncremental } from '../../../scripts/build/run-tsrs.mjs'

const desktopDir = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const checker = resolveTypechecker({ cwd: desktopDir })
if (checker.tool === 'tsc') {
  process.stderr.write(`typecheck: tsrs has no native package for this host (${checker.reason}); using tsc\n`)
}

const checks = [
  { name: 'renderer', args: ['-p', '.', '--noEmit'] },
  { name: 'electron', args: ['-p', 'tsconfig.electron.json', '--noEmit'] },
  { name: 'e2e', args: ['-p', 'tsconfig.e2e.json', '--noEmit'] },
  {
    name: 'electron-builder',
    args: [
      '--ignoreConfig',
      '--allowJs',
      '--checkJs',
      '--noEmit',
      '--skipLibCheck',
      '--module',
      'nodenext',
      '--moduleResolution',
      'nodenext',
      '--target',
      'es2022',
      'electron-builder.config.cjs'
    ]
  }
]

function runCheck({ name, args }) {
  return new Promise(resolveResult => {
    const child = spawn(process.execPath, [checker.bin, ...withIncremental(args, { cwd: desktopDir })], {
      cwd: desktopDir,
      stdio: ['ignore', 'pipe', 'pipe']
    })
    const chunks = []
    child.stdout.on('data', chunk => chunks.push(chunk))
    child.stderr.on('data', chunk => chunks.push(chunk))
    child.on('error', err => {
      resolveResult({ name, code: 1, output: `failed to spawn ${checker.tool}: ${err.message}\n` })
    })
    child.on('close', code => {
      resolveResult({ name, code: code ?? 1, output: Buffer.concat(chunks).toString('utf8') })
    })
  })
}

const results = await Promise.all(checks.map(runCheck))
const failed = results.filter(result => result.code !== 0)

for (const result of failed) {
  process.stderr.write(`[typecheck:${result.name}]\n${result.output}`)
}

if (failed.length > 0) {
  process.exitCode = 1
}
