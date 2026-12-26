import { spawnSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { pathToFileURL } from 'node:url'

import { expect, it, onTestFinished, vi } from 'vitest'

import { retryHeldOpen } from './held-exe.mjs'

const refusal = (code, syscall = 'open') => Object.assign(new Error(`${code}: refused`), { code, syscall })

// Fails with each error in turn, then succeeds. `waited` sums the pauses instead of sleeping.
function attempt(errors) {
  const pending = [...errors]
  const run = { calls: 0, waited: 0 }
  vi.spyOn(console, 'warn').mockImplementation(() => {})
  onTestFinished(() => vi.restoreAllMocks())
  run.result = retryHeldOpen(
    'Hermes.exe',
    async () => {
      run.calls++
      if (pending.length) throw pending.shift()
    },
    async delay => {
      run.waited += delay
    }
  )
  return run
}

it('opens a free exe once, without waiting', async () => {
  const run = attempt([])
  await run.result
  expect(run).toMatchObject({ calls: 1, waited: 0 })
})

it.each(['UNKNOWN', 'EBUSY', 'EPERM', 'EACCES'])('waits out a hold that Windows reports as %s', async code => {
  const run = attempt([refusal(code), refusal(code)])
  await run.result
  expect(run.calls).toBe(3)
})

it('outlasts a scan of twenty seconds but gives up on a hold that never clears', async () => {
  const run = attempt(Array(1000).fill(refusal('UNKNOWN')))
  await expect(run.result).rejects.toMatchObject({ code: 'UNKNOWN' })
  expect(run.waited).toBeGreaterThan(20_000)
  expect(run.waited).toBeLessThan(60_000)

  const last = attempt(Array(run.calls - 1).fill(refusal('UNKNOWN')))
  await last.result
  expect(last.calls).toBe(run.calls)
})

it.each([
  ['a full disk', refusal('ENOSPC', 'write')],
  ['a missing folder', refusal('ENOENT')],
  ['an unknown error after the open', refusal('UNKNOWN', 'write')]
])('reports %s at once', async (_name, error) => {
  const run = attempt([error])
  await expect(run.result).rejects.toBe(error)
  expect(run).toMatchObject({ calls: 1, waited: 0 })
})

it("retries both of electron-builder's own exe rewrites in the builder child", () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'held-exe-'))
  onTestFinished(() => fs.rmSync(root, { recursive: true, force: true }))
  const probe = path.join(root, 'probe.mjs')
  fs.writeFileSync(
    probe,
    `import fsp from 'node:fs/promises'
import path from 'node:path'
import { createRequire } from 'node:module'
import { pathToFileURL } from 'node:url'
const lib = createRequire(${JSON.stringify(path.join(import.meta.dirname, '..', 'package.json'))}).resolve('app-builder-lib')
const load = file => import(pathToFileURL(path.join(path.dirname(lib), file)).href)
const { NtExecutable, NtExecutableResource, Resource } = await import(pathToFileURL(createRequire(lib).resolve('resedit')).href)
const { addWinAsarIntegrity } = await load('electron/win/electronWin.js')
const { editWindowsResources } = await load('util/win/resEdit.js')

const file = process.argv[2]
const lang = { lang: 1033, codepage: 1200 }
const exe = NtExecutable.createEmpty(false, false)
const blank = NtExecutableResource.from(exe)
const version = Resource.VersionInfo.createEmpty()
version.setStringValues(lang, { ProductName: 'before' })
version.outputToResourceEntries(blank.entries)
blank.outputResource(exe)
await fsp.writeFile(file, Buffer.from(exe.generate()))

const refused = new Set()
for (const [name, code] of [['readFile', 'EBUSY'], ['writeFile', 'UNKNOWN']]) {
  const original = fsp[name]
  fsp[name] = async (...args) => {
    if (refused.delete(name)) throw Object.assign(new Error(code + ': refused, open'), { code, syscall: 'open' })
    return original(...args)
  }
}
const refuseNext = () => ['readFile', 'writeFile'].forEach(name => refused.add(name))
refuseNext()
await addWinAsarIntegrity(file, { 'resources/app.asar': { algorithm: 'SHA256', hash: 'abc' } })
refuseNext()
await editWindowsResources({ file, versionStrings: { ProductName: 'Hermes' }, fileVersion: '1.2.3', productVersion: '1.2.3' })

const { entries } = NtExecutableResource.from(NtExecutable.from(await fsp.readFile(file)))
const [info] = Resource.VersionInfo.fromEntries(entries)
console.log(JSON.stringify([entries.some(entry => entry.type === 'INTEGRITY'), info.getStringValues(lang).ProductName]))
`
  )
  const preload = pathToFileURL(path.join(import.meta.dirname, 'patch-electron-builder-held-exe.mjs')).href
  const env = { ...process.env, NODE_OPTIONS: '' }
  delete env.VITEST
  const result = spawnSync(process.execPath, ['--import', preload, probe, path.join(root, 'Hermes.exe')], { encoding: 'utf8', env, timeout: 60_000 })
  expect(result.status, result.stderr).toBe(0)
  expect(JSON.parse(result.stdout.trim().split('\n').at(-1))).toEqual([true, 'Hermes'])
  expect(result.stderr.match(/is held \(\w+\)/g)).toEqual(['EBUSY', 'UNKNOWN', 'EBUSY', 'UNKNOWN'].map(code => `is held (${code})`))
})
