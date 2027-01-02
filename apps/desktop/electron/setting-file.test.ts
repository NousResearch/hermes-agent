import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, beforeEach, expect, it } from 'vitest'

import { createDataUrlReadMaxSetting } from './data-url-read-max-setting'
import { createSecretStoragePolicyStore, turnEncryptionOff } from './secret-storage-policy'
import { writeSettingFile } from './setting-file'

// Mode bits stop neither root nor Windows.
const canLockFolder = process.platform !== 'win32' && process.getuid?.() !== 0

let dir = ''

beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-setting-file-'))
})

afterEach(() => {
  fs.chmodSync(dir, 0o755)
  fs.rmSync(dir, { force: true, recursive: true })
})

it('bounds an individual preview without changing the saved attachment limit', () => {
  const limit = createDataUrlReadMaxSetting(path.join(dir, 'limit.json'))
  const mb = 1024 * 1024
  limit.set(24)
  expect(limit.get(16 * mb).maxBytes).toBe(16 * mb)
  expect(limit.get().maxBytes).toBe(24 * mb)
  limit.set(4)
  expect(limit.get(16 * mb).maxBytes).toBe(4 * mb)
})

it.runIf(canLockFolder)('a setting that cannot be written throws and stays as saved, on disk and in memory', () => {
  const file = path.join(dir, 'setting.json')
  const limitFile = path.join(dir, 'limit.json')
  const policyFile = path.join(dir, 'policy.json')
  const limit = createDataUrlReadMaxSetting(limitFile)

  const policy = createSecretStoragePolicyStore({
    readText: () => fs.readFileSync(policyFile, 'utf8'),
    writeText: text => fs.writeFileSync(`${policyFile}.tmp`, text)
  })

  writeSettingFile(file, { shortcut: 'Alt+J' })
  limit.set(24)
  const names = fs.readdirSync(dir)
  fs.chmodSync(dir, 0o555)

  expect(() => writeSettingFile(file, { shortcut: 'Alt+K' })).toThrow('Could not write setting.json (EACCES: permission denied)')
  expect(() => limit.set(48)).toThrow('EACCES')
  expect(() => policy.set({ migrated: true, on: true })).toThrow('EACCES')

  expect(JSON.parse(fs.readFileSync(file, 'utf8'))).toEqual({ shortcut: 'Alt+J' })
  expect(limit.get().maxMb).toBe(24)
  expect(createDataUrlReadMaxSetting(limitFile).get().maxMb).toBe(24)
  expect(policy.get()).toEqual({ migrated: false, on: false })
  expect(fs.readdirSync(dir)).toEqual(names)
})

it.runIf(canLockFolder)('a setting file marked read-only is refused, not replaced, and saves again once unlocked', () => {
  const limitFile = path.join(dir, 'limit.json')
  const limit = createDataUrlReadMaxSetting(limitFile)
  limit.set(24)
  fs.chmodSync(limitFile, 0o444)

  expect(() => limit.set(48)).toThrow('Could not write limit.json (EACCES: permission denied)')
  expect(limit.get().maxMb).toBe(24)
  expect(JSON.parse(fs.readFileSync(limitFile, 'utf8'))).toEqual({ maxMb: 24 })
  expect(fs.statSync(limitFile).mode & 0o777).toBe(0o444)

  fs.chmodSync(limitFile, 0o644)
  expect(limit.set(48).maxMb).toBe(48)
})

// Write 1 proves the policy can be saved; write 2 is the switch itself, and can still meet a full disk.
it.each([1, 2])('a refused switch-off leaves encryption on and the secrets encrypted (policy write %i fails)', failing => {
  let saved = JSON.stringify({ migrated: true, on: true })
  let secret = 'encrypted'
  let writes = 0
  const seen: string[] = []

  const policy = createSecretStoragePolicyStore({
    readText: () => saved,
    writeText: text => {
      if (++writes === failing) {
        throw new Error('ENOSPC')
      }

      saved = text
    }
  })

  const secrets = {
    decryptAll: () => void seen.push((secret = 'plain')),
    encryptAll: () => void seen.push((secret = 'encrypted'))
  }

  expect(() => turnEncryptionOff(policy, secrets)).toThrow('ENOSPC')
  expect({ inUse: policy.get().on, saved: JSON.parse(saved).on, secret }).toEqual({ inUse: true, saved: true, secret: 'encrypted' })
  expect(seen).toEqual(failing === 1 ? [] : ['plain', 'encrypted'])

  turnEncryptionOff(policy, secrets)
  expect({ inUse: policy.get().on, saved: JSON.parse(saved).on, secret }).toEqual({ inUse: false, saved: false, secret: 'plain' })
})

it('leaves no temp file when the last step fails, and the next save goes through', () => {
  const file = path.join(dir, 'setting.json')
  fs.mkdirSync(file)

  expect(() => writeSettingFile(file, { on: true })).toThrow('Could not write')
  expect(fs.readdirSync(dir)).toEqual(['setting.json'])

  fs.rmdirSync(file)
  writeSettingFile(file, { on: true })
  expect(JSON.parse(fs.readFileSync(file, 'utf8'))).toEqual({ on: true })
})
