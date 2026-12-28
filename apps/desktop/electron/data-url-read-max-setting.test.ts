import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, beforeEach, expect, it } from 'vitest'

import { createDataUrlReadMaxSetting } from './data-url-read-max-setting'

let dir = ''
let configPath = ''

beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-read-max-'))
  configPath = path.join(dir, 'data-url-read-max.json')
})

afterEach(() => {
  fs.chmodSync(configPath, 0o644)
  fs.rmSync(dir, { force: true, recursive: true })
})

it('applies a saved limit now and on the next launch', async () => {
  await expect(createDataUrlReadMaxSetting(configPath).set(24)).resolves.toMatchObject({ maxMb: 24 })

  expect(createDataUrlReadMaxSetting(configPath).get()).toMatchObject({ maxBytes: 24 * 1024 * 1024, maxMb: 24 })
})

it('rejects and keeps the saved limit when the file cannot be written', async () => {
  const setting = createDataUrlReadMaxSetting(configPath)
  await setting.set(24)
  fs.chmodSync(configPath, 0o444)

  await expect(setting.set(48)).rejects.toThrow()

  expect(setting.get().maxMb).toBe(24)
  expect(createDataUrlReadMaxSetting(configPath).get().maxMb).toBe(24)
})
