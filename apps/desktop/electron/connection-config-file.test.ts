import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, beforeEach, expect, test } from 'vitest'

import { readConnectionConfigFile, writeConnectionConfigFile } from './connection-config-file'

// connection.json holds the remote gateway token (#77486). Windows uses a DACL instead of mode
// bits; hardening.test.ts covers that branch.
const posixTest = test.runIf(process.platform !== 'win32')
const modeOf = (file: string) => fs.statSync(file).mode & 0o777

const CONFIG = {
  mode: 'remote',
  remote: { url: 'https://gw.example.com', authMode: 'token', token: { encoding: 'safeStorage', value: 'BLOB' } },
  profiles: {}
}

let dir: string
let file: string

beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'connection-config-file-'))
  file = path.join(dir, 'userData', 'connection.json')
})

afterEach(() => fs.rmSync(dir, { force: true, recursive: true }))

function writeLoose(text: string) {
  fs.mkdirSync(path.dirname(file), { recursive: true })
  fs.writeFileSync(file, text)
  // chmod, not `mode:`, so the umask cannot hide the loose starting point.
  fs.chmodSync(file, 0o644)
}

posixTest('a write leaves connection.json owner-only, new or replacing a readable one', () => {
  writeConnectionConfigFile(file, CONFIG)
  expect(modeOf(file)).toBe(0o600)

  writeLoose('{}')
  writeConnectionConfigFile(file, CONFIG)
  expect(modeOf(file)).toBe(0o600)
  expect(readConnectionConfigFile(file)).toEqual(CONFIG)
})

// The truncated file still holds the token bytes, and nothing rewrites it after the local fallback.
posixTest.each([
  ['valid', JSON.stringify(CONFIG), CONFIG],
  ['truncated', JSON.stringify(CONFIG).slice(0, -5), { mode: 'local', remote: {}, profiles: {} }]
])('reading a %s group-readable connection.json tightens it and keeps its bytes', (_name, text, expected) => {
  writeLoose(text)

  expect(readConnectionConfigFile(file)).toEqual(expected)
  expect(modeOf(file)).toBe(0o600)
  expect(fs.readFileSync(file, 'utf8')).toBe(text)
})
