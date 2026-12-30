import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import { resolveNotaryAuth } from './notarize.mjs'

const INLINE_KEY = '-----BEGIN PRIVATE KEY-----\ntok-TEST\n-----END PRIVATE KEY-----'
const KEY_ENV = { APPLE_API_KEY: INLINE_KEY, APPLE_API_KEY_ID: 'KEY123', APPLE_API_ISSUER: 'ISSUER456' }

let root
let tempDir
let umask
beforeEach(() => {
  root = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-key-file-test-'))
  tempDir = path.join(root, 'tmp')
  fs.mkdirSync(tempDir)
  umask = process.umask(0o022)
  vi.stubEnv('TMPDIR', tempDir)
})
afterEach(() => {
  vi.unstubAllEnvs()
  process.umask(umask)
  fs.rmSync(root, { recursive: true, force: true })
})

const mode = file => fs.statSync(file).mode & 0o777

test.skipIf(process.platform === 'win32')('an inline key for the build hooks is readable by its owner only and removed afterwards', () => {
  const { auth, cleanup } = resolveNotaryAuth(KEY_ENV)
  const keyPath = auth[auth.indexOf('--key') + 1]

  expect(keyPath.startsWith(tempDir + path.sep)).toBe(true)
  expect(fs.readFileSync(keyPath, 'utf8')).toBe(INLINE_KEY)
  expect(mode(keyPath)).toBe(0o600)
  expect(path.dirname(keyPath)).not.toBe(tempDir)
  expect(mode(path.dirname(keyPath))).toBe(0o700)

  cleanup()
  expect(fs.readdirSync(tempDir)).toEqual([])
})

test.skipIf(process.platform === 'win32')('notarize-artifact hands notarytool an owner-only key file and removes it afterwards', () => {
  const bin = path.join(root, 'bin')
  const seen = path.join(root, 'seen.json')
  const artifact = path.join(root, 'Hermes.dmg')
  fs.mkdirSync(bin)
  fs.writeFileSync(artifact, 'dmg')
  // Stands in for Apple's xcrun: records the key file as notarytool would find it.
  fs.writeFileSync(
    path.join(bin, 'xcrun'),
    `#!${process.execPath}
const fs = require('node:fs')
const path = require('node:path')
const args = process.argv.slice(2)
if (args[0] === 'notarytool') {
  const key = args[args.indexOf('--key') + 1]
  const mode = file => fs.statSync(file).mode & 0o777
  fs.writeFileSync(process.env.SEEN, JSON.stringify({
    text: fs.readFileSync(key, 'utf8'), key: mode(key), dir: mode(path.dirname(key)), parent: path.dirname(path.dirname(key))
  }))
}
`,
    { mode: 0o755 }
  )

  execFileSync(process.execPath, [path.join(import.meta.dirname, 'notarize-artifact.mjs'), artifact], {
    env: { ...process.env, ...KEY_ENV, APPLE_NOTARY_PROFILE: '', SEEN: seen, PATH: `${bin}${path.delimiter}${process.env.PATH}` }
  })

  expect(JSON.parse(fs.readFileSync(seen, 'utf8'))).toEqual({ text: INLINE_KEY, key: 0o600, dir: 0o700, parent: tempDir })
  expect(fs.readdirSync(tempDir)).toEqual([])
})
