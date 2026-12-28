import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, test } from 'vitest'

import { DEFAULT_PROJECT_DIR_CONFIG_FILENAME, writeDefaultProjectDirFile } from './default-project-dir'

const tempDirs: string[] = []

function makeTempDir() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-default-project-dir-'))
  tempDirs.push(dir)
  return dir
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!
    try {
      fs.chmodSync(dir, 0o755)
    } catch {
      // Directory may already be removed.
    }
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

test('writeDefaultProjectDirFile writes resolved dir atomically and leaves no temp files', () => {
  const userData = makeTempDir()
  const target = path.join(userData, DEFAULT_PROJECT_DIR_CONFIG_FILENAME)
  const chosen = path.join(userData, 'projects', 'demo')

  writeDefaultProjectDirFile(target, chosen)

  assert.deepEqual(JSON.parse(fs.readFileSync(target, 'utf8')), { dir: path.resolve(chosen) })
  assert.deepEqual(fs.readdirSync(userData), [DEFAULT_PROJECT_DIR_CONFIG_FILENAME])
})

test('writeDefaultProjectDirFile clears preference with an empty object atomically', () => {
  const userData = makeTempDir()
  const target = path.join(userData, DEFAULT_PROJECT_DIR_CONFIG_FILENAME)

  writeDefaultProjectDirFile(target, path.join(userData, 'initial'))
  writeDefaultProjectDirFile(target, null)

  assert.deepEqual(JSON.parse(fs.readFileSync(target, 'utf8')), {})
  assert.deepEqual(fs.readdirSync(userData), [DEFAULT_PROJECT_DIR_CONFIG_FILENAME])
})

test('writeDefaultProjectDirFile throws on read-only directory and preserves prior file contents', () => {
  const userData = makeTempDir()
  const target = path.join(userData, DEFAULT_PROJECT_DIR_CONFIG_FILENAME)
  const originalDir = path.join(userData, 'original')
  const replacementDir = path.join(userData, 'replacement')

  writeDefaultProjectDirFile(target, originalDir)
  const before = fs.readFileSync(target, 'utf8')

  if (process.getuid?.() === 0) {
    return
  }

  fs.chmodSync(userData, 0o555)

  try {
    assert.throws(() => writeDefaultProjectDirFile(target, replacementDir), { code: 'EACCES' })
  } finally {
    fs.chmodSync(userData, 0o755)
  }

  assert.equal(fs.readFileSync(target, 'utf8'), before)
  assert.deepEqual(fs.readdirSync(userData), [DEFAULT_PROJECT_DIR_CONFIG_FILENAME])
})

test('writeDefaultProjectDirFile removes temp file and throws when rename target is a directory', () => {
  const userData = makeTempDir()
  const target = path.join(userData, DEFAULT_PROJECT_DIR_CONFIG_FILENAME)
  fs.mkdirSync(target)

  assert.throws(() => writeDefaultProjectDirFile(target, path.join(userData, 'projects')))
  assert.deepEqual(fs.readdirSync(userData), [DEFAULT_PROJECT_DIR_CONFIG_FILENAME])
})
