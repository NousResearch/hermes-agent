import assert from 'node:assert/strict'
import path from 'node:path'

import { test } from 'vitest'

import { enableMainCompileCache } from './compile-cache'

test('enableMainCompileCache uses HERMES_DESKTOP_USER_DATA_DIR when set', () => {
  const calls: Array<string | undefined> = []
  const dir = enableMainCompileCache(
    () => '/ignored',
    { HERMES_DESKTOP_USER_DATA_DIR: '/tmp/hermes-ud' },
    cacheDir => calls.push(cacheDir)
  )

  assert.equal(dir, path.join(path.resolve('/tmp/hermes-ud'), 'v8-compile-cache'))
  assert.deepEqual(calls, [dir])
})

test('enableMainCompileCache falls back to getUserDataDir and never throws', () => {
  const dir = enableMainCompileCache(
    () => '/tmp/default-ud',
    {},
    cacheDir => cacheDir
  )

  assert.equal(dir, path.join('/tmp/default-ud', 'v8-compile-cache'))
  assert.equal(
    enableMainCompileCache(
      () => '/tmp/default-ud',
      {},
      () => {
        throw new Error('EACCES')
      }
    ),
    null
  )
  assert.equal(enableMainCompileCache(() => '', {}), null)
})
