import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, expect, it, vi } from 'vitest'

import { run } from '../.github/actions/setup-pm/prune/index.mjs'

const directories = []
afterEach(() => {
  for (const path of directories.splice(0)) rmSync(path, { recursive: true, force: true })
})

it('prunes the saved uv cache to the lock at teardown, never during registration', () => {
  const directory = mkdtempSync(join(tmpdir(), 'pm-post-'))
  directories.push(directory)
  const state = join(directory, 'state')
  const execute = vi.fn(() => ({ status: 0 }))
  const cache = join(directory, 'cache with spaces')
  const python = join(directory, 'prepared Python')
  const lockSource = join(directory, 'checkout')
  run({ GITHUB_STATE: state, INPUT_PYTHON: python, INPUT_CACHE: cache, 'INPUT_LOCK-SOURCE': lockSource }, execute)
  expect(execute).not.toHaveBeenCalled()
  const saved = Object.fromEntries(readFileSync(state, 'utf8').trim().split('\n').map(line => {
    const index = line.indexOf('=')
    return [`STATE_${line.slice(0, index)}`, line.slice(index + 1)]
  }))
  run({ ...saved, UV_CACHE_DIR: 'a later unrelated cache' }, execute)
  expect(execute).toHaveBeenCalledWith(python, ['-m', 'pm.build_env', '--exact-lock', '--cache', cache, '--lock-source', lockSource], expect.objectContaining({
    env: expect.objectContaining(saved),
    stdio: 'inherit',
  }))
  execute.mockReturnValueOnce({ status: 1 })
  expect(() => run(saved, execute)).toThrow('PM cache prune failed')
})

function registered(directory, inputs) {
  const state = join(directory, 'state')
  run({ GITHUB_STATE: state, INPUT_PYTHON: 'py', INPUT_CACHE: 'cache', 'INPUT_LOCK-SOURCE': 'checkout', ...inputs }, vi.fn())
  return Object.fromEntries(readFileSync(state, 'utf8').trim().split('\n').map(line => {
    const index = line.indexOf('=')
    return [`STATE_${line.slice(0, index)}`, line.slice(index + 1)]
  }))
}

it('keeps only source-built wheels for a built cache, then prunes it to the lock', () => {
  const directory = mkdtempSync(join(tmpdir(), 'pm-post-'))
  directories.push(directory)
  const execute = vi.fn(() => ({ status: 0 }))
  run(registered(directory, { INPUT_CONTENTS: 'built' }), execute)
  expect(execute.mock.calls.map(call => call[1])).toEqual([
    ['-m', 'pm.build_env', '--prune-cache', '--ci', '--cache', 'cache'],
    ['-m', 'pm.build_env', '--exact-lock', '--cache', 'cache', '--lock-source', 'checkout'],
  ])
  execute.mockClear()
  execute.mockReturnValueOnce({ status: 1 })
  expect(() => run(registered(directory, { INPUT_CONTENTS: 'built' }), execute)).toThrow('PM cache prune failed')
  expect(execute).toHaveBeenCalledTimes(1)
})

it('rejects an unknown cache contents policy at registration', () => {
  const directory = mkdtempSync(join(tmpdir(), 'pm-post-'))
  directories.push(directory)
  expect(() => registered(directory, { INPUT_CONTENTS: 'everything' })).toThrow('invalid contents')
})
