import assert from 'node:assert/strict'

import { test } from 'vitest'

import { cachedBinaryResolver, selectRunnableBinary } from './select-runnable-binary'

const yes = () => true
const no = () => false

test.each([
  {
    // The reported machine: Intel-only /usr/local/bin/git ahead on PATH of a
    // working /usr/bin/git — it exists, so existence-only selection commits to
    // it, and it fails at spawn with errno -86 (Bad CPU type in executable).
    name: 'an existing but unlaunchable earlier candidate is skipped for a later one that runs',
    candidates: ['/usr/local/bin/git', '/usr/bin/git'],
    binaryRuns: async (p: string) => p === '/usr/bin/git',
    expected: '/usr/bin/git'
  },
  {
    name: 'the first candidate wins when it both exists and runs',
    candidates: ['/opt/homebrew/bin/gh', '/usr/local/bin/gh'],
    binaryRuns: async () => true,
    expected: '/opt/homebrew/bin/gh'
  },
  {
    // Preserves pre-probe behaviour where the probe itself cannot run
    // (locked-down execution policy, AV interposing on spawn) instead of
    // skipping a binary that would have worked.
    name: 'when no candidate runs, fall back to the first that exists',
    candidates: ['/usr/local/bin/git', '/usr/bin/git'],
    binaryRuns: async () => false,
    expected: '/usr/local/bin/git'
  }
])('$name', async ({ candidates, binaryRuns, expected }) => {
  assert.equal(await selectRunnableBinary({ candidates, fileExists: yes, binaryRuns }), expected)
})

test('missing candidates are never probed, and nothing existing yields null for the caller fallback', async () => {
  // Probing a non-existent path would cost a failed spawn per candidate.
  const probed: string[] = []

  const result = await selectRunnableBinary({
    candidates: ['/opt/homebrew/bin/gh', '/usr/local/bin/gh', '/usr/bin/gh'],
    fileExists: (p: string) => p === '/usr/bin/gh',
    binaryRuns: async (p: string) => {
      probed.push(p)

      return true
    }
  })

  assert.equal(result, '/usr/bin/gh')
  assert.deepEqual(probed, ['/usr/bin/gh'])

  assert.equal(
    await selectRunnableBinary({ candidates: ['/opt/homebrew/bin/gh'], fileExists: no, binaryRuns: async () => false }),
    null
  )
  assert.equal(await selectRunnableBinary({ candidates: [], fileExists: yes, binaryRuns: async () => true }), null)
})

test('concurrent lookups share version probes, retry a miss and retain a working binary', async () => {
  let installed = false
  let lookups = 0
  const tried: string[] = []
  const resolve = cachedBinaryResolver(() => {
    lookups += 1

    return selectRunnableBinary({
      candidates: ['broken', 'working', 'later'],
      fileExists: () => installed,
      binaryRuns: async candidate => {
        tried.push(candidate)

        return candidate === 'working'
      }
    })
  })

  assert.equal(await resolve(), null)
  installed = true
  assert.deepEqual(await Promise.all([resolve(), resolve()]), ['working', 'working'])
  assert.equal(await resolve(), 'working')
  assert.equal(lookups, 2)
  assert.deepEqual(tried, ['broken', 'working'])
})

test('a kept binary that is gone, or a bare name that never was a file, is looked up again', async () => {
  const onDisk = new Set<string>()
  const resolve = cachedBinaryResolver(
    async () => (onDisk.has('/bundled/git') ? '/bundled/git' : 'git'),
    file => onDisk.has(file)
  )

  assert.equal(await resolve(), 'git')
  onDisk.add('/bundled/git')
  assert.equal(await resolve(), '/bundled/git')
  onDisk.clear()
  assert.equal(await resolve(), 'git')
})
