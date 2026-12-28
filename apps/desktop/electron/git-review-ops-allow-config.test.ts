import assert from 'node:assert/strict'

import { test, vi } from 'vitest'

const calls = vi.hoisted(() => [] as Array<Record<string, unknown>>)

vi.mock('simple-git', () => ({
  simpleGit: (options: Record<string, unknown>) => {
    calls.push(options)

    const api = { env: () => api }

    return api
  }
}))

test('every config key the rail pins is authorized through simpleGit allowConfig', async () => {
  const { gitFor } = await import('./git-review-ops')

  gitFor(process.cwd(), 'git')

  assert.equal(calls.length, 1)
  const [options] = calls
  const allowConfig = options.allowConfig as string[]
  const config = options.config as string[]

  assert.ok(Array.isArray(allowConfig), 'simpleGit must be given allowConfig')
  assert.ok(config.length > 0)
  for (const entry of config) {
    const key = entry.split('=')[0].trim()
    assert.ok(allowConfig.includes(key), `${key} is pinned as -c but not listed in allowConfig`)
  }
  for (const key of ['core.alternateRefsCommand', 'diff.suppressBlankEmpty']) {
    assert.ok(allowConfig.includes(key), `${key} must be authorized`)
  }
})
