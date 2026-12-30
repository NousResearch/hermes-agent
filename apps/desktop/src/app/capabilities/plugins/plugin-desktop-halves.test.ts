import { describe, expect, it, vi } from 'vitest'

import { installDesktopHalves } from './plugin-desktop-halves'

const plan = (key: string, state: 'missing' | 'stale') => ({
  identifier: `https://github.com/acme/${key}.git`,
  key,
  name: key,
  sha: 'a'.repeat(40),
  ...(state === 'stale' ? { previousSha: 'b'.repeat(40) } : {}),
  state
})

describe('installDesktopHalves', () => {
  it('runs one install at a time, forcing a stale copy and not a missing one', async () => {
    const calls: { identifier: string; sha: string; force: boolean }[] = []

    const install = vi.fn(async (payload: { identifier: string; sha: string; force: boolean }) => {
      calls.push(payload)

      return { ok: true }
    })

    const summary = await installDesktopHalves([plan('one', 'missing'), plan('two', 'stale')], install)

    expect(calls.map(call => [call.identifier, call.force])).toEqual([
      ['https://github.com/acme/one.git', false],
      ['https://github.com/acme/two.git', true]
    ])
    expect(install).toHaveBeenLastCalledWith({
      force: true,
      identifier: 'https://github.com/acme/two.git',
      repairPackage: 'two',
      repairPreviousSha: 'b'.repeat(40),
      sha: 'a'.repeat(40)
    })
    expect(summary).toMatchObject({ failed: 0, installed: 2 })
  })

  it('records a failed clone and still installs the rest', async () => {
    const install = vi
      .fn()
      .mockResolvedValueOnce({ error: 'No desktop plugin.js found in this repository.', ok: false })
      .mockRejectedValueOnce(new Error('git is not available'))
      .mockResolvedValueOnce({ ok: true })

    const summary = await installDesktopHalves(
      [plan('one', 'missing'), plan('two', 'missing'), plan('three', 'missing')],
      install
    )

    expect(summary.installed).toBe(1)
    expect(summary.failed).toBe(2)
    expect(summary.rows.map(row => [row.key, row.status, row.error])).toEqual([
      ['one', 'failed', 'No desktop plugin.js found in this repository.'],
      ['two', 'failed', 'git is not available'],
      ['three', 'installed', undefined]
    ])
  })
})
