import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { localUpdateAllRow, runningWorkRefusal } from './running-work'

import type { UpdaterMechanism } from './index'

const chat = { kind: 'chat', title: 'Long report' }

describe('an install while this machine is working', () => {
  beforeEach(() => void vi.useFakeTimers())
  afterEach(() => void vi.useRealTimers())

  it('stops an App Installer update and names the work, until the user confirms', async () => {
    const read = vi.fn(async () => ({ active_work: [chat] }))

    await expect(runningWorkRefusal('app-installer', false, read)).resolves.toEqual({
      ok: false,
      mechanism: 'app-installer',
      error: 'active-work',
      activeWork: [chat]
    })
    await expect(runningWorkRefusal('app-installer', true, read)).resolves.toBeNull()
    expect(read).toHaveBeenCalledTimes(1)
  })

  it.each<UpdaterMechanism>(['electron-updater', 'microsoft-store', 'windows-handoff', 'manual'])(
    'never asks for %s, which does not keep Hermes closed',
    async mechanism => {
      const read = vi.fn(async () => ({ active_work: [chat] }))

      await expect(runningWorkRefusal(mechanism, false, read)).resolves.toBeNull()
      expect(read).not.toHaveBeenCalled()
    }
  )

  it.each<[string, () => Promise<{ active_work?: unknown }>]>([
    ['nothing runs', async () => ({ active_work: [] })],
    ['the gateway is stopped', () => Promise.reject(new Error('not running'))],
    ['an older gateway answers something else', async () => ({})]
  ])('goes ahead when %s', async (_case, read) => {
    await expect(runningWorkRefusal('app-installer', false, read)).resolves.toBeNull()
  })

  it('waits five seconds in all for a gateway that does not answer', async () => {
    const settled = vi.fn()
    void runningWorkRefusal('app-installer', false, () => new Promise(() => undefined)).then(settled)

    await vi.advanceTimersByTimeAsync(4_999)
    expect(settled).not.toHaveBeenCalled()
    await vi.advanceTimersByTimeAsync(1)
    expect(settled).toHaveBeenCalledWith(null)
  })

  it('is a skipped row in Update all, unlike a failure', () => {
    const base = { connectionId: 'local' }

    expect(localUpdateAllRow(base, { ok: false, error: 'active-work' })).toMatchObject({ ok: false, skipped: true, reason: 'active-work' })
    expect(localUpdateAllRow(base, { ok: false, message: 'no space' })).toEqual({ ...base, ok: false, detail: 'no space' })
    expect(localUpdateAllRow(base, { ok: true })).toEqual({ ...base, ok: true, detail: 'update started' })
  })
})
