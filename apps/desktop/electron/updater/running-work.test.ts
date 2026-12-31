import { describe, expect, it, vi } from 'vitest'

import { localUpdateAllRow, readActiveWork, runningWorkRefusal } from './running-work'

const chat = { kind: 'chat', title: 'Long report' }

describe('an install while this machine is working', () => {
  it('stops an update that would wait for the work, and names it, until the user confirms', async () => {
    const activeWork = vi.fn(async () => [chat])
    const strategy = { mechanism: 'app-installer' as const, activeWork }

    await expect(runningWorkRefusal(strategy, false)).resolves.toEqual({
      ok: false,
      mechanism: 'app-installer',
      error: 'active-work',
      activeWork: [chat]
    })
    await expect(runningWorkRefusal(strategy, true)).resolves.toBeNull()
    expect(activeWork).toHaveBeenCalledTimes(1)
  })

  it('says when the update can stop the work instead', async () => {
    const strategy = { mechanism: 'posix-handoff' as const, activeWork: async () => [chat], canStopActiveWork: () => true }

    await expect(runningWorkRefusal(strategy, false)).resolves.toMatchObject({ error: 'active-work', canStopActiveWork: true })
  })

  it('goes ahead when nothing runs, and for updates that do not keep Hermes closed', async () => {
    await expect(runningWorkRefusal({ mechanism: 'app-installer', activeWork: async () => [] }, false)).resolves.toBeNull()
    await expect(runningWorkRefusal({ mechanism: 'electron-updater' }, false)).resolves.toBeNull()
  })

  it('reads the gateway list, and never blocks an update on an answer it cannot read', async () => {
    const log = vi.fn()

    await expect(readActiveWork(async () => ({ active_work: [chat], count: 1 }), log)).resolves.toEqual([chat])
    await expect(readActiveWork(async () => ({ detail: 'Not Found' }), log)).resolves.toEqual([])
    expect(log).not.toHaveBeenCalled()

    const offline = async () => Promise.reject(new Error('no local gateway'))
    await expect(readActiveWork(offline, log)).resolves.toEqual([])
    expect(log).toHaveBeenCalledWith(expect.stringContaining('no local gateway'))
  })

  it('is a skipped row in Update all, unlike a failure', () => {
    const base = { connectionId: 'local' }

    expect(localUpdateAllRow(base, { ok: false, error: 'active-work', activeWork: [chat] })).toEqual({
      ...base,
      ok: false,
      skipped: true,
      reason: 'active-work',
      activeWork: [chat]
    })
    expect(localUpdateAllRow(base, { ok: false, message: 'no space' })).toEqual({ ...base, ok: false, detail: 'no space' })
    expect(localUpdateAllRow(base, { ok: true })).toEqual({ ...base, ok: true, detail: 'update started' })
  })
})
