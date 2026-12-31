import { describe, expect, it, vi } from 'vitest'

import { localGatewayWork, localUpdateAllRow, runningWorkRefusal } from './running-work'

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

  it('goes ahead when nothing runs, and for updates that do not keep Hermes closed', async () => {
    await expect(runningWorkRefusal({ mechanism: 'app-installer', activeWork: async () => [] }, false)).resolves.toBeNull()
    await expect(runningWorkRefusal({ mechanism: 'electron-updater' }, false)).resolves.toBeNull()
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

describe("what this device's gateway is doing", () => {
  it('asks passively, over the connection Hermes already has', async () => {
    const request = vi.fn(async () => ({ active_work: [chat], count: 1 }))

    await expect(localGatewayWork(request, vi.fn())).resolves.toEqual([chat])
    expect(request).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: 'local', passive: true, path: '/api/hermes/update/active-work' })
    )
  })

  it.each([
    ['no gateway runs', async () => Promise.reject(new Error('passive'))],
    ['an older gateway answers something else', async () => ({ detail: 'Not Found' })]
  ])('does not hold the update when %s', async (_case, request) => {
    await expect(localGatewayWork(request, vi.fn())).resolves.toEqual([])
  })

  it('does not hold the update for a gateway that never answers', async () => {
    vi.useFakeTimers()

    try {
      const work = localGatewayWork(() => new Promise(() => {}), vi.fn())
      await vi.advanceTimersByTimeAsync(5_000)
      await expect(work).resolves.toEqual([])
    } finally {
      vi.useRealTimers()
    }
  })
})
