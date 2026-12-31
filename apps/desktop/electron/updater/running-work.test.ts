import { describe, expect, it, vi } from 'vitest'

import { localGatewayWork, type LocalGatewayWorkDeps, localUpdateAllRow, runningWorkRefusal } from './running-work'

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

  it('shows only what the window can read', async () => {
    const refuse = (work: unknown[]) =>
      runningWorkRefusal({ mechanism: 'posix-handoff', activeWork: async () => work }, false)

    await expect(refuse([null, 'x'])).resolves.toBeNull()
    await expect(refuse([null, chat, { kind: 'cron', title: 5 }])).resolves.toMatchObject({
      activeWork: [chat, { kind: 'cron', title: null }]
    })
  })

  it('tells Update all which update stopped, as only one kind can stop the work', async () => {
    const refusal = await runningWorkRefusal({ mechanism: 'posix-handoff', activeWork: async () => [chat] }, false)

    expect(localUpdateAllRow({}, refusal!)).toMatchObject({ reason: 'active-work', mechanism: 'posix-handoff' })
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
  const ask = (request: LocalGatewayWorkDeps['request'], primaryIsRemote = false) =>
    localGatewayWork({ log: vi.fn(), primaryIsRemote: () => primaryIsRemote, request })

  it('asks passively, over the connection Hermes already has', async () => {
    const request = vi.fn(async () => ({ active_work: [chat], count: 1 }))

    await expect(ask(request)).resolves.toEqual([chat])
    expect(request).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: 'local', passive: true, path: '/api/hermes/update/active-work' })
    )
  })

  it("never lists another computer's work, which this update would not stop", async () => {
    const request = vi.fn(async () => ({ active_work: [chat] }))

    await expect(ask(request, true)).resolves.toEqual([])
    expect(request).not.toHaveBeenCalled()
  })

  it.each([
    ['no gateway runs', async () => Promise.reject(new Error('passive'))],
    ['an older gateway answers something else', async () => ({ detail: 'Not Found' })]
  ])('does not hold the update when %s', async (_case, request) => {
    await expect(ask(request)).resolves.toEqual([])
  })

  it('does not hold the update for a gateway that never answers', async () => {
    vi.useFakeTimers()

    try {
      const work = ask(() => new Promise(() => {}))
      await vi.advanceTimersByTimeAsync(5_000)
      await expect(work).resolves.toEqual([])
    } finally {
      vi.useRealTimers()
    }
  })
})
