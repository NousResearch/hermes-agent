import { beforeEach, describe, expect, it, vi } from 'vitest'

import { deferred } from '../test/deferred'

import {
  $approvalModes,
  approvalModeForOwner,
  approvalModeRead,
  type ApprovalOwner,
  forgetApprovalModeForOwner,
  reconcileApprovalModeForOwner,
  setApprovalModeForOwner,
  syncApprovalModeForOwner
} from './approval-mode'

const on = (profile: string, connectionId: null | string = 'local'): ApprovalOwner => ({ connectionId, profile })

describe('agent-scoped approval mode cache', () => {
  beforeEach(() => $approvalModes.set({}))

  it('labels an unread profile Smart by default and adopts backend truth', async () => {
    expect(approvalModeForOwner(on('default'))).toBe('smart')

    const request = vi.fn(async () => ({ value: 'manual' }))
    await syncApprovalModeForOwner(request, on('default'))

    expect(request).toHaveBeenCalledWith('config.get', { key: 'approvals.mode', profile: 'default' })
    expect(approvalModeForOwner(on('default'))).toBe('manual')
  })

  it('scopes reads and writes to the named profile so a non-launch profile is not misrouted', async () => {
    const readWork = vi.fn(async () => ({ value: 'off' }))
    await syncApprovalModeForOwner(readWork, on('work'))
    expect(readWork).toHaveBeenCalledWith('config.get', { key: 'approvals.mode', profile: 'work' })

    const writeWork = vi.fn(async () => ({ value: 'manual' }))
    await setApprovalModeForOwner(writeWork, on('work'), 'manual')
    expect(writeWork).toHaveBeenCalledWith('config.set', {
      key: 'approvals.mode',
      value: 'manual',
      profile: 'work'
    })
  })

  it('omits the profile param for a blank profile so the backend keeps its launch scope', async () => {
    const request = vi.fn(async () => ({ value: 'smart' }))
    await syncApprovalModeForOwner(request, on('   '))
    expect(request).toHaveBeenCalledWith('config.get', { key: 'approvals.mode' })

    const write = vi.fn(async () => ({ value: 'off' }))
    await setApprovalModeForOwner(write, on(''), 'off')
    expect(write).toHaveBeenCalledWith('config.set', { key: 'approvals.mode', value: 'off' })
  })

  it('keeps profile values isolated', async () => {
    await syncApprovalModeForOwner(
      vi.fn(async () => ({ value: 'manual' })),
      on('work')
    )
    await syncApprovalModeForOwner(
      vi.fn(async () => ({ value: 'off' })),
      on('personal')
    )

    expect(approvalModeForOwner(on('work'))).toBe('manual')
    expect(approvalModeForOwner(on('personal'))).toBe('off')
    expect(approvalModeForOwner(on('default'))).toBe('smart')
  })

  it('keeps same-named profiles on different gateways apart (#166589)', async () => {
    await syncApprovalModeForOwner(
      vi.fn(async () => ({ value: 'off' })),
      on('default', 'local')
    )
    await syncApprovalModeForOwner(
      vi.fn(async () => ({ value: 'smart' })),
      on('default', 'box')
    )

    expect(approvalModeForOwner(on('default', 'local'))).toBe('off')
    expect(approvalModeForOwner(on('default', 'box'))).toBe('smart')
    expect(approvalModeForOwner(on('default', 'other'))).toBe('smart')

    await setApprovalModeForOwner(
      vi.fn(async () => ({ value: 'manual' })),
      on('default', 'box'),
      'manual'
    )
    expect(approvalModeForOwner(on('default', 'box'))).toBe('manual')
    expect(approvalModeForOwner(on('default', 'local'))).toBe('off')
  })

  it("files a blank connection under the window's own gateway", () => {
    reconcileApprovalModeForOwner(on('work', null), 'off')

    expect(approvalModeForOwner(on('work', 'local'))).toBe('off')
    expect(approvalModeForOwner(on('work', 'box'))).toBe('smart')
  })

  it('rolls consecutive failed writes back to the last authoritative value', async () => {
    await syncApprovalModeForOwner(
      vi.fn(async () => ({ value: 'smart' })),
      on('default')
    )
    const first = deferred<{ value: string }>()
    const second = deferred<{ value: string }>()

    const request = vi
      .fn()
      .mockImplementationOnce(() => first.promise)
      .mockImplementationOnce(() => second.promise)

    const staleWrite = setApprovalModeForOwner(request, on('default'), 'manual')
    const currentWrite = setApprovalModeForOwner(request, on('default'), 'off')
    expect(approvalModeForOwner(on('default'))).toBe('off')

    first.reject(new Error('old failure'))
    await expect(staleWrite).rejects.toThrow('old failure')
    expect(approvalModeForOwner(on('default'))).toBe('off')

    second.reject(new Error('current failure'))
    await expect(currentWrite).rejects.toThrow('current failure')
    expect(approvalModeForOwner(on('default'))).toBe('smart')
  })

  it('lets a backend event supersede an optimistic write and its later failure', async () => {
    const write = deferred<{ value: string }>()

    const pending = setApprovalModeForOwner(
      vi.fn(() => write.promise),
      on('work'),
      'off'
    )

    reconcileApprovalModeForOwner(on('work'), 'smart')
    expect(approvalModeForOwner(on('work'))).toBe('smart')

    write.reject(new Error('late failure'))
    await expect(pending).rejects.toThrow('late failure')
    expect(approvalModeForOwner(on('work'))).toBe('smart')
  })

  it('ignores a stale initial read after a newer write succeeds', async () => {
    const read = deferred<{ value: string }>()

    const request = vi
      .fn()
      .mockImplementationOnce(() => read.promise)
      .mockResolvedValueOnce({ value: 'off' })

    const staleRead = syncApprovalModeForOwner(request, on('default'))
    await setApprovalModeForOwner(request, on('default'), 'off')
    read.resolve({ value: 'manual' })
    await staleRead

    expect(approvalModeForOwner(on('default'))).toBe('off')
  })

  it('invalidates a first in-flight read when forgotten on disconnect before landing', async () => {
    const owner = on('never-read-yet', 'box-a')
    const stale = deferred<{ value: string }>()
    const fresh = deferred<{ value: string }>()

    const staleReq = syncApprovalModeForOwner(
      vi.fn(() => stale.promise),
      owner
    )

    // Disconnecting while the very first read is still in flight must supersede it
    // without emitting a spurious store update.
    let updates = 0
    const unsub = $approvalModes.listen(() => {
      updates += 1
    })
    forgetApprovalModeForOwner(owner)
    unsub()
    expect(updates).toBe(0)

    stale.resolve({ value: 'off' })
    await staleReq
    expect(approvalModeRead($approvalModes.get(), owner)).toBe(false)

    // A subsequent read after reconnect uses a higher revision and wins cleanly.
    const freshReq = syncApprovalModeForOwner(
      vi.fn(() => fresh.promise),
      owner
    )
    fresh.resolve({ value: 'manual' })
    await freshReq
    expect(approvalModeForOwner(owner)).toBe('manual')
  })

})
