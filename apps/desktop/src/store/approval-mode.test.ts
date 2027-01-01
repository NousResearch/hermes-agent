import { beforeEach, describe, expect, it, vi } from 'vitest'

import { deferred } from '../test/deferred'

import {
  $approvalModes,
  $approvalModesManaged,
  approvalModeForOwner,
  approvalModeManagedIn,
  approvalModeRead,
  type ApprovalOwner,
  forgetApprovalModeForOwner,
  reconcileApprovalModeForOwner,
  setApprovalModeForOwner,
  syncApprovalModeForOwner
} from './approval-mode'

const on = (profile: string, connectionId: null | string = 'local'): ApprovalOwner => ({ connectionId, profile })

describe('agent-scoped approval mode cache', () => {
  beforeEach(() => {
    $approvalModes.set({})
    $approvalModesManaged.set({})
  })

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

  it.each(['read', 'write'] as const)(
    'rolls back a failed write when the refresh also fails (%s fails first)',
    async first => {
      const owner = on('work')
      reconcileApprovalModeForOwner(owner, 'manual')
      const read = deferred()
      const write = deferred()
      const saving = setApprovalModeForOwner(() => write.promise, owner, 'smart')
      const refreshing = syncApprovalModeForOwner(() => read.promise, owner)
      expect(approvalModeForOwner(owner)).toBe('smart')

      const failures = Promise.all([
        expect(saving).rejects.toThrow('offline'),
        expect(refreshing).rejects.toThrow('offline')
      ])
      for (const request of first === 'read' ? [read, write] : [write, read]) {
        request.reject(new Error('offline'))
      }
      await failures
      expect(approvalModeForOwner(owner)).toBe('manual')
    }
  )

  it('keeps a successful refresh when the earlier write subsequently fails', async () => {
    const owner = on('work')
    reconcileApprovalModeForOwner(owner, 'manual')
    const write = deferred()
    const saving = setApprovalModeForOwner(() => write.promise, owner, 'smart')
    await syncApprovalModeForOwner(async () => ({ value: 'off' }), owner)

    write.reject(new Error('offline'))
    await expect(saving).rejects.toThrow('offline')
    expect(approvalModeForOwner(owner)).toBe('off')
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

  it('tracks administrator-managed state per owner and clears it on unmanaged reads or forget', async () => {
    await syncApprovalModeForOwner(
      vi.fn(async () => ({ value: 'manual', managed: true })),
      on('work', 'box')
    )
    expect(approvalModeManagedIn($approvalModesManaged.get(), on('work', 'box'))).toBe(true)
    expect(approvalModeManagedIn($approvalModesManaged.get(), on('work', 'local'))).toBe(false)

    await syncApprovalModeForOwner(
      vi.fn(async () => ({ value: 'smart' })),
      on('work', 'box')
    )
    expect(approvalModeManagedIn($approvalModesManaged.get(), on('work', 'box'))).toBe(false)

    await syncApprovalModeForOwner(
      vi.fn(async () => ({ value: 'manual', managed: true })),
      on('work', 'box')
    )
    forgetApprovalModeForOwner(on('work', 'box'))
    expect(approvalModeManagedIn($approvalModesManaged.get(), on('work', 'box'))).toBe(false)
  })

  it('keeps managed state when session.info races config.get, while disconnect drops stale reads', async () => {
    const read = deferred<{ managed?: boolean; value: string }>()
    const pendingRead = syncApprovalModeForOwner(() => read.promise, on('work', 'box'))

    reconcileApprovalModeForOwner(on('work', 'box'), 'smart')
    read.resolve({ value: 'manual', managed: true })
    await pendingRead

    expect(approvalModeForOwner(on('work', 'box'))).toBe('smart')
    expect(approvalModeManagedIn($approvalModesManaged.get(), on('work', 'box'))).toBe(true)

    const staleAfterDisconnect = deferred<{ managed?: boolean; value: string }>()
    const pendingStale = syncApprovalModeForOwner(() => staleAfterDisconnect.promise, on('work', 'box'))
    forgetApprovalModeForOwner(on('work', 'box'))
    staleAfterDisconnect.resolve({ value: 'manual', managed: true })
    await pendingStale

    expect(approvalModeManagedIn($approvalModesManaged.get(), on('work', 'box'))).toBe(false)
  })

  it('drops an in-flight first read when a fresh owner disconnects before caches populate', async () => {
    const owner = on('first-read', 'new-box')
    const read = deferred<{ managed: boolean; value: string }>()
    const pending = syncApprovalModeForOwner(() => read.promise, owner)

    forgetApprovalModeForOwner(owner)
    read.resolve({ value: 'manual', managed: true })
    await pending

    expect(approvalModeRead($approvalModes.get(), owner)).toBe(false)
    expect(approvalModeManagedIn($approvalModesManaged.get(), owner)).toBe(false)
  })
})
