import { describe, expect, it, vi } from 'vitest'

import {
  fenceManagedSshBootstrapPublication,
  ManagedConnectionUpdateGate,
  waitForManagedSshBootstrapFence
} from './managed-ssh-update'
import { createManagedBootstrapFenceError, rollbackReusedSshBootstrap } from './ssh-bootstrap-rollback'

describe('rollbackReusedSshBootstrap', () => {
  it('preserves a shared published master while canceling only the aborted reuse forward', async () => {
    const ssh = { cancelForward: vi.fn(async () => {}), close: vi.fn(async () => {}) }
    const boundaryError = new Error('superseded by newer bootstrap')

    await expect(
      rollbackReusedSshBootstrap(ssh, { localPort: 50002, remotePort: 40000 }, { ssh, localPort: 50001 }, boundaryError)
    ).rejects.toMatchObject({
      code: 'managed-update-bootstrap-fence-failed',
      unsafeManagedBootstrap: true,
      cause: boundaryError
    })

    expect(ssh.cancelForward).toHaveBeenCalledExactlyOnceWith(50002, 40000)
    expect(ssh.close).not.toHaveBeenCalled()
  })

  it('does not cancel the published forward when the active state shares the same localPort', async () => {
    const ssh = { cancelForward: vi.fn(async () => {}), close: vi.fn(async () => {}) }

    await expect(
      rollbackReusedSshBootstrap(
        ssh,
        { localPort: 50001, remotePort: 40000 },
        { ssh, localPort: 50001 },
        new Error('superseded')
      )
    ).rejects.toMatchObject({
      code: 'managed-update-bootstrap-fence-failed',
      unsafeManagedBootstrap: true
    })

    expect(ssh.cancelForward).not.toHaveBeenCalled()
    expect(ssh.close).not.toHaveBeenCalled()
  })

  it('closes a fresh non-published master after canceling its forward without touching published state', async () => {
    const freshSsh = { cancelForward: vi.fn(async () => {}), close: vi.fn(async () => {}) }
    const publishedSsh = { cancelForward: vi.fn(async () => {}), close: vi.fn(async () => {}) }

    await expect(
      rollbackReusedSshBootstrap(
        freshSsh,
        { localPort: 50002, remotePort: 40000 },
        { ssh: publishedSsh, localPort: 50001 },
        new Error('superseded')
      )
    ).rejects.toMatchObject({
      code: 'managed-update-bootstrap-fence-failed',
      unsafeManagedBootstrap: true
    })

    expect(freshSsh.cancelForward).toHaveBeenCalledExactlyOnceWith(50002, 40000)
    expect(freshSsh.close).toHaveBeenCalledOnce()
    expect(publishedSsh.cancelForward).not.toHaveBeenCalled()
    expect(publishedSsh.close).not.toHaveBeenCalled()
  })

  it('closes the transport when no published state exists yet', async () => {
    const ssh = { cancelForward: vi.fn(async () => {}), close: vi.fn(async () => {}) }

    await expect(
      rollbackReusedSshBootstrap(ssh, { localPort: 50002, remotePort: 40000 }, undefined, new Error('gate active'))
    ).rejects.toMatchObject({
      code: 'managed-update-bootstrap-fence-failed',
      unsafeManagedBootstrap: true
    })

    expect(ssh.cancelForward).toHaveBeenCalledExactlyOnceWith(50002, 40000)
    expect(ssh.close).toHaveBeenCalledOnce()
  })

  it('still surfaces the fence error when cancelForward or close throws', async () => {
    const ssh = {
      cancelForward: vi.fn(async () => {
        throw new Error('forward already closed')
      }),
      close: vi.fn(async () => {
        throw new Error('master already closed')
      })
    }
    const boundaryError = new Error('managed update active')

    await expect(
      rollbackReusedSshBootstrap(ssh, { localPort: 50002, remotePort: 40000 }, undefined, boundaryError)
    ).rejects.toMatchObject({
      code: 'managed-update-bootstrap-fence-failed',
      unsafeManagedBootstrap: true,
      cause: boundaryError
    })

    expect(ssh.cancelForward).toHaveBeenCalledOnce()
    expect(ssh.close).toHaveBeenCalledOnce()
  })

  it('integrates with managed-update publication fencing to block remote mutation while keeping the reused serve alive', async () => {
    const gate = new ManagedConnectionUpdateGate()
    gate.claim('homelab', '11111111-1111-4111-8111-111111111111')

    const ssh = { cancelForward: vi.fn(async () => {}), close: vi.fn(async () => {}) }
    const publish = vi.fn()

    const bootstrapPromise = fenceManagedSshBootstrapPublication({
      assertCanPublish: () => gate.assertCanDial('homelab', ''),
      publish,
      rollback: cause => rollbackReusedSshBootstrap(ssh, { localPort: 50002, remotePort: 40000 }, { ssh, localPort: 50001 }, cause)
    })

    await expect(
      waitForManagedSshBootstrapFence(
        [{ metadata: { registryConnectionId: 'homelab' }, promise: bootstrapPromise }],
        'homelab'
      )
    ).rejects.toMatchObject({
      code: 'managed-update-bootstrap-fence-failed',
      unsafeManagedBootstrap: true
    })

    expect(publish).not.toHaveBeenCalled()
    expect(ssh.cancelForward).toHaveBeenCalledExactlyOnceWith(50002, 40000)
    expect(ssh.close).not.toHaveBeenCalled()
  })

  it('creates fence errors with the expected code, flag, and cause', () => {
    const cause = new Error('boundary')
    const error = createManagedBootstrapFenceError('fence failed', cause)

    expect(error).toBeInstanceOf(Error)
    expect(error.message).toBe('fence failed')
    expect(error.code).toBe('managed-update-bootstrap-fence-failed')
    expect(error.unsafeManagedBootstrap).toBe(true)
    expect(error.cause).toBe(cause)
  })
})
