export interface SshRollbackTransport {
  cancelForward: (localPort: number, remotePort: number) => Promise<unknown>
  close: () => Promise<unknown>
}

export interface ReusedSshBootstrapResult {
  localPort?: number
  remotePort?: number
}

export interface ActiveSshBootstrapState {
  ssh?: unknown
  localPort?: number
}

export function createManagedBootstrapFenceError(
  message: string,
  cause: unknown
): Error & {
  code: 'managed-update-bootstrap-fence-failed'
  unsafeManagedBootstrap: true
  cause: unknown
} {
  return Object.assign(new Error(message), {
    code: 'managed-update-bootstrap-fence-failed' as const,
    unsafeManagedBootstrap: true as const,
    cause
  })
}

/**
 * Roll back a failed publication of a REUSED private SSH serve without
 * terminating the live remote owner. Cancels only the forward opened for this
 * aborted attempt (never an active forward on the same port) and preserves the
 * SSH master if the published connection is actively using it.
 *
 * Throws a fence error (`unsafeManagedBootstrap: true`) so a concurrent
 * managed-update fence refuses to mutate the remote install while the reused
 * serve is still running.
 */
export async function rollbackReusedSshBootstrap(
  ssh: SshRollbackTransport,
  result: ReusedSshBootstrapResult,
  currentState: ActiveSshBootstrapState | undefined,
  boundaryError: unknown
): Promise<never> {
  const sameMaster = currentState?.ssh === ssh
  const sameForward = sameMaster && currentState?.localPort === result.localPort

  if (!sameForward && result.localPort && result.remotePort) {
    try {
      await ssh.cancelForward(result.localPort, result.remotePort)
    } catch {
      // Best-effort cleanup; never turn transport failure into a remote kill.
    }
  }

  if (!sameMaster) {
    try {
      await ssh.close()
    } catch {
      // Best-effort cleanup; never turn transport failure into a remote kill.
    }
  }

  throw createManagedBootstrapFenceError(
    'Refusing to terminate a reused SSH owner after failed bootstrap publication.',
    boundaryError
  )
}
