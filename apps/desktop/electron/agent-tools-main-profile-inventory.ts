/**
 * SSH profile inventory probing for the Electron main process.
 *
 * A reachable POSIX host with no Hermes executable is an agent-tools target,
 * not a backend: the probe annotates the registry row so every agent surface
 * and background dial leaves it alone. A successful inventory clears a stale
 * annotation; an explicit remoteHermesPath keeps a configuration error visible
 * instead of hiding the machine.
 */

import { connectionInstallIds, sshInventoryAttemptedAt, sshRosterCache } from './connection-caches'
import { normalizeSshConfig } from './connection-config'
import { shouldRetrySshInventory } from './connection-registry'
import type { DesktopSshBudgets } from './desktop-ssh-budgets'
import * as remoteLifecycle from './remote-lifecycle'
import { createSshProbeConnection } from './ssh-connection'
import { detectRemotePlatform } from './windows-remote-lifecycle'

export interface SshProfileInventoryProbeDeps {
  desktopSshBinary: () => string
  getSshBudgets: () => DesktopSshBudgets
  setConnectionAgentToolsOnly: (connectionId: string, value: boolean, expected?: any) => Promise<boolean>
  sshRememberLog: (chunk: string) => void
}

const SSH_INVENTORY_RETRY_MS = 60_000

export function createSshProfileInventoryProbe(deps: SshProfileInventoryProbeDeps) {
  return async function probeSshProfileInventory(connection: any) {
    if (
      !shouldRetrySshInventory(
        sshRosterCache.has(connection.id),
        sshInventoryAttemptedAt.get(connection.id),
        Date.now(),
        SSH_INVENTORY_RETRY_MS
      )
    ) {
      return
    }

    sshInventoryAttemptedAt.set(connection.id, Date.now())

    const sshConfig = normalizeSshConfig({
      mode: 'ssh',
      host: connection.host,
      user: connection.user,
      port: connection.port,
      keyPath: connection.keyPath,
      remoteHermesPath: connection.remoteHermesPath
    })

    if (!sshConfig) {
      return
    }

    const ssh = createSshProbeConnection(
      { host: sshConfig.host, user: sshConfig.user, port: sshConfig.port, keyPath: sshConfig.keyPath },
      {
        rememberLog: deps.sshRememberLog,
        sshBinary: deps.desktopSshBinary(),
        ...deps.getSshBudgets()
      }
    )

    try {
      await ssh.open()
      const platform = await detectRemotePlatform(ssh, sshConfig.remoteHermesPath || '')

      // A reachable POSIX host with no Hermes executable is an agent-tools target, not
      // a backend: annotate it so every agent surface and background dial leaves it alone.
      // An explicit remoteHermesPath is not treated as evidence of absence (a wrong path
      // must stay a configuration error, not silently hide the machine).
      if (platform?.os !== 'Windows' && !sshConfig.remoteHermesPath) {
        try {
          await remoteLifecycle.locateHermes(ssh, '')
        } catch (error: any) {
          if (error?.kind === 'hermes-not-found') {
            if (!(await deps.setConnectionAgentToolsOnly(connection.id, true, connection))) {
              return 'stale'
            }
            sshRosterCache.delete(connection.id)
            connectionInstallIds.delete(connection.id)

            return 'tool-only'
          }

          throw error
        }
      }

      const profiles = await remoteLifecycle.listRemoteHermesProfiles(ssh, platform)

      // Clearing the verdict requires a successful inventory: Windows or an
      // explicit remoteHermesPath skips locateHermes, so do not drop the
      // annotation merely because that discovery was skipped.
      if (connection.agentToolsOnly === true) {
        if (!(await deps.setConnectionAgentToolsOnly(connection.id, false, connection))) {
          return 'stale'
        }
      }

      if (profiles.length > 0) {
        sshRosterCache.set(connection.id, profiles)
      }

      // Backend identity, on the session we already have open: without it an ssh connection has no
      // install id at all, so two addresses for one machine never collapse into one roster row
      // (#88828 wired this for remote/local only, through /api/status).
      connectionInstallIds.set(connection.id, {
        id: await remoteLifecycle.readRemoteInstallId(ssh, platform),
        ts: Date.now()
      })
    } catch (error: any) {
      deps.sshRememberLog(`[ssh] profile inventory failed for ${connection.id}: ${error?.message || error}`)
    } finally {
      try {
        await ssh.close()
      } catch {
        void 0
      }
    }
  }
}
