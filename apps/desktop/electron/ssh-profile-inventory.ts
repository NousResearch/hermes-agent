/**
 * The agents of a saved ssh machine, for the union roster.
 *
 * Two reads, neither of which starts anything there: a one-off ssh session (a machine never connected
 * yet), and, once the machine is connected, its own backend over the tunnel that is already open. A
 * machine that turns out to have no Hermes is noted as one (machine-notes.ts); saved for agent tools,
 * it is then not an agent machine and has no place in the roster.
 */
import {
  connectionInstallIds,
  readSshInventory,
  sshInventoryAttemptedAt,
  sshRosterCache,
  startSshRead
} from './connection-caches'
import { normalizeSshConfig } from './connection-config'
import { type RegistryConnection, shouldRetrySshInventory } from './connection-registry'
import type { createMachineNotes } from './machine-notes'
import * as remoteLifecycle from './remote-lifecycle'
import { withRosterEnumerationDeadline } from './remote-oauth-ticket'
import { detectRemotePlatform } from './windows-remote-lifecycle'

const RETRY_MS = 60_000
/** A tools-only machine is asked again this often, in case Hermes was installed on it since. */
const NO_HERMES_RECHECK_MS = 10 * 60_000
const CONNECTED_READ_TIMEOUT_MS = 5_000

interface SshSession {
  open: () => Promise<unknown>
  close: () => Promise<unknown>
  exec: (command: string) => Promise<string>
}

export interface SshProfileInventoryDeps {
  openSession: (config: { host: string; keyPath?: string; port?: number; user?: string }) => SshSession
  /** `/api/profiles` of the machine's backend, only while it is connected; null while it is not. */
  connectedProfiles: (connectionId: string) => null | Promise<unknown>
  notes: Pick<ReturnType<typeof createMachineNotes>, 'notedHermes' | 'of'>
  announceRoster: () => void
  /** The machine became, or stopped being, tools-only: every window re-reads the saved machines. */
  announceConnection: (connectionId: string) => void
  log: (line: string) => void
}

/** Profile names in an `/api/profiles` answer. The root HERMES_HOME is an agent too; older backends
 *  list only the named profiles. */
export function profileNamesFromApi(body: any): string[] {
  const names = Array.isArray(body?.profiles)
    ? body.profiles.map(row => String(row?.name || '').trim()).filter(Boolean)
    : []

  // An isolated backend lists only its launch profile, so a missing default is deliberate.
  if (body?.isolated_profile) {
    return names
  }

  return names.includes('default') ? names : ['default', ...names]
}

export function createSshProfileInventory(deps: SshProfileInventoryDeps) {
  const connectedRetryAt = new Map<string, number>()
  const toolsOnly = (connection: RegistryConnection) => deps.notes.of(connection).agentToolsOnly === true

  async function noteHermes(connection: RegistryConnection, ssh: SshSession, isCurrent: () => boolean) {
    const present = await remoteLifecycle.probeHermesPresence(ssh)

    if (present === null || !isCurrent()) {
      return
    }

    const was = toolsOnly(connection)
    deps.notes.notedHermes(connection, present)

    // Announced on every such answer, not only a new one: `hermes machines add` may have noted it
    // first, and no window has heard of that.
    if (toolsOnly(connection)) {
      sshRosterCache.delete(connection.id)
      deps.announceConnection(connection.id)
    } else if (was) {
      deps.announceConnection(connection.id)
    }
  }

  /** Ask the machine over a session of its own, at most once per answer. */
  async function probe(connection: RegistryConnection): Promise<void> {
    const retryMs = toolsOnly(connection) ? NO_HERMES_RECHECK_MS : RETRY_MS
    const attemptedAt = sshInventoryAttemptedAt.get(connection.id)

    if (!shouldRetrySshInventory(sshRosterCache.has(connection.id), attemptedAt, Date.now(), retryMs)) {
      return
    }

    sshInventoryAttemptedAt.set(connection.id, Date.now())
    const config = normalizeSshConfig({ ...connection, mode: 'ssh' })

    if (!config) {
      return
    }

    const isCurrent = startSshRead(connection.id)
    const ssh = deps.openSession({ host: config.host, user: config.user, port: config.port, keyPath: config.keyPath })

    try {
      await ssh.open()
      const platform = await detectRemotePlatform(ssh, config.remoteHermesPath || '')

      if (platform?.os !== 'Windows') {
        await noteHermes(connection, ssh, isCurrent)
      }

      if (toolsOnly(connection)) {
        return
      }

      await readSshInventory(connection.id, {
        isCurrent,
        profiles: () => remoteLifecycle.listRemoteHermesProfiles(ssh, platform),
        installId: () => remoteLifecycle.readRemoteInstallId(ssh, platform),
        announce: deps.announceRoster
      })
    } catch (error: any) {
      deps.log(`[ssh] profile inventory failed for ${connection.id}: ${error?.message || error}`)
    } finally {
      await ssh.close().catch(() => undefined)
    }
  }

  /** Renew the known agents of a connected machine from its backend: an agent created there since shows
   *  up. No answer keeps the known ones, and is not waited for again on every roster read. */
  async function refreshConnected(connection: RegistryConnection): Promise<void> {
    if (Date.now() < (connectedRetryAt.get(connection.id) ?? 0)) {
      return
    }

    const answer = deps.connectedProfiles(connection.id)

    if (!answer) {
      return
    }

    const isCurrent = startSshRead(connection.id)

    try {
      const profiles = profileNamesFromApi(await withRosterEnumerationDeadline(answer, CONNECTED_READ_TIMEOUT_MS))
      connectedRetryAt.delete(connection.id)

      if (isCurrent() && sshRosterCache.get(connection.id)?.join('\n') !== profiles.join('\n')) {
        sshRosterCache.set(connection.id, profiles)
        deps.announceRoster()
      }
    } catch {
      connectedRetryAt.set(connection.id, Date.now() + RETRY_MS)
    }
  }

  return {
    probe,
    /** Bring what is known of the machine up to date; null when it is not an agent machine. */
    async read(connection: RegistryConnection): Promise<null | { installId?: string }> {
      if (sshRosterCache.has(connection.id)) {
        await refreshConnected(connection)
      } else {
        await probe(connection)
      }

      return toolsOnly(connection) ? null : { installId: connectionInstallIds.get(connection.id)?.id }
    }
  }
}
