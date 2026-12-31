import { modeIsRemoteLike } from './connection-config'
import type { ConnectionRegistry } from './connection-registry'

/** The connected primary backend, or the remote it is still dialling; null while there is neither. */
export type RunningPrimary = { mode?: string; source?: string } | null

export interface GlobalRemoteSources {
  envUrl?: string
  registry: () => Pick<ConnectionRegistry, 'connections' | 'primary'>
  running: () => RunningPrimary
  savedMode: () => unknown
}

/**
 * True when ONE remote host serves every profile: the env override, Settings → "All profiles" → Remote/Cloud/SSH,
 * or a remote registry primary (#91564/#90316; the v1 mode still says 'local' for it). Per-profile overrides are
 * a different thing.
 *
 * The connected primary counts before the saved choice. "Make primary" and removing a machine only rewrite the
 * saved files; the app keeps its remote primary until it reconnects. Judged by the files alone, "This device" would
 * be handed to that remote: its agents and chats listed here, and requests meant for this computer sent there.
 */
export function globalRemoteInUse({ envUrl, registry, running, savedMode }: GlobalRemoteSources): boolean {
  if (envUrl) {
    return true
  }

  const primary = running()

  if (primary?.mode === 'remote' && primary.source !== 'profile') {
    return true
  }

  const mode = savedMode()

  if (modeIsRemoteLike(mode) || mode === 'ssh') {
    return true
  }

  try {
    const { connections, primary: primaryId } = registry()
    const kind = connections.find(connection => connection.id === primaryId)?.kind

    return kind === 'remote' || kind === 'cloud' || kind === 'ssh'
  } catch {
    return false
  }
}

/**
 * True while the primary is on a remote and "This device" must not share it. Unlike globalRemoteInUse this counts a
 * remote of the primary's own agent once that choice is removed ("Save for next restart" leaves it connected). While
 * the choice stands, "This device" follows it on purpose (#90477, #88296).
 */
function primaryLeftOnRemote(primary: RunningPrimary, primaryHasRemoteOverride: () => boolean): boolean {
  return primary?.mode === 'remote' && !(primary.source === 'profile' && primaryHasRemoteOverride())
}

interface PrimaryRemoteDeps extends Omit<GlobalRemoteSources, 'envUrl'> {
  envUrl: () => string | undefined
  primaryHasRemoteOverride: () => boolean
}

/** The questions main.ts asks about a remote primary, each answered from the live state. */
export function createPrimaryRemoteChecks({ envUrl, primaryHasRemoteOverride, ...sources }: PrimaryRemoteDeps) {
  const globalRemote = () => globalRemoteInUse({ ...sources, envUrl: envUrl() })

  // "This device" needs its own backend: the primary is, or is becoming, another machine.
  const thisDeviceApart = () => globalRemote() || primaryLeftOnRemote(sources.running(), primaryHasRemoteOverride)

  return {
    globalRemote,
    // The PRIMARY profile's backend resolves to a remote/cloud host, by resolveRemoteBackend's precedence (its own
    // override, env, global), so a startHermes() failure is classified as remote (transient, must stay retryable)
    // or local (latched, to break install loops) BEFORE the throwing resolve/mint runs.
    primaryIsRemote: () => primaryHasRemoteOverride() || thisDeviceApart(),
    thisDeviceApart
  }
}
