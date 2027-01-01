import { modeIsRemoteLike } from './connection-config'
import type { ConnectionRegistry } from './connection-registry'

/** A primary backend's descriptor, or the remote it is dialling; null while there is none. */
export type RunningPrimary = { mode?: string; source?: string } | null

export interface GlobalRemoteSources {
  envUrl?: string
  registry: () => Pick<ConnectionRegistry, 'connections' | 'primary'>
  /** The connected primary only: a dial still pending may be one the user already moved away from. */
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
  /** The remote the primary is still dialling. */
  pendingRemote: () => RunningPrimary
  primaryHasRemoteOverride: () => boolean
}

/** The questions main.ts asks about a remote primary, each answered from the live state. */
export function createPrimaryRemoteChecks({
  envUrl,
  pendingRemote,
  primaryHasRemoteOverride,
  ...sources
}: PrimaryRemoteDeps) {
  const globalRemote = () => globalRemoteInUse({ ...sources, envUrl: envUrl() })

  const leftOn = (primary: RunningPrimary) => primaryLeftOnRemote(primary, primaryHasRemoteOverride)

  // "This device" needs its own backend: the primary is, or is becoming, another machine.
  const thisDeviceApart = () => globalRemote() || leftOn(sources.running()) || leftOn(pendingRemote())

  return {
    globalRemote,
    // What a dial of the primary would join or start is a remote: also one still pending after the user moved away.
    // A startHermes() failure is classified by it as remote (transient, must stay retryable) or local (latched, to
    // break install loops) BEFORE the throwing resolve/mint runs.
    primaryDialIsRemote: () => primaryHasRemoteOverride() || thisDeviceApart(),
    // The PRIMARY profile's backend is a remote/cloud host, by resolveRemoteBackend's precedence (its own override,
    // env, global). A pending dial does not count: routing, session reads and a window reload follow the saved choice.
    primaryIsRemote: () => primaryHasRemoteOverride() || globalRemote() || leftOn(sources.running()),
    thisDeviceApart
  }
}
