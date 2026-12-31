import { modeIsRemoteLike } from './connection-config'
import type { ConnectionRegistry } from './connection-registry'

export interface GlobalRemoteSources {
  envUrl?: string
  registry: () => Pick<ConnectionRegistry, 'connections' | 'primary'>
  /** The connected primary backend's descriptor; null while none is connected. */
  running: () => { mode?: string; source?: string } | null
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
