/** What the SSH connections main holds open say about updating their machines: whether the updater
 *  would refuse one, and the remote install it would update. */

import { backendScopePrefix } from './connection-registry'
import { managedSshDrainBlocker, type RemoteUpdateTarget } from './managed-ssh-update'

interface LiveSshState {
  gateway?: unknown
  registryConnectionId?: string
  remotePlatform?: string
}

/** The refusal `managedSshDrainBlocker` would give each SSH connection, from the scopes main holds
 *  open now: no dial and no wait. A machine with no open scope has no known refusal. */
export function managedSshUpdateBlockers(
  connections: Iterable<{ id: string; kind: string }>,
  liveStates: Iterable<[unknown, LiveSshState]>
): Record<string, { reason: string; message: string }> {
  const live = [...liveStates].map(([key, state]) => ({ key: String(key), state }))
  const blockers: Record<string, { reason: string; message: string }> = {}

  for (const { id } of [...connections].filter(connection => connection.kind === 'ssh')) {
    const prefix = backendScopePrefix(id)

    const blocker = managedSshDrainBlocker(
      live
        .filter(({ key, state }) => state.registryConnectionId === id || key.startsWith(prefix))
        .map(({ key, state }) => ({
          profile: (key.startsWith(prefix) ? key.slice(prefix.length) : key) || 'default',
          state
        }))
    )

    if (blocker) {
      blockers[id] = blocker
    }
  }

  return blockers
}

export function remoteUpdateTargetFromState(state): RemoteUpdateTarget {
  if (!state?.ssh || !state?.hermesPath || !state?.hermesHome) {
    throw new Error('The managed SSH scope does not carry a complete remote runtime identity.')
  }

  if (!['Darwin', 'Linux', 'Windows'].includes(state.remotePlatform)) {
    throw new Error(`Unsupported managed SSH update platform: ${state.remotePlatform || 'unknown'}.`)
  }

  return {
    ssh: state.ssh,
    platform: state.remotePlatform,
    hermesPath: state.hermesPath,
    hermesHome: state.hermesHome,
    ...(state.pythonPath ? { pythonPath: state.pythonPath } : {})
  }
}
