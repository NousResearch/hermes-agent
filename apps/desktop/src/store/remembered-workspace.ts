import type { HermesConnection } from '@/global'
import { connectionScopeSuffix, sshTargetKey } from '@/lib/connection-scoped'
import { persistString, storedString } from '@/lib/storage'

const WORKSPACE_CWD_KEY = 'hermes.desktop.workspace-cwd'

function workspaceCwdKey(connection: HermesConnection | null): string {
  if (connection?.mode !== 'remote') {
    const profile = connection?.profile?.trim() || 'default'

    // One desktop runs several local profiles, and one shared key let the last
    // profile's project leak into every other profile's new chats (#96834).
    // The default profile keeps the bare key — byte-identical for
    // single-profile users, the connection-scoped.ts contract.
    return profile === 'default' ? WORKSPACE_CWD_KEY : `${WORKSPACE_CWD_KEY}.profile.${encodeURIComponent(profile)}`
  }

  // A folder belongs to one agent on the SSH machine. The registry id can be
  // missing on one launch and back on the next, so the key leaves it out and
  // names the machine and the agent the connection is pinned to (#170876).
  const scope = isSshTarget(connection) ? { ...connection, connectionId: null } : connection

  return `${WORKSPACE_CWD_KEY}${connectionScopeSuffix(scope)}`
}

const isSshTarget = (connection: HermesConnection | null): connection is HermesConnection =>
  connection?.mode === 'remote' && connection.remoteKind === 'ssh' && Boolean(sshTargetKey(connection))

/** Where earlier versions saved an SSH connection's folder: under its registry id as well. */
const idScopedKey = (connection: HermesConnection | null): null | string =>
  isSshTarget(connection) && connection.connectionId?.trim()
    ? `${WORKSPACE_CWD_KEY}${connectionScopeSuffix(connection)}`
    : null

/** The folder last picked on this connection, for the first new chat after a launch. */
export function rememberedWorkspaceCwd(connection: HermesConnection | null): string {
  const earlier = idScopedKey(connection)

  return (storedString(workspaceCwdKey(connection)) ?? (earlier && storedString(earlier)))?.trim() || ''
}

export function rememberWorkspaceCwd(connection: HermesConnection | null, cwd: string): void {
  const earlier = idScopedKey(connection)

  persistString(workspaceCwdKey(connection), cwd.trim() || null)

  if (earlier) {
    persistString(earlier, null)
  }
}
