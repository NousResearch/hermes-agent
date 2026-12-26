import { normalizeSshConfig } from './connection-config'
import type { RegistryConnection } from './connection-registry'

const SSH_OWNERSHIP_ID_RE = /^[0-9a-f]{32}$/

/** Keep only well-formed ownership-id keys with a stored envelope. */
export function normalizeSshOwnerTokens(value: unknown): Record<string, unknown> | undefined {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return undefined
  }

  const entries = Object.entries(value).filter(([id, envelope]) => SSH_OWNERSHIP_ID_RE.test(id) && envelope != null)

  return entries.length > 0 ? Object.fromEntries(entries) : undefined
}

export function sshStoredTokens(
  entry: { agentExec?: unknown; agentToolsOnly?: unknown; ownerTokens?: unknown; token?: unknown },
  reservedId?: string
): Partial<RegistryConnection> {
  if (entry.agentExec === true && (reservedId === 'agent' || reservedId === 'user')) {
    throw new Error(`The machine id "${reservedId}" is reserved; pick another label.`)
  }
  const ownerTokens = normalizeSshOwnerTokens(entry.ownerTokens)
  return {
    ...(entry.agentExec === true ? { agentExec: true } : {}),
    ...(entry.agentToolsOnly === true ? { agentToolsOnly: true } : {}),
    ...(entry.token !== undefined ? { token: entry.token } : {}),
    ...(ownerTokens ? { ownerTokens } : {})
  }
}

export function normalizedSshTarget(route: { host?: unknown; port?: unknown; user?: unknown }): null | string {
  const ssh = normalizeSshConfig({ ...route, mode: 'ssh' })

  if (!ssh) {
    return null
  }

  const host = String(ssh.host || '')
    .trim()
    .toLowerCase()

  const user = String(ssh.user || '')
    .trim()
    .toLowerCase()

  return user ? `${user}@${host}` : host
}

export function sameSshTarget(
  before: { host?: unknown; port?: unknown; remoteHermesPath?: unknown; user?: unknown },
  after: { host?: unknown; port?: unknown; remoteHermesPath?: unknown; user?: unknown }
): boolean {
  const key = (row: { host?: unknown; port?: unknown; remoteHermesPath?: unknown; user?: unknown }) => {
    const ssh = normalizeSshConfig({
      mode: 'ssh',
      host: row.host as string | undefined,
      port: row.port as number | string | undefined,
      remoteHermesPath: row.remoteHermesPath as string | undefined,
      user: row.user as string | undefined
    })

    return ssh ? [ssh.host || '', ssh.user || '', ssh.port ?? 22, ssh.remoteHermesPath || ''].join('\0') : null
  }

  const left = key(before)
  const right = key(after)

  return left !== null && left === right
}

/**
 * Full route target for ownership/verdict validity: same discovery target plus
 * the same SSH key path. Cross-row discovery guards intentionally use
 * sameSshTarget instead, since one host can have multiple keyPath entries.
 */
export function sameSshRouteTarget(
  before: { host?: unknown; keyPath?: unknown; port?: unknown; remoteHermesPath?: unknown; user?: unknown },
  after: { host?: unknown; keyPath?: unknown; port?: unknown; remoteHermesPath?: unknown; user?: unknown }
): boolean {
  if (!sameSshTarget(before, after)) {
    return false
  }

  const keyPath = (row: { keyPath?: unknown }) => String(row.keyPath || '').trim()

  return keyPath(before) === keyPath(after)
}

export function alignedSshDriftEntry(
  registered: RegistryConnection,
  sshFields: {
    host?: unknown
    keyPath?: unknown
    port?: unknown
    remoteHermesPath?: unknown
    remoteProfile?: unknown
    user?: unknown
  }
): RegistryConnection {
  const { host: _host, user: _user, port: _port, ...identityFields } = sshFields
  const aligned: RegistryConnection = { ...registered }
  delete aligned.keyPath
  delete aligned.remoteHermesPath
  delete aligned.remoteProfile
  Object.assign(aligned, identityFields)

  // A corrected discovery path (or explicit Hermes path) invalidates a previous
  // probe verdict; the next connect/test must re-discover instead of inheriting it.
  if (
    aligned.agentToolsOnly === true &&
    ((registered.keyPath || '') !== (aligned.keyPath || '') ||
      (registered.remoteHermesPath || '') !== (aligned.remoteHermesPath || ''))
  ) {
    delete aligned.agentToolsOnly
  }

  return aligned
}
