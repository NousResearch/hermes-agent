import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import type { DesktopRegistryConnection } from '@/global'
import { type ConnectionScopeDescriptor, connectionScopeSuffix } from '@/lib/connection-scoped'
import { readKey, writeKey } from '@/lib/storage'

import { $connectionsRegistry } from './connection-registry-state'
import { normalizeProfileKey } from './profile'
import { $connection } from './session'

const KEY_PREFIX = 'hermes-desktop-resume-last-session-v1:'

function storageKey(profile: string, connection?: ConnectionScopeDescriptor | null): string {
  return `${KEY_PREFIX}${normalizeProfileKey(profile)}${connectionScopeSuffix(connection, false)}`
}

function descriptorForRegistryEntry(entry: DesktopRegistryConnection): ConnectionScopeDescriptor | null {
  if (entry.kind === 'local') {
    return { connectionId: entry.id, mode: 'local' }
  }

  if (entry.kind === 'ssh') {
    const host = entry.host?.trim()

    if (!host) {
      return null
    }

    const user = entry.user?.trim()

    return {
      connectionId: entry.id,
      mode: 'remote',
      remoteHost: user ? `${user}@${host}` : host,
      remoteKind: 'ssh',
      ssh: { port: entry.port }
    }
  }

  const baseUrl = entry.url?.trim().replace(/\/+$/, '')

  if (!baseUrl) {
    return null
  }

  return {
    baseUrl,
    connectionId: entry.id,
    mode: 'remote',
    remoteKind: entry.kind === 'cloud' ? 'cloud' : 'url'
  }
}

/** What this agent's record last said, for a launch that has yet to reach it; `undefined` when it never has. */
export function savedResumeLastSession(
  profile: string,
  connection?: ConnectionScopeDescriptor | null
): boolean | undefined {
  const saved = readKey(storageKey(profile, connection))

  return saved === null ? undefined : saved === '1'
}

export function writeResumeLastSession(
  profile: string,
  resume: boolean,
  connection: ConnectionScopeDescriptor
): void {
  writeKey(storageKey(profile, connection), resume ? '1' : '0')
}

/** Rename counterpart (local connection only, like the tiles it joins). Replaces any stale entry
 *  left behind by an earlier deleted profile of the same destination name. */
export function migrateResumeLastSessionForProfile(from: string, to: string): void {
  const source = normalizeProfileKey(from)
  const destination = normalizeProfileKey(to)

  if (source === destination) {
    return
  }

  writeKey(storageKey(destination), readKey(storageKey(source)))
  writeKey(storageKey(source), null)
}

/** Drop a deleted profile's cached preference for the connection it belonged to. Fails closed when
 *  an explicit remote connection id cannot be resolved, so local and other remotes stay intact. */
export function dropResumeLastSessionForProfile(profile: string, connectionId?: string): void {
  const name = normalizeProfileKey(profile)

  if (connectionId === undefined) {
    const active = $connection.get()
    writeKey(storageKey(name, active?.mode === 'remote' ? active : null), null)

    return
  }

  const owner = connectionId.trim()

  if (!owner || owner === LOCAL_CONNECTION_ID) {
    writeKey(storageKey(name), null)

    return
  }

  const active = $connection.get()

  if (active?.connectionId?.trim() === owner) {
    writeKey(storageKey(name, active), null)

    return
  }

  const entry = $connectionsRegistry.get()?.connections.find(item => item.id === owner)
  const descriptor = entry ? descriptorForRegistryEntry(entry) : null

  if (!descriptor) {
    return
  }

  writeKey(storageKey(name, descriptor), null)
}
