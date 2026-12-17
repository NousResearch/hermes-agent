/**
 * The connection a fresh install starts with, and the rule that seeds it.
 *
 * Why this exists: a Windows client that has never been configured used to open with
 * nothing but the local entry and sat on "connecting" — no address, no hint which one it
 * was trying, and (because the store file survives an uninstall) a reinstall inherited
 * whatever stale address the previous build had left behind.
 *
 * The seeded entry is an ordinary saved connection: editable, deletable, and resettable
 * ("恢复默认" re-adds exactly this row), so it never becomes a hidden fixed address.
 */

import { type ConnectionRegistry, LOCAL_CONNECTION_ID, type RegistryConnection } from './connection-registry'

/** The address the installer ships with. Kept as a constant so "恢复默认" and the seed agree.
 *  A build/delivery that targets another gateway overrides it with HERMES_BUNDLED_DEFAULT_URL
 *  instead of editing this file. */
export const BUNDLED_DEFAULT_URL =
  (process.env.HERMES_BUNDLED_DEFAULT_URL || '').trim()
export const BUNDLED_DEFAULT_LABEL = '默认网关'
export const BUNDLED_DEFAULT_ID = 'bundled-default'

export function bundledDefaultEntry(): RegistryConnection | null {
  if (!BUNDLED_DEFAULT_URL) {
    return null
  }

  return {
    id: BUNDLED_DEFAULT_ID,
    kind: 'remote',
    label: BUNDLED_DEFAULT_LABEL,
    url: BUNDLED_DEFAULT_URL,
    authMode: 'token'
  }
}

/**
 * True when the user has no saved connection of their own — only the local one. A seeded
 * row must never be added to a registry that already has a real target, and must never be
 * added twice.
 */
export function needsBundledDefault(registry: ConnectionRegistry | null | undefined): boolean {
  const connections = registry?.connections

  if (!Array.isArray(connections)) {
    return true
  }

  return !connections.some(entry => entry && entry.kind !== 'local' && entry.id !== LOCAL_CONNECTION_ID)
}

/**
 * Seed a fresh registry. When the only entry is the local one the seeded connection
 * becomes the primary too — otherwise the window would boot the local runtime and never
 * dial the address it was just given.
 */
export function withBundledDefault(registry: ConnectionRegistry): ConnectionRegistry {
  if (!needsBundledDefault(registry)) {
    return registry
  }

  const seeded = bundledDefaultEntry()

  if (!seeded) {
    return registry
  }

  // `needsBundledDefault` also returns true for a corrupt registry (connections not an array);
  // spreading whatever that was (`{}`, a string) would throw or shred it into characters.
  const existing = Array.isArray(registry.connections) ? registry.connections : []

  return {
    ...registry,
    primary: seeded.id,
    launchMode: 'primary',
    connections: [...existing, seeded]
  }
}

/** The registry a "恢复默认" reset lands on: bundled default as primary, every other row kept. */
export function resetToBundledDefault(registry: ConnectionRegistry): ConnectionRegistry {
  const seeded = bundledDefaultEntry()

  if (!seeded) {
    return registry
  }

  const connections = Array.isArray(registry.connections) ? registry.connections : []
  const live = connections.filter((entry): entry is RegistryConnection => Boolean(entry) && entry.id !== BUNDLED_DEFAULT_ID)
  // Same local test as `needsBundledDefault` (kind OR the fixed local id), so a reset can never
  // leave a "local" row that the seed check then reads as a real target.
  const isLocal = (entry: RegistryConnection) => entry.kind === 'local' || entry.id === LOCAL_CONNECTION_ID
  const local = live.filter(isLocal)
  const others = live.filter(entry => !isLocal(entry))

  return {
    ...registry,
    primary: BUNDLED_DEFAULT_ID,
    launchMode: 'primary',
    connections: [...local, seeded, ...others]
  }
}
