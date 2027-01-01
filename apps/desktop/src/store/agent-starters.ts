import { map } from 'nanostores'

import type { AgentStarter, CatalogProfile } from '@/api/profiles'

import { machineOrderKey } from './portal-agent-order'

interface HydrateOptions {
  checkedProfiles?: Iterable<string>
  sinceRevision?: number
}

interface PendingLoad {
  profiles: Set<string>
  promise: Promise<void>
}

/** Cached starter prompts per `(machineOrderKey(connectionId), profile)`. An explicit `[]` records
 *  that the machine was checked and this profile has no starters (or was recalled), so empty chats
 *  do not re-fetch on subsequent mounts. */
export const $agentStarters = map<Record<string, readonly AgentStarter[]>>({})

const inFlight = new Map<string, PendingLoad>()
const profileRevisions = new Map<string, number>()
let writeRevision = 0

export function agentStartersKey(connectionId: null | string | undefined, profile: string): string {
  return JSON.stringify([machineOrderKey(connectionId), profile])
}

export function startersWriteRevision(): number {
  return writeRevision
}

function keyMatchesMachine(key: string, machine: string): boolean {
  try {
    const parsed: unknown = JSON.parse(key)
    return Array.isArray(parsed) && parsed[0] === machine
  } catch {
    return false
  }
}

function normalizeStarters(starters: readonly AgentStarter[] | undefined): readonly AgentStarter[] {
  if (!Array.isArray(starters)) {
    return []
  }
  const clean: AgentStarter[] = []
  for (const item of starters) {
    const label = typeof item?.label === 'string' ? item.label.trim() : ''
    const prompt = typeof item?.prompt === 'string' ? item.prompt.trim() : ''
    if (label && prompt) {
      clean.push({ label, prompt })
    }
  }
  return clean
}

function sameStarters(a: readonly AgentStarter[] | undefined, b: readonly AgentStarter[] | undefined): boolean {
  if (a === b) {
    return true
  }
  if (!a || !b || a.length !== b.length) {
    return false
  }
  return a.every((item, index) => item.label === b[index]?.label && item.prompt === b[index]?.prompt)
}

function sameMap(
  a: Readonly<Record<string, readonly AgentStarter[]>>,
  b: Readonly<Record<string, readonly AgentStarter[]>>
): boolean {
  const keys = Object.keys(a)
  if (keys.length !== Object.keys(b).length) {
    return false
  }
  return keys.every(key => Object.hasOwn(b, key) && sameStarters(a[key], b[key]))
}

function isProtected(key: string, sinceRevision: number | undefined): boolean {
  return sinceRevision !== undefined && (profileRevisions.get(key) ?? 0) > sinceRevision
}

export function setAgentStarters(
  connectionId: null | string | undefined,
  profile: string,
  starters: readonly AgentStarter[] | undefined
): void {
  if (!profile || profile === 'default') {
    return
  }
  const key = agentStartersKey(connectionId, profile)
  const clean = normalizeStarters(starters)
  writeRevision += 1
  profileRevisions.set(key, writeRevision)
  if (!sameStarters($agentStarters.get()[key], clean)) {
    $agentStarters.setKey(key, clean)
  }
}

export function clearAgentStarters(connectionId: null | string | undefined, profile: string): void {
  if (!profile) {
    return
  }
  const key = agentStartersKey(connectionId, profile)
  writeRevision += 1
  profileRevisions.set(key, writeRevision)
  const current = $agentStarters.get()
  if (Object.hasOwn(current, key)) {
    const { [key]: _dropped, ...rest } = current
    $agentStarters.set(rest)
  }
}

export function moveAgentStarters(
  connectionId: null | string | undefined,
  fromProfile: string,
  toProfile: string
): void {
  if (!fromProfile || !toProfile || fromProfile === toProfile) {
    return
  }
  const fromKey = agentStartersKey(connectionId, fromProfile)
  const toKey = agentStartersKey(connectionId, toProfile)
  writeRevision += 1
  profileRevisions.set(fromKey, writeRevision)
  profileRevisions.set(toKey, writeRevision)
  const current = $agentStarters.get()
  if (!Object.hasOwn(current, fromKey)) {
    return
  }
  const { [fromKey]: moved, ...rest } = current
  if (toProfile !== 'default') {
    rest[toKey] = moved
  }
  $agentStarters.set(rest)
}

export function hydrateAgentStarters(
  connectionId: null | string | undefined,
  installed: readonly CatalogProfile[] | undefined,
  options: HydrateOptions = {}
): void {
  const { checkedProfiles, sinceRevision } = options
  const machine = machineOrderKey(connectionId)
  const current = $agentStarters.get()
  const next: Record<string, readonly AgentStarter[]> = {}
  const seen = new Set<string>()

  for (const [key, value] of Object.entries(current)) {
    if (!keyMatchesMachine(key, machine) || isProtected(key, sinceRevision)) {
      next[key] = value
    }
  }

  for (const row of installed ?? []) {
    if (!row?.name || row.name === 'default') {
      continue
    }
    seen.add(row.name)
    const key = agentStartersKey(connectionId, row.name)
    if (!isProtected(key, sinceRevision)) {
      next[key] = row.recalled ? [] : normalizeStarters(row.starters)
    }
  }

  for (const profile of checkedProfiles ?? []) {
    if (!profile || profile === 'default' || seen.has(profile)) {
      continue
    }
    const key = agentStartersKey(connectionId, profile)
    if (!isProtected(key, sinceRevision) && !Object.hasOwn(next, key)) {
      next[key] = []
    }
  }

  if (!sameMap(current, next)) {
    $agentStarters.set(next)
  }
}

export function ensureAgentStarters(
  connectionId: null | string | undefined,
  profile: string,
  load: () => Promise<{ installed?: readonly CatalogProfile[] }>
): void {
  if (!profile || profile === 'default') {
    return
  }
  const key = agentStartersKey(connectionId, profile)
  if (Object.hasOwn($agentStarters.get(), key)) {
    return
  }
  const machine = machineOrderKey(connectionId)
  const existing = inFlight.get(machine)
  if (existing) {
    existing.profiles.add(profile)
    return
  }
  const sinceRevision = writeRevision
  const profiles = new Set([profile])
  const pending: PendingLoad = {
    profiles,
    promise: Promise.resolve()
  }
  pending.promise = load()
    .then(response => {
      hydrateAgentStarters(connectionId, response?.installed, { checkedProfiles: profiles, sinceRevision })
    })
    .catch(() => {
      // Leave uncached on transient failure so a later mount or reconnect can retry.
    })
    .finally(() => {
      if (inFlight.get(machine) === pending) {
        inFlight.delete(machine)
      }
    })
  inFlight.set(machine, pending)
}

export function resetAgentStarters(): void {
  inFlight.clear()
  profileRevisions.clear()
  writeRevision = 0
  $agentStarters.set({})
}
