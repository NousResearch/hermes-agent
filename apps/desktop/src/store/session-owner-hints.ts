/**
 * PERSISTED SESSION OWNER HINTS + ROW-LINEAGE ALIASING — the exact
 * (connectionId, profile[, targetProfile]) route a session was created,
 * resumed or opened on, keyed by stored id and persisted, plus every id one
 * compression lineage reports for it. Extracted from `store/session.ts` as the
 * topic module: the hint map, its bounded LRU, persistence and the lineage
 * alias index live here privately; `store/session.ts` re-exports the public
 * surface.
 */
import { atom } from 'nanostores'

import { readJson, writeJson } from '@/lib/storage'
import type { SessionInfo } from '@/types/hermes'

import type { SessionOwnerRoute } from './session-request-router'

// Alias lookup, memoized per sessions-list reference. `lineageAliases` runs
// per cached session state per status projection per message delta — an
// O(sessions) scan there multiplies out to states × sessions × ~30Hz per busy
// session, which is what made a populated recents list drag every stream. The
// list is replaced wholesale (never mutated), so its reference is the cache key.
type LineageRow = Pick<SessionInfo, '_lineage_ids' | '_lineage_root_id' | 'id'>
const lineageIndexBySessions = new WeakMap<readonly LineageRow[], Map<string, string[]>>()

function lineageIndex(sessions: readonly LineageRow[]): Map<string, string[]> {
  const cached = lineageIndexBySessions.get(sessions)

  if (cached) {
    return cached
  }

  const index = new Map<string, string[]>()

  const add = (key: string, value: string) => {
    const bucket = index.get(key)

    if (!bucket) {
      index.set(key, [value])
    } else if (!bucket.includes(value)) {
      bucket.push(value)
    }
  }

  for (const session of sessions) {
    add(session.id, session.id)

    if (session._lineage_root_id) {
      add(session.id, session._lineage_root_id)
      add(session._lineage_root_id, session.id)
      add(session._lineage_root_id, session._lineage_root_id)
    }

    // Chains three+ segments deep: the projected row carries every id the
    // conversation has answered to, so a surface keyed to a MIDDLE segment
    // (it was the tip when the surface opened) still aliases to the rest.
    // Without this, only tip↔root connect and such a surface reads as a
    // different conversation — one chat open twice after a compaction.
    const ids = session._lineage_ids

    if (ids && ids.length > 1) {
      for (const a of ids) {
        for (const b of ids) {
          add(a, b)
        }
      }
    }
  }

  lineageIndexBySessions.set(sessions, index)

  return index
}

/** Every id one conversation answers to: the id we were handed, plus the live
 *  id and lineage root of each session it resolves to.
 *
 *  Status sets are published under a session's CURRENT stored id, but a sidebar
 *  row, a persisted tile, and the route can each hold a different tip of the
 *  same lineage after a compression. Publishing every alias lets those surfaces
 *  keep using a plain membership test instead of each re-deriving lineage —
 *  and getting it wrong, which reads as a running session going idle mid-turn. */
export function lineageAliases(storedId: string, sessions: readonly LineageRow[]): string[] {
  // Every key is in its own bucket by construction, so the bucket IS the
  // alias set. Copied so no caller can mutate the shared index.
  return lineageIndex(sessions).get(storedId)?.slice() ?? [storedId]
}

export function migrateSessionOwnerHintsForProfile(oldProfile: string, newProfile: string): void {
  const from = oldProfile.trim() || 'default'
  const to = newProfile.trim() || 'default'
  let changed = false

  for (const [key, entry] of [...sessionOwnerHints]) {
    const { route } = entry

    // Local-connection hints only, like every other rename family: a same-named
    // profile on another connection was not renamed.
    if (route.connectionId !== 'local' || (route.profile !== from && route.targetProfile !== from)) {
      continue
    }

    sessionOwnerHints.delete(key)
    rememberSessionOwnerHint(entry.id, {
      ...route,
      profile: route.profile === from ? to : route.profile,
      ...(route.targetProfile === from ? { targetProfile: to } : {})
    })
    changed = true
  }

  if (changed) {
    persistSessionOwnerHints()
  }
}

// ── Exact session owner hints ───────────────────────────────────────────────
// The (connectionId, profile[, targetProfile, mode]) route a session was
// created / resumed / opened on, keyed by stored id. Bounded LRU and
// PERSISTED (best-effort, same origin storage as the tiles): the runtime a
// routed create minted lives on one concrete socket, and after the sidebar
// refresh replaced the optimistic row, or after a relaunch, this record is
// how the exact owner is reconstructed for that session's next RPC instead of
// degrading to a bare profile name that dials a different socket. Connection
// ids are stable registry identities (`local`, registry uuids), so a hint
// stays valid across restarts; forgetSessionOwnerHintsForConnection drops
// them when a connection is removed from the registry.
const SESSION_OWNER_HINT_LIMIT = 256
const SESSION_OWNER_HINTS_KEY = 'hermes.desktop.sessionOwnerHints.v1'
const sessionOwnerHints = new Map<string, { id: string; route: SessionOwnerRoute }>()
export const $sessionOwnerHintsVersion = atom(0)

function sessionOwnerHintKey(sessionId: string, route: Pick<SessionOwnerRoute, 'connectionId' | 'profile'>): string {
  return JSON.stringify([route.connectionId.trim(), route.profile.trim() || 'default', sessionId])
}

function normalizeOwnerRoute(route: SessionOwnerRoute): SessionOwnerRoute {
  return {
    ...route,
    connectionId: route.connectionId.trim(),
    profile: route.profile.trim() || 'default',
    ...(route.targetProfile ? { targetProfile: route.targetProfile.trim() || 'default' } : {})
  }
}

function persistSessionOwnerHints(): void {
  writeJson(
    SESSION_OWNER_HINTS_KEY,
    sessionOwnerHints.size === 0 ? null : [...sessionOwnerHints.values()].map(entry => [entry.id, entry.route])
  )
  $sessionOwnerHintsVersion.set($sessionOwnerHintsVersion.get() + 1)
}

function rememberSessionOwnerHint(sessionId: string, route: SessionOwnerRoute): boolean {
  const id = sessionId.trim()
  const normalized = normalizeOwnerRoute(route)

  if (!id || !normalized.connectionId) {
    return false
  }

  const key = sessionOwnerHintKey(id, normalized)
  sessionOwnerHints.delete(key)
  sessionOwnerHints.set(key, { id, route: normalized })

  while (sessionOwnerHints.size > SESSION_OWNER_HINT_LIMIT) {
    const oldest = sessionOwnerHints.keys().next().value

    if (oldest === undefined) {
      break
    }

    sessionOwnerHints.delete(oldest)
  }

  return true
}

/** Load persisted hints (oldest first, so LRU order survives). Malformed or
 *  foreign-shaped entries are skipped; nothing here can throw. */
export function hydrateSessionOwnerHints(): void {
  const raw = readJson<unknown>(SESSION_OWNER_HINTS_KEY)

  if (!Array.isArray(raw)) {
    return
  }

  for (const entry of raw) {
    if (!Array.isArray(entry) || entry.length !== 2) {
      continue
    }

    const [id, route] = entry as [unknown, unknown]

    if (
      typeof id !== 'string' ||
      !route ||
      typeof route !== 'object' ||
      typeof (route as SessionOwnerRoute).connectionId !== 'string' ||
      typeof (route as SessionOwnerRoute).profile !== 'string'
    ) {
      continue
    }

    const candidate = route as SessionOwnerRoute

    rememberSessionOwnerHint(id, {
      connectionId: candidate.connectionId,
      profile: candidate.profile,
      ...(typeof candidate.targetProfile === 'string' ? { targetProfile: candidate.targetProfile } : {}),
      ...(candidate.mode === 'local' || candidate.mode === 'remote' ? { mode: candidate.mode } : {})
    })
  }
}

hydrateSessionOwnerHints()

export function setSessionOwnerHint(sessionId: string, route: SessionOwnerRoute): void {
  if (rememberSessionOwnerHint(sessionId, route)) {
    persistSessionOwnerHints()
  }
}

/** Drop every hint naming `connectionId` — the registry no longer has it, so
 *  nothing can dial that route again (fail-closed would otherwise pin those
 *  sessions to a dead source forever). */
export function forgetSessionOwnerHintsForConnection(connectionId: string): void {
  const id = connectionId.trim()

  if (!id) {
    return
  }

  let changed = false

  for (const [key, entry] of [...sessionOwnerHints]) {
    if (entry.route.connectionId === id) {
      sessionOwnerHints.delete(key)
      changed = true
    }
  }

  if (changed) {
    persistSessionOwnerHints()
  }
}

/** Drop every persisted route for one session. Untagged rows are owned by the
 *  ambient backend that returned them, so a stale explicit hint must not force a
 *  later resume onto a different connection. */
export function forgetSessionOwnerHintsForSession(sessionId: string): void {
  const id = sessionId.trim()

  if (!id) {
    return
  }

  let changed = false

  for (const [key, entry] of [...sessionOwnerHints]) {
    if (entry.id === id) {
      sessionOwnerHints.delete(key)
      changed = true
    }
  }

  if (changed) {
    persistSessionOwnerHints()
  }
}

/** @internal Tests: forget every in-memory hint (storage untouched unless asked). */
export function _resetSessionOwnerHintsForTests({ storage = false }: { storage?: boolean } = {}): void {
  sessionOwnerHints.clear()

  if (storage) {
    writeJson(SESSION_OWNER_HINTS_KEY, null)
  }

  $sessionOwnerHintsVersion.set($sessionOwnerHintsVersion.get() + 1)
}

export function getSessionOwnerHints(sessionId: string): SessionOwnerRoute[] {
  const id = sessionId.trim()

  return [...sessionOwnerHints.values()].filter(entry => entry.id === id).map(entry => ({ ...entry.route }))
}

export function getSessionOwnerHint(
  sessionId: string,
  scope?: Pick<SessionOwnerRoute, 'connectionId' | 'profile'>
): SessionOwnerRoute | undefined {
  const id = sessionId.trim()

  if (scope) {
    const entry = sessionOwnerHints.get(sessionOwnerHintKey(id, scope))

    return entry ? { ...entry.route } : undefined
  }

  const matches = [...sessionOwnerHints.values()].filter(entry => entry.id === id)

  return matches.length === 1 ? { ...matches[0].route } : undefined
}

function sessionOwnerRouteIdentity(route: Pick<SessionOwnerRoute, 'connectionId' | 'profile' | 'targetProfile'>): string {
  const profile = (route.profile ?? '').trim() || 'default'
  const targetProfile = route.targetProfile ? (route.targetProfile ?? '').trim() || 'default' : ''

  return JSON.stringify([route.connectionId.trim(), profile, targetProfile])
}

/** Exact persisted hints for a session id or any alias its trusted row lineage
 *  reports. Identical routes recorded under multiple aliases collapse to one;
 *  distinct routes remain multiple so callers fail closed on a true conflict.
 *  `sessions` is the caller's owner-lookup row set (recents, cron, messaging,
 *  and hidden/unlisted rows) — no lineage is inferred without a host row. */
export function getSessionOwnerHintsForLineage(sessionId: string, sessions: readonly LineageRow[]): SessionOwnerRoute[] {
  const id = sessionId.trim()

  if (!id) {
    return []
  }

  const routes = new Map<string, SessionOwnerRoute>()

  for (const alias of new Set([id, ...lineageAliases(id, sessions)])) {
    for (const route of getSessionOwnerHints(alias)) {
      const normalized = normalizeOwnerRoute(route)
      const key = sessionOwnerRouteIdentity(normalized)

      if (!routes.has(key)) {
        routes.set(key, normalized)
      }
    }
  }

  return [...routes.values()]
}

/** Unique persisted route across the trusted lineage, or undefined when none
 *  is recorded or aliases disagree. */
export function getSessionOwnerHintForLineage(
  sessionId: string,
  sessions: readonly LineageRow[]
): SessionOwnerRoute | undefined {
  const hints = getSessionOwnerHintsForLineage(sessionId, sessions)

  return hints.length === 1 ? hints[0] : undefined
}
