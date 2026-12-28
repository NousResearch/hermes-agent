import { backendScopeKey } from '@hermes/shared'
import { atom } from 'nanostores'

import { type OwnerScope, type ResolvedOwner, resolveOwnerNow } from '@/api/client'
import type { VoiceLiveStatus } from '@/lib/voice-live'
import { activeGatewayConnectionId, activeGatewayProfileKey } from '@/store/gateway'

/**
 * Voice-live status per chat owner that names a profile (a Bot chat opened in
 * place keeps the launch profile active, #137801), keyed by
 * `voiceLiveOwnerKey`. An owner without a profile reads the ambient
 * `$voiceLiveStatus` instead. Split composers on different agents each read
 * their own entry, so no composer can see, start or write another's engines.
 */
export const $voiceLiveOwnerStatuses = atom<Readonly<Record<string, null | VoiceLiveStatus>>>({})

/** The owner's entry key, or null for the ambient (active route) status. */
export function voiceLiveOwnerKey(owner?: null | OwnerScope): null | string {
  const profile = owner?.profile?.trim()

  return profile ? backendScopeKey(owner?.connectionId?.trim() || activeGatewayConnectionId(), profile) : null
}

/** The agent an owner names right now, never ambient: missing halves are the ones an untagged
 *  request would carry now (`resolveOwnerNow`). */
function resolvedVoiceOwnerKey(owner?: null | OwnerScope): string {
  const { connectionId, profile } = resolveOwnerNow(owner ?? undefined)

  return backendScopeKey(connectionId, profile)
}

/** What a retained voice action checks when it is invoked. */
export interface VoiceActionHost {
  /** Whether the composer that made the action is still mounted. */
  mounted: () => boolean
  /** That composer's owner now. */
  owner: () => null | OwnerScope
}

/** A composer's owner pinned at one moment: as the composer named it, and the agent it resolved to. */
export interface VoiceOwnerSnapshot {
  key: string
  owner: null | OwnerScope
  /** The agent it resolved to then: a call's live sessions are opened for this one. */
  resolved: ResolvedOwner
}

/** Pin `host`'s owner now (a call's owner is pinned when the call starts). */
export function snapshotVoiceOwner(host: VoiceActionHost): VoiceOwnerSnapshot {
  const owner = host.owner()
  const resolved = resolveOwnerNow(owner ?? undefined)

  return { key: backendScopeKey(resolved.connectionId, resolved.profile), owner, resolved }
}

/**
 * A voice action that runs later — "Call again", "Use API key", sign-in, a Keys shortcut, a start
 * waiting on its agent's status or on dictation. It holds the composer's owner RESOLVED when it
 * is made (connection and profile, so an ambient or profile-only owner is pinned to the agent it
 * means), or `pinned` (a call's notices hold the owner the call started on), and runs only while
 * that composer is still mounted, still resolves to the same agent, and `eligible` (checked at
 * invocation) still holds. `act` and `eligible` receive that RESOLVED owner, never an ambient
 * descriptor that could name another agent by the time it runs.
 */
export function retainVoiceAction<A extends unknown[]>(
  host: VoiceActionHost,
  act: (owner: null | OwnerScope, ...args: A) => void,
  eligible: (owner: null | OwnerScope) => boolean = () => true,
  pinned: VoiceOwnerSnapshot = snapshotVoiceOwner(host)
): (...args: A) => void {
  return (...args: A) => {
    if (voiceOwnerPinHeld(host, pinned) && eligible(pinned.resolved)) {
      act(pinned.resolved, ...args)
    }
  }
}

/** Whether `host`'s composer is still mounted and still resolves to the agent `pin` names. */
export function voiceOwnerPinHeld(host: VoiceActionHost, pin: VoiceOwnerSnapshot): boolean {
  return host.mounted() && resolvedVoiceOwnerKey(host.owner()) === pin.key
}

/** A running call's callback: dispatches only while the composer still resolves to the call's
 *  pinned agent (`pin()`, none when no call is pinned), else returns `dropped`. */
export function whileVoiceOwnerPinned<A extends unknown[], R>(
  host: VoiceActionHost,
  pin: () => null | VoiceOwnerSnapshot,
  fn: (...args: A) => R,
  dropped: R
): (...args: A) => R {
  return (...args: A) => {
    const pinned = pin()

    return !pinned || voiceOwnerPinHeld(host, pinned) ? fn(...args) : dropped
  }
}

/** The Keys page edits the active route's profile, so a shortcut there only fits that agent
 *  (the guard Settings' live-voice access uses). */
export function voiceLiveOwnerKeysEditable(owner?: null | OwnerScope): boolean {
  const key = voiceLiveOwnerKey(owner)

  return key === null || key === backendScopeKey(activeGatewayConnectionId(), activeGatewayProfileKey())
}

// Mounted composers per owner entry: only those entries are kept and re-read.
const retained = new Map<string, { count: number; owner: OwnerScope }>()
// Bumped when an entry's last composer releases it: a read issued before that is stranded.
const releases = new Map<string, number>()

/** Whether a mounted composer shows the owner with entry `key`. */
export function voiceLiveOwnerRetained(key: string): boolean {
  return retained.has(key)
}

/** How many times entry `key` was fully released: a read must publish in the generation it began. */
export function voiceLiveOwnerGeneration(key: string): number {
  return releases.get(key) ?? 0
}

/** A composer showing `owner`'s voice controls mounted. The returned release drops the entry once
 *  no mounted composer shows that agent. */
export function retainVoiceLiveOwner(owner: OwnerScope): () => void {
  const key = voiceLiveOwnerKey(owner)

  if (!key) {
    return () => undefined
  }

  const held = retained.get(key)
  retained.set(key, { count: (held?.count ?? 0) + 1, owner: held?.owner ?? owner })
  let released = false

  return () => {
    const current = retained.get(key)

    if (released || !current) {
      return
    }

    released = true

    if (current.count > 1) {
      retained.set(key, { ...current, count: current.count - 1 })

      return
    }

    retained.delete(key)
    releases.set(key, voiceLiveOwnerGeneration(key) + 1)
    const rest = { ...$voiceLiveOwnerStatuses.get() }
    delete rest[key]
    $voiceLiveOwnerStatuses.set(rest)
  }
}

/** The owners a mounted composer shows. */
export function retainedVoiceLiveOwners(): OwnerScope[] {
  return [...retained.values()].map(entry => entry.owner)
}
