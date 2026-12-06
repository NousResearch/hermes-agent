import { useStore } from '@nanostores/react'
import { useCallback, useState } from 'react'

import type { MessagingPlatformUpdateResponse, ProfileScope } from '@/hermes'
import { $activeConnectionId } from '@/store/connections'
import { normalizeProfileKey } from '@/store/profile'
import { runGatewayRestart } from '@/store/system-actions'

import { restartPendingAfter } from './live-apply'

interface PendingRestart {
  /** A restart was asked for outright (a failed or unspawned restart), not per platform. */
  needed: boolean
  /** Platforms whose last save the running gateway could not apply (see restartPendingAfter). */
  platforms: ReadonlySet<string>
}

const NONE: PendingRestart = { needed: false, platforms: new Set() }

const ownerKey = (connectionId: string, profile: null | string | undefined) =>
  `${connectionId}::${normalizeProfileKey(profile)}`

// The gateway a pending restart belongs to, as a concrete (connection, profile). A pin without a
// connection, a bare profile and an explicit pin to the same machine are one owner, so returning to an
// agent by another route finds its warning.
function ownerOf(scope: ProfileScope, activeConnectionId: null | string) {
  const pinned = scope && typeof scope === 'object' ? scope : null
  const connectionId = pinned?.connectionId || activeConnectionId || 'local'
  const profile = pinned ? pinned.profile : (scope as null | string | undefined)

  return { connectionId, key: ownerKey(connectionId, profile) }
}

/** A saved credential/toggle only takes effect on the next gateway start, so the page keeps a banner up
 *  until a restart actually happens (dashboard parity). Each warning stays with the gateway whose save
 *  raised it: changing "Applies to" shows that profile's own warning (if any), and "Restart now"
 *  restarts the owner the banner was raised for, never the newly picked one. The setters are bound
 *  to the scope of the render that created them, so a handler finishing after a picker change still
 *  marks the owner its save went to. A completed shared-gateway restart clears the warning of every
 *  profile it served on that machine. */
export function usePendingRestart(scope: ProfileScope, onRestarted: () => void) {
  const { connectionId, key } = ownerOf(scope, useStore($activeConnectionId))
  const [byOwner, setByOwner] = useState<Readonly<Record<string, PendingRestart>>>({})
  const pending = byOwner[key] ?? NONE

  const update = useCallback(
    (change: (current: PendingRestart) => PendingRestart) =>
      setByOwner(current => ({ ...current, [key]: change(current[key] ?? NONE) })),
    [key]
  )

  const setNeeded = useCallback((needed: boolean) => update(current => ({ ...current, needed })), [update])

  const settleAfterUpdate = useCallback(
    (platformId: string, result: MessagingPlatformUpdateResponse) =>
      update(current => ({ ...current, platforms: restartPendingAfter(current.platforms, platformId, result) })),
    [update]
  )

  // runGatewayRestart never rejects: it toasts the failure and settles the statusbar indicator; the
  // banner stays if the restart did not complete.
  const restartNow = useCallback(async () => {
    const cleared = new Set([key])

    const ok = await runGatewayRestart(scope, {
      onSharedRestart: profiles => profiles.forEach(profile => cleared.add(ownerKey(connectionId, profile)))
    })

    if (ok) {
      setByOwner(current => Object.fromEntries(Object.entries(current).filter(([owner]) => !cleared.has(owner))))
      onRestarted()
    }
  }, [connectionId, key, onRestarted, scope])

  return {
    restartNow,
    setNeeded,
    settleAfterUpdate,
    shown: pending.needed || pending.platforms.size > 0
  }
}
