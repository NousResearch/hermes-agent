import { useStore } from '@nanostores/react'
import { useCallback, useState } from 'react'

import { profileScopeKey } from '@/api/client'
import type { MessagingPlatformUpdateResponse, ProfileScope } from '@/hermes'
import { $activeConnectionId } from '@/store/connections'
import { runGatewayRestart } from '@/store/system-actions'

import { restartPendingAfter } from './live-apply'

interface PendingRestart {
  /** A restart was asked for outright (a failed or unspawned restart), not per platform. */
  needed: boolean
  /** Platforms whose last save the running gateway could not apply (see restartPendingAfter). */
  platforms: ReadonlySet<string>
}

const NONE: PendingRestart = { needed: false, platforms: new Set() }

// The gateway a pending restart belongs to: an explicit (connection, profile) pin keys itself; a bare
// profile rides the window's active connection.
const ownerKey = (scope: ProfileScope, activeConnectionId: null | string) =>
  scope && typeof scope === 'object'
    ? `pin:${profileScopeKey(scope)}`
    : `${activeConnectionId ?? ''}::${profileScopeKey(scope)}`

/** A saved credential/toggle only takes effect on the next gateway start, so the page keeps a banner up
 *  until a restart actually happens (dashboard parity). Each warning stays with the gateway whose save
 *  raised it: changing "Applies to" shows that profile's own warning (if any), and "Restart now"
 *  restarts the owner the banner was raised for, never the newly picked one. The setters are bound
 *  to the scope of the render that created them, so a handler finishing after a picker change still
 *  marks the owner its save went to. */
export function usePendingRestart(scope: ProfileScope, onRestarted: () => void) {
  const key = ownerKey(scope, useStore($activeConnectionId))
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
    if (await runGatewayRestart(scope)) {
      update(() => NONE)
      onRestarted()
    }
  }, [onRestarted, scope, update])

  return {
    restartNow,
    setNeeded,
    settleAfterUpdate,
    shown: pending.needed || pending.platforms.size > 0
  }
}
