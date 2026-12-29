import { useEffect, useRef } from 'react'

import { migrateSessionDraft } from '@/store/composer'
import { migrateQueuedPrompts } from '@/store/composer-queue'
import { migrateReplyComments } from '@/store/reply-comments'
import { migrateReplyTarget } from '@/store/reply-target'
import { shouldMigrateComposerScope } from '@/store/session'
import { $sessionStates } from '@/store/session-states'
import type { SessionInfo } from '@/types/hermes'

/**
 * Move a draft, its queued prompts and a pending quote onto the durable lineage
 * key when auto-compression rotates a session's tip id.
 *
 * ONLY same-conversation rekeys (tip → root). The route-driven queue key can
 * flip to Session B a frame before the store selection leaves Session A;
 * migrating on bare inequality would re-home A's queued prompts onto B and
 * auto-drain them into the wrong chat.
 */
export function useComposerScopeMigration(
  selectedSessionId: null | string,
  queueSessionKey: null | string,
  sessions: readonly SessionInfo[],
  runtimeSessionId?: null | string
): void {
  useEffect(() => {
    if (!shouldMigrateComposerScope(selectedSessionId, queueSessionKey, sessions)) {
      return
    }

    migrateSessionDraft(selectedSessionId, queueSessionKey)
    migrateQueuedPrompts(selectedSessionId, queueSessionKey)
    migrateReplyTarget(selectedSessionId, queueSessionKey)
    migrateReplyComments(selectedSessionId, queueSessionKey)
  }, [queueSessionKey, selectedSessionId, sessions])

  // A brand-new chat's composer keys on the live runtime id until the backend
  // persists it; once that runtime reports its stored id, re-home any pending
  // quote onto the durable key (same lineage only).
  const effectiveKey = queueSessionKey ?? runtimeSessionId ?? null
  const previousKeyRef = useRef(effectiveKey)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- tracks the PREVIOUS render's scope key so a real key change can be re-homed; it is not an atom mirror
  useEffect(() => {
    const previousKey = previousKeyRef.current

    previousKeyRef.current = effectiveKey

    if (!previousKey || !effectiveKey || previousKey === effectiveKey) {
      return
    }

    if ($sessionStates.get()[previousKey]?.storedSessionId === effectiveKey) {
      migrateReplyTarget(previousKey, effectiveKey)
      migrateReplyComments(previousKey, effectiveKey)
    }
  }, [effectiveKey])
}
