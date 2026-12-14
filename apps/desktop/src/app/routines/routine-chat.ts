import { $freshDraftKey, stashSessionDraft, takeSessionDraft } from '@/store/composer'

import { startSimplifiedAgentSession } from '../chat/sidebar/simplified-new-session-model'

import type { RoutineSource } from './routine-source'
import { closeRoutineSheet } from './routines-store'

/** How long the starter waits for the new chat's draft to open before it gives up. */
const SEED_WINDOW_MS = 10_000

/** Leave the routine sheet for a new chat with the routine's agent, its composer started on `text`
 *  (never sent): the agent's own routine tool makes the change the sheet cannot (a script, say). */
export function openRoutineChat(source: RoutineSource, profile: string, text: string) {
  closeRoutineSheet()
  seedNextChatDraft(text)
  startSimplifiedAgentSession({ connectionId: source.connectionId, profile })
}

/** The starter is saved as the NEW chat's own draft the moment that chat's draft key exists, before
 *  its composer opens it, so the composer loads it like any saved draft: visible, editable, unsent.
 *  It never replaces words already saved under that key, and never lands in another chat. */
function seedNextChatDraft(text: string) {
  const previous = $freshDraftKey.get()

  const stop = $freshDraftKey.listen(key => {
    if (key === previous) {
      return
    }

    stop()
    window.clearTimeout(expiry)

    if (!takeSessionDraft(key).text.trim()) {
      stashSessionDraft(key, text, [])
    }
  })

  const expiry = window.setTimeout(stop, SEED_WINDOW_MS)
}
