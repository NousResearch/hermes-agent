import { $composerDraft, setComposerDraft } from '@/store/composer'

import { startSimplifiedAgentSession } from '../chat/sidebar/simplified-new-session-model'

import type { RoutineSource } from './routine-source'
import { closeRoutineSheet } from './routines-store'

/** Leave the routine sheet for a new chat with the routine's agent, its composer started on `text`
 *  (never sent): the agent's own routine tool makes the change the sheet cannot (a script, say). */
export function openRoutineChat(source: RoutineSource, profile: string, text: string) {
  closeRoutineSheet()
  startSimplifiedAgentSession({ connectionId: source.connectionId, profile })
  seedChatDraft(text)
}

/** The starter goes in once the fresh draft has replaced the previous one, and never over words the
 *  user already typed there. */
function seedChatDraft(text: string) {
  window.setTimeout(() => {
    if (!$composerDraft.get().trim()) {
      setComposerDraft(text)
    }
  }, 300)
}
