import { $composerDraft, setComposerDraft } from '@/store/composer'

import { startSimplifiedAgentSession } from '../chat/sidebar/simplified-new-session-model'

/** Open a new chat with `profile` on `connectionId` and start its composer on `text`, unsent. The
 *  draft lands once the fresh chat has replaced the previous one, and never over words the user
 *  already typed there. */
export function openRoutineChat(connectionId: null | string, profile: string, text: string): void {
  startSimplifiedAgentSession({ connectionId, profile })
  window.setTimeout(() => {
    if (!$composerDraft.get().trim()) {
      setComposerDraft(text)
    }
  }, 300)
}
