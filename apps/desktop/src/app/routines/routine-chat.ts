import { requestComposerInsert } from '../chat/composer/focus'
import { startSimplifiedAgentSession } from '../chat/sidebar/simplified-new-session-model'

/** How long the new chat takes to replace the previous one in the main composer. */
const NEW_CHAT_SETTLE_MS = 300

/** Open a new chat with `profile` on `connectionId` and put `text` in its composer, unsent. The text
 *  goes in through the composer's own insert request once the fresh chat has replaced the previous
 *  one, so it lands in the editor (and its saved draft) and is added after anything already there. */
export function openRoutineChat(connectionId: null | string, profile: string, text: string): void {
  startSimplifiedAgentSession({ connectionId, profile })
  window.setTimeout(() => requestComposerInsert(text, { target: 'main' }), NEW_CHAT_SETTLE_MS)
}
