import { startSimplifiedAgentSession } from '../chat/sidebar/simplified-new-session-model'

import type { RoutineSource } from './routine-source'
import { closeRoutineSheet } from './routines-store'

/** Leave the routine sheet for a new chat with the routine's agent, its composer started on `text`
 *  (never sent): the agent's own routine tool makes the change the sheet cannot (a script, say).
 *  The starter rides the new-chat request itself, so it lands in that chat's draft and no other. */
export function openRoutineChat(source: RoutineSource, profile: string, text: string) {
  closeRoutineSheet()
  startSimplifiedAgentSession({ connectionId: source.connectionId, profile }, { starter: text })
}
