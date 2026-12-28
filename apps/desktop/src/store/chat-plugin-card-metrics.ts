/**
 * In-chat plugin install cards (HADESK-1188): a card offered for a plugin in a session, its Install
 * pressed (from the row, Advanced, or a retry), or Not now / Skip remaining putting it away.
 *
 * Each counter counts at most once per session, so re-renders, remounts, tab switches and a retry
 * never inflate it. The latch belongs to the session, not the card: a second plugin row in the same
 * chat is the same offer. Skill-only cards are not plugin cards and never count here. Nothing but
 * the closed action code leaves the renderer: no session id, plugin name or card content.
 */

import { $apiRequestScope } from '@/api/client'

import { $desktopMetricsGate, type DesktopActionVia, desktopMetricsEnabled } from './desktop-metrics'
import { recordIaAction } from './ia-metrics'
import type { IaAction } from './ia-metrics-contract'
import { $recordsIaMetrics } from './shell-policy'

/** Sessions whose plugin card was offered, whose Install was pressed, or that put one away. */
const offeredSessions = new Set<string>()
const installClickedSessions = new Set<string>()
const declinedSessions = new Set<string>()

type ChatPluginCardEvent = 'declined' | 'install_clicked' | 'offered'

/** Count `event` once for `sessionKey`, and only while collection is on. The latch is taken after
 *  the gate is read, so an opted-out session is never spent by a later opt-in. */
function note(
  sessions: Set<string>,
  sessionKey: string,
  event: ChatPluginCardEvent,
  via: DesktopActionVia
): void {
  if (
    !sessionKey ||
    sessions.has(sessionKey) ||
    !desktopMetricsEnabled() ||
    !$recordsIaMetrics.get()
  ) {
    return
  }

  sessions.add(sessionKey)
  const action: IaAction = `ia.chat_plugin_card.${event}`
  recordIaAction(action, via)
}

/** A plugin card was drawn for this session (unsettled, with at least one plugin row). */
export function noteChatPluginCardOffered(sessionKey: string): void {
  note(offeredSessions, sessionKey, 'offered', 'state')
}

/** Install was pressed for a plugin row: the row's Install, Advanced › Install, or Try again. */
export function noteChatPluginCardInstallClicked(sessionKey: string): void {
  note(installClickedSessions, sessionKey, 'install_clicked', 'click')
}

/** Not now, or Skip remaining on a card that holds a plugin row. */
export function noteChatPluginCardDeclined(sessionKey: string): void {
  note(declinedSessions, sessionKey, 'declined', 'click')
}

/** A consent or scope change starts a new collection period: a new opt-in may count a session again. */
function clearLatches(): void {
  offeredSessions.clear()
  installClickedSessions.clear()
  declinedSessions.clear()
}

$desktopMetricsGate.listen(clearLatches)
$recordsIaMetrics.listen(clearLatches)
$apiRequestScope.listen((next, previous) => {
  if (next.connectionId !== previous.connectionId || next.profile !== previous.profile) {
    clearLatches()
  }
})

export function resetChatPluginCardMetricsForTests(): void {
  clearLatches()
}
