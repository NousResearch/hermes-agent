import { ownerLookupSessionRows, sessionMatchesStoredId } from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { $botChatScopes, $botChatSessionIds, $sessionTiles } from '@/store/session-states'

// Mirrors CANONICAL_CHAT_TITLE in `@/plugins/hermes-bots/canonical-chat` (and
// the literal in `history-data.ts`). Imported deliberately as a local constant,
// not a symbol: contrib must not grow an app→plugins edge.
const CANONICAL_CHAT_TITLE = 'Bot Chat'

export type ArchiveHotkeyResolution =
  | { kind: 'noop'; reason: 'canonical-bot-chat' | 'no-focused-session' }
  | { kind: 'archive'; sessionId: string }

/** True when the session under `sessionId` looks like a canonical Bot Chat and
 *  the hotkey must not archive it.
 *
 *  Canonical Bot Chats are hidden server-side and usually absent from the
 *  sidebar row list, so a title lookup alone misses them. Fail SAFE instead:
 *  without positive proof the session is an ordinary one, treat it as the
 *  canonical chat and skip archiving — losing a bot's persistent chat beats
 *  archiving it by accident. */
export function isCanonicalBotChatTarget(sessionId: string): boolean {
  const row = ownerLookupSessionRows().find(s => sessionMatchesStoredId(s, sessionId))

  if (row) {
    if (row.title === CANONICAL_CHAT_TITLE || row.hidden === true) {
      return true
    }

    return false
  }

  // No usable row: fall back to the tile / remembered bot-mode scope, whose
  // tab title survives even for hidden chats absent from the sidebar.
  const tile = $sessionTiles.get().find(candidate => candidate.storedSessionId === sessionId)
  const scopeTitle = $botChatScopes.get()[sessionId]?.workspaceTabTitle

  if ((tile?.workspaceTabTitle ?? scopeTitle) === CANONICAL_CHAT_TITLE) {
    return true
  }

  // Known bot-chat id we can't tie to a row: it might be canonical — skip.
  if ($botChatSessionIds.get().has(sessionId)) {
    return true
  }

  return false
}

/** Resolve the `session.archive` hotkey's target: the session the user is
 *  WORKING in (a focused `session-tile:` pane if one has focus, else the main
 *  selection), guarded so the hotkey never archives a canonical Bot Chat.
 *  The sidebar's right-click Archive is unaffected — it names its target.
 *
 *  Bug fix: this used to read `$selectedStoredSessionId` directly, so typing
 *  in a session tile and pressing the hotkey archived the main chat. */
export function resolveArchiveHotkeyTarget(): ArchiveHotkeyResolution {
  const sessionId = $focusedStoredSessionId.get()

  if (!sessionId) {
    return { kind: 'noop', reason: 'no-focused-session' }
  }

  if (isCanonicalBotChatTarget(sessionId)) {
    return { kind: 'noop', reason: 'canonical-bot-chat' }
  }

  return { kind: 'archive', sessionId }
}
