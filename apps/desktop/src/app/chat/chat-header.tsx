import { useStore } from '@nanostores/react'

import { ChatHeaderIdentitySlot } from '@/components/chat-header-identity-slot'
import { NEW_SESSION_TITLE, sessionTitle } from '@/lib/chat-runtime'
import { cn } from '@/lib/utils'
import { $pinnedSessionIds } from '@/store/layout'
import { $profiles } from '@/store/profile'
import { $sessions, sessionMatchesStoredId, sessionPinId } from '@/store/session'
import { $botChatScopes, type SessionTileWorkspaceScope } from '@/store/session-states'
import { isAuxiliaryWindow } from '@/store/windows'
import type { SessionInfo } from '@/types/hermes'

import { titlebarHeaderBaseClass, titlebarHeaderShadowClass, titlebarHeaderTitleClass } from '../shell/titlebar'

import { ProfileTag } from './profile-tag'
import { useSessionOwnerRoute } from './session-tile-owner'
import { SessionActionsMenu } from './sidebar/session-actions-menu'

export interface ChatHeaderProps {
  activeSessionId: null | string
  isRoutedSessionView: boolean
  onDeleteSelectedSession: () => void
  onToggleSelectedPin: () => void
  selectedSessionId: null | string
}

/** A hidden canonical Bot Chat has no row in `$sessions`; its Bot Mode scope
 *  still carries the stored title, so the actions menu names the real chat. */
function chatHeaderTitle(
  session: null | SessionInfo,
  botChatScopes: Readonly<Record<string, SessionTileWorkspaceScope>>,
  selectedSessionId: null | string
): string {
  if (session) {
    return sessionTitle(session)
  }

  const scoped = selectedSessionId ? botChatScopes[selectedSessionId]?.workspaceTabTitle : undefined

  return scoped || NEW_SESSION_TITLE
}

/** Pins live on the durable lineage-root id, but selectedSessionId is the live
 *  (tip) id — resolve through the loaded row so the menu reflects the pin
 *  state after auto-compression rotates the id. */
function selectedSessionIsPinned(
  session: null | SessionInfo,
  pinnedSessionIds: readonly string[],
  selectedSessionId: null | string
): boolean {
  if (session) {
    return pinnedSessionIds.includes(sessionPinId(session))
  }

  return Boolean(selectedSessionId && pinnedSessionIds.includes(selectedSessionId))
}

export function ChatHeader({
  activeSessionId,
  isRoutedSessionView,
  onDeleteSelectedSession,
  onToggleSelectedPin,
  selectedSessionId
}: ChatHeaderProps) {
  const sessions = useStore($sessions)
  const botChatScopes = useStore($botChatScopes)
  const pinnedSessionIds = useStore($pinnedSessionIds)
  const profiles = useStore($profiles)

  const activeStoredSession =
    ((selectedSessionId || activeSessionId) &&
      sessions.find(session => sessionMatchesStoredId(session, selectedSessionId || activeSessionId || ''))) ||
    null

  const title = chatHeaderTitle(activeStoredSession, botChatScopes, selectedSessionId)

  // Which agent/persona owns this chat — glanceable in the header once a
  // second profile exists, so the open session's ownership is never ambiguous
  // (#66003). Single-profile users see the unchanged header.
  const showProfileTag = profiles.length > 1 && Boolean(activeStoredSession)

  // Without the owner the menu's "Move to project" lists the ambient (local)
  // connection's projects, which is empty for a remote session. Resolved here
  // because hooks cannot follow the early return below.
  const menuSessionId = selectedSessionId || activeSessionId || ''
  const ownerRoute = useSessionOwnerRoute(menuSessionId)

  // Pins live on the durable lineage-root id, but selectedSessionId is the live
  // (tip) id — resolve through the loaded row so the menu reflects the pin
  // state after auto-compression rotates the id.
  const selectedIsPinned = selectedSessionIsPinned(activeStoredSession, pinnedSessionIds, selectedSessionId)

  // Secondary windows (new-session scratch, subagent watch, cmd-click pop-out)
  // are compact side panels — they drop the session-actions header + border
  // entirely. A brand-new draft has nothing to pin/delete/rename either.
  if (isAuxiliaryWindow() || (!selectedSessionId && !activeSessionId && !isRoutedSessionView)) {
    return null
  }

  // The loaded row's live id first, then whatever id the caller selected while
  // the row is still loading — both are stored ids, the space a canonical
  // bot chat's registry entry is keyed by (never the runtime id).
  const identitySessionId = activeStoredSession?.id || selectedSessionId || activeSessionId || ''

  return (
    <header className={cn(titlebarHeaderBaseClass, isRoutedSessionView && titlebarHeaderShadowClass)}>
      <div
        className={cn(titlebarHeaderTitleClass, showProfileTag && 'flex items-center')}
        style={{
          maxWidth:
            'calc(100vw - var(--titlebar-content-inset,0px) - var(--titlebar-tools-right) - var(--titlebar-tools-width) - 1.5rem)'
        }}
      >
        {showProfileTag && <ProfileTag className="pointer-events-auto mr-1.5" profile={activeStoredSession?.profile} />}
        <SessionActionsMenu
          align="start"
          onDelete={selectedSessionId ? onDeleteSelectedSession : undefined}
          onPin={selectedSessionId ? onToggleSelectedPin : undefined}
          ownerRoute={ownerRoute}
          pinned={selectedIsPinned}
          profile={activeStoredSession?.profile}
          sessionId={menuSessionId}
          sideOffset={8}
          surface="tab"
          title={title}
        >
          <ChatHeaderIdentitySlot sessionId={identitySessionId} title={title} />
        </SessionActionsMenu>
      </div>
    </header>
  )
}
