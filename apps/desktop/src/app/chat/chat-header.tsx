import { useStore } from '@nanostores/react'
import { type CSSProperties, useCallback, useContext, useSyncExternalStore } from 'react'

import { ChatHeaderIdentitySlot } from '@/components/chat-header-identity-slot'
import { TitleMenuTrigger } from '@/components/ui/title-menu-trigger'
import { useI18n } from '@/i18n'
import { enChatLock } from '@/i18n/en_chat_lock'
import { NEW_SESSION_TITLE, sessionTitle } from '@/lib/chat-runtime'
import { cn } from '@/lib/utils'
import { useIsSessionLockedHidden } from '@/store/chat-lock'
import { $pinnedSessionIds } from '@/store/layout'
import { $profiles } from '@/store/profile'
import {
  $cronSessions,
  $messagingSessions,
  $sessions,
  $unlistedSessionOwnerRows,
  sessionPinId
} from '@/store/session'
import { sessionRowForOwner } from '@/store/session-row-owner'
import { $botChatScopes, knownOwnerForSession, type SessionTileWorkspaceScope } from '@/store/session-states'
import { isAuxiliaryWindow } from '@/store/windows'
import type { SessionInfo } from '@/types/hermes'

import {
  titlebarHeaderBaseClass,
  titlebarHeaderShadowClass,
  titlebarHeaderTitleClass,
  TitlebarToolsWidthContext
} from '../shell/titlebar'

import { ChatLockButton } from './chat-lock-button'
import { ProfileTag } from './profile-tag'
import { SessionActionsMenu } from './sidebar/session-actions-menu'

export interface ChatHeaderProps {
  activeSessionId: null | string
  isRoutedSessionView: boolean
  onDeleteSelectedSession: () => void
  /** Receives the open chat's exact row, so a same-id copy on another connection or profile
   *  never takes this chat's pin edit. */
  onToggleSelectedPin: (session?: SessionInfo) => void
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

/** The row the header names and pins: the open chat's OWN row, resolved under its recorded owner.
 *  Session ids are only unique per connection and profile, so a copied or imported install lists
 *  the same id twice (#92454) — an earlier copy's `pinned: true` must never make the menu offer
 *  Unpin, nor take the `pinned: false` this chat's toggle sends (#148392). */
function openChatRow(sessionId: string): null | SessionInfo {
  if (!sessionId) {
    return null
  }

  const owner = knownOwnerForSession(sessionId)

  return sessionRowForOwner(sessionId, typeof owner === 'string' ? { profile: owner } : owner) ?? null
}

/** Every slice `sessionRowForOwner` can resolve the open chat from: a cron, messaging or unlisted
 *  chat is listed in none of the others, and its row flipping its pin state must repaint the menu. */
const CHAT_ROW_STORES = [$sessions, $cronSessions, $messagingSessions, $unlistedSessionOwnerRows]

/** The open chat's own row as a store value. Subscribing to each slice and re-resolving in the
 *  snapshot keeps the header's menu honest when a successful unpin repaints a remote messaging or
 *  cron row, while an unrelated list refresh that leaves this row alone costs no render. */
function useOpenChatRow(sessionId: string): null | SessionInfo {
  const subscribe = useCallback((notify: () => void) => {
    const unsubscribe = CHAT_ROW_STORES.map(store => store.listen(notify))

    return () => unsubscribe.forEach(off => off())
  }, [])

  return useSyncExternalStore(subscribe, () => openChatRow(sessionId))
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
    // A pin adopted from the server (`pinned: true`) never enters `$pinnedSessionIds`; the menu
    // must still offer Unpin for it, or a server-only pin has no way to be released.
    return session.pinned === true || pinnedSessionIds.includes(sessionPinId(session))
  }

  return Boolean(selectedSessionId && pinnedSessionIds.includes(selectedSessionId))
}

function ChatHeaderTrigger({
  identitySessionId,
  lockedHidden,
  title
}: {
  identitySessionId: string
  lockedHidden: boolean
  title: string
}) {
  return lockedHidden ? (
    <TitleMenuTrigger>{title}</TitleMenuTrigger>
  ) : (
    <ChatHeaderIdentitySlot sessionId={identitySessionId} title={title} />
  )
}

function useChatHeaderLockDisplay(
  activeStoredSession: SessionInfo | null | undefined,
  selectedSessionId: null | string,
  activeSessionId: null | string,
  rawTitle: string
) {
  const { t } = useI18n()
  const identitySessionId = activeStoredSession?.id || selectedSessionId || activeSessionId || ''
  const lockedHidden = useIsSessionLockedHidden(identitySessionId, activeStoredSession?._lineage_root_id)

  return {
    identitySessionId,
    lockedHidden,
    lockSessionId: selectedSessionId || activeStoredSession?.id || null,
    title: lockedHidden ? (t.chatLock ?? enChatLock).lockedChatTitle : rawTitle
  }
}

export function ChatHeader({
  activeSessionId,
  isRoutedSessionView,
  onDeleteSelectedSession,
  onToggleSelectedPin,
  selectedSessionId
}: ChatHeaderProps) {
  const botChatScopes = useStore($botChatScopes)
  const pinnedSessionIds = useStore($pinnedSessionIds)
  const profiles = useStore($profiles)
  const titlebarToolsWidth = useContext(TitlebarToolsWidthContext)

  const activeStoredSession = useOpenChatRow(selectedSessionId || activeSessionId || '')
  const rawTitle = chatHeaderTitle(activeStoredSession, botChatScopes, selectedSessionId)
  const { identitySessionId, lockedHidden, lockSessionId, title } = useChatHeaderLockDisplay(
    activeStoredSession,
    selectedSessionId,
    activeSessionId,
    rawTitle
  )

  // Recheck the row on click. The main toggle retries a missing row by id alone, which is the
  // local pin path for a chat that has not loaded yet — but never when that lookup would select a
  // different owner's same-id copy and unpin it instead (#148392). Once the row arrives, the click
  // lands on it.
  const toggleSelectedPin = () => {
    const id = selectedSessionId || ''
    const row = openChatRow(id)

    if (row || !sessionRowForOwner(id)) {
      onToggleSelectedPin(row ?? undefined)
    }
  }

  // Which agent/persona owns this chat — glanceable in the header once a
  // second profile exists, so the open session's ownership is never ambiguous
  // (#66003). Single-profile users see the unchanged header.
  const showProfileTag = !lockedHidden && profiles.length > 1 && Boolean(activeStoredSession)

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

  return (
    <header
      className={cn(titlebarHeaderBaseClass, isRoutedSessionView && titlebarHeaderShadowClass)}
      style={titlebarToolsWidth ? ({ '--titlebar-tools-width': titlebarToolsWidth } as CSSProperties) : undefined}
    >
      <div
        className={cn(titlebarHeaderTitleClass, 'flex items-center gap-1')}
        style={{
          maxWidth:
            'calc(100vw - var(--titlebar-content-inset,0px) - var(--titlebar-tools-right) - var(--titlebar-tools-width) - 1.5rem)'
        }}
      >
        {showProfileTag && <ProfileTag className="pointer-events-auto mr-1.5" profile={activeStoredSession?.profile} />}
        <SessionActionsMenu
          align="start"
          onDelete={selectedSessionId ? onDeleteSelectedSession : undefined}
          onPin={selectedSessionId ? toggleSelectedPin : undefined}
          pinned={selectedIsPinned}
          profile={activeStoredSession?.profile}
          sessionId={selectedSessionId || activeSessionId || ''}
          sideOffset={8}
          surface="tab"
          title={title}
        >
          <ChatHeaderTrigger identitySessionId={identitySessionId} lockedHidden={lockedHidden} title={title} />
        </SessionActionsMenu>
        <ChatLockButton lineageRootId={activeStoredSession?._lineage_root_id} sessionId={lockSessionId} />
      </div>
    </header>
  )
}
