/**
 * The browser tab title of the browser-hosted Desktop (Webapp).
 *
 * In a browser the tab strip is the one surface that stays visible while the
 * user is in another tab or app, so the title carries the same signals the
 * sidebar dots and titlebar badge do, ahead of the focused session's name:
 *
 *   (2) ⚠ Fix the flaky test – Hermes (Family Planner)
 *
 * a count of unread finished sessions, then one mark — `⚠` when anything is
 * blocked on the user, else `●` while a turn runs — then the session, its agent
 * and, when it has a real name, that agent's machine.
 *
 * Browser-hosted only: Electron mirrors `document.title` into the native window
 * title, which is a separate decision. Unsent drafts never name the tab — their
 * text is composer content, and a title lands in browser history and synced
 * tab lists.
 */

import { computed } from 'nanostores'

import { $workspaceOwnerChats, $workspaceOwnerLabels, workspaceOwnerTitle } from '@/components/pane-shell/workspace-scope'
import { agentNameWithMachine } from '@/lib/chat-agent-identity'
import { hostHas } from '@/lib/host-capabilities'

import { $tabFlashText } from './browser-tab-attention'
import { $connectionsRegistry } from './connection-registry-state'
import { $activeConnectionId } from './connections'
import { $fleetRoster } from './fleet-roster'
import { $focusedAgentOwner, $focusedAgentProfile } from './focused-agent'
import { $profiles } from './profile'
import {
  $cronSessions,
  $messagingSessions,
  $sessions,
  $unlistedSessionOwnerRows,
  ownerLookupSessionRows,
  sessionMatchesStoredId
} from './session'
import { $unreadSessionCount } from './session-dot-state'
import { $focusedStoredSessionId } from './session-focus'
import { $attentionSessionIds, $botChatScopes, $sessionTiles, $workingSessionIds } from './session-states'
export interface BrowserTabStatus {
  /** The focused chat's agent, with its machine when that has a real name. */
  agent: string
  /** The focused session's name, or empty when it has none yet. */
  caption: string
  /** Some session in this window is blocked on an approval or an answer. */
  needsInput: boolean
  /** Listed sessions holding a finished turn the user has not opened. */
  unread: number
  /** Some session in this window has a turn running. */
  working: boolean
}

export function browserTabTitle({ agent, caption, needsInput, unread, working }: BrowserTabStatus): string {
  // A blocking prompt is the only state that needs the user, so it speaks over
  // a running turn rather than beside it.
  const mark = needsInput ? '⚠' : working ? '●' : ''
  const name = caption ? `${caption} – ${agent}` : agent

  return [unread > 0 ? `(${unread})` : '', mark, name].filter(Boolean).join(' ')
}

// Every loaded session slice, not just recents: a telegram/signal or cron
// conversation is listed only in its own slice, and the in-app workspace tab
// already titles itself from this same lookup (app/contrib/controller.tsx).
const $ownerLookupRows = computed(
  [$sessions, $cronSessions, $messagingSessions, $unlistedSessionOwnerRows],
  () => ownerLookupSessionRows()
)

const $focusedCaption = computed(
  [
    $focusedStoredSessionId,
    $ownerLookupRows,
    $sessionTiles,
    $botChatScopes,
    $workspaceOwnerLabels,
    $workspaceOwnerChats
  ],
  (focused, sessions, tiles, botChatScopes) => {
    if (!focused) {
      return ''
    }

    const row = sessions.find(session => sessionMatchesStoredId(session, focused))
    const tile = tiles.find(candidate => candidate.storedSessionId === focused)
    // Hidden relationship chats (canonical Bot Chats) are absent from the list
    // and, when they land in main, have no tile either: their Bot Mode scope is
    // remembered per stored id in $botChatScopes, and its stable title is what
    // the owner label then replaces. Same precedence as sessionTabScope: a
    // legacy tile without a mode never shadows the remembered scope.
    const scope = tile?.workspaceMode ? tile : (botChatScopes[focused] ?? tile)
    const title = row?.title?.trim() || scope?.workspaceTabTitle || ''

    // A tab captioned with its bot's name has nothing to add to the agent's.
    return workspaceOwnerTitle(title, scope, focused) === title ? title : ''
  }
)

/** The agent the browser tab stands for, in its title and its icon. */
export const $browserTabAgent = computed(
  [
    $focusedStoredSessionId,
    $sessionTiles,
    $botChatScopes,
    $focusedAgentOwner,
    $focusedAgentProfile,
    $activeConnectionId,
    $workspaceOwnerLabels
  ],
  (focused, tiles, botChatScopes, focusedOwner, focusedProfile, activeConnectionId, ownerLabels) => {
    // A hidden Bot Chat has no list row to name its agent; its tile or main-pane
    // botChatScope records the owner and workspace owner label.
    const scope =
      tiles.find(candidate => candidate.storedSessionId === focused) ?? (focused ? botChatScopes[focused] : undefined)
    const owner = scope?.ownerRoute ?? focusedOwner

    return {
      connectionId: owner?.connectionId || activeConnectionId,
      ownerLabel: ownerLabels[scope?.workspaceOwnerKey ?? ''],
      profile: owner?.profile ?? scope?.ownerProfile ?? focusedProfile
    }
  }
)

const $browserTabAgentName = computed(
  [$browserTabAgent, $activeConnectionId, $profiles, $fleetRoster, $connectionsRegistry],
  (agent, activeConnectionId, profiles, roster, registry) =>
    agentNameWithMachine({
      activeConnectionId,
      browserHost: window.location.host,
      connectionId: agent.connectionId,
      ownerLabel: agent.ownerLabel,
      profile: agent.profile,
      profiles,
      registry,
      roster
    })
)

const $browserTabTitle = computed(
  [$browserTabAgentName, $focusedCaption, $attentionSessionIds, $workingSessionIds, $unreadSessionCount],
  (agent, caption, attention, working, unread) =>
    browserTabTitle({ agent, caption, needsInput: attention.length > 0, unread, working: working.length > 0 })
)

/** Keep the tab title in step with session status. A no-op outside a browser
 *  host; returns the unsubscribe. */
export function installBrowserTabTitle(): () => void {
  if (typeof document === 'undefined' || !hostHas('tabTitleStatus')) {
    return () => {}
  }

  // A background attention flash alternates its text with the status title.
  const $shown = computed([$browserTabTitle, $tabFlashText], (status, flash) => flash ?? status)

  return $shown.subscribe(title => {
    if (document.title !== title) {
      document.title = title
    }
  })
}
