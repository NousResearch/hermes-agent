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

import { $routeOverlayOpen, $workspaceIsPage } from '@/app/routes'
import { findGroupOfPane } from '@/components/pane-shell/tree/model'
import {
  $hiddenTreePanes,
  $layoutTree,
  $narrowViewport,
  displayedPaneInGroup
} from '@/components/pane-shell/tree/store'
import { $routeCollapsedPanes } from '@/components/pane-shell/tree/store-route-collapse'
import {
  $workspaceMode,
  $workspaceOwnerChats,
  $workspaceOwnerKey,
  $workspaceOwnerLabels,
  workspaceOwnerTitle
} from '@/components/pane-shell/workspace-scope'
import { $registryVersion, contributionById, registry } from '@/contrib/registry'
import { agentNameWithMachine } from '@/lib/chat-agent-identity'
import { hostHas } from '@/lib/host-capabilities'

import { $tabFlashText } from './browser-tab-attention'
import { $connectionsRegistry } from './connection-registry-state'
import { $activeConnectionId } from './connections'
import { $fleetRoster } from './fleet-roster'
import { $focusedAgentOwner, $focusedAgentProfile } from './focused-agent'
import { $mainBoundOwner, MAIN_TAB_PANE, openTabChat, ownsTabChat, shownCopy } from './open-tab-chat'
import { $activeGatewayProfile, $profiles } from './profile'
import { agentOwnerKey } from './profile-owner-rename'
import { $projectTree } from './projects'
import {
  $connection,
  $cronSessions,
  $messagingSessions,
  $sessionOwnerHintsVersion,
  $sessionResumeRequest,
  $sessions,
  $unlistedSessionOwnerRows
} from './session'
import { primaryConnectionId } from './session-copy'
import { $unreadSessionCount } from './session-dot-state'
import { $focusedSessionIsTile, $focusedStoredSessionId, $frontContentPane, TILE_PANE_PREFIX } from './session-focus'
import { $attentionSessionIds, $botChatScopes, $sessionTiles, $workingSessionIds } from './session-states'
import { $groupChatInFront } from './workspace-focus'

const APP_NAME = 'Hermes'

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

/** The conversation being worked in: a group chat's pane, a chat's own tab, or main. */
const $workedInPane = computed(
  [$groupChatInFront, $frontContentPane, $focusedSessionIsTile, $focusedStoredSessionId],
  (group, front, isTile, focused) => (group && front ? front : isTile ? TILE_PANE_PREFIX + focused : MAIN_TAB_PANE)
)

/** That conversation while the window really shows it. Focus remembers a chat that Settings, Routines,
 *  another page or a preview covers; the tab strip must not go on naming it. */
const $shownPane = computed(
  [
    $workedInPane,
    $routeOverlayOpen,
    $workspaceIsPage,
    $layoutTree,
    // Read inside `displayedPaneInGroup`.
    $hiddenTreePanes,
    $routeCollapsedPanes,
    $narrowViewport,
    $workspaceMode,
    $workspaceOwnerKey,
    $registryVersion
  ],
  (pane, overlay, isPage, tree) => {
    if (overlay || (isPage && pane === MAIN_TAB_PANE)) {
      return null
    }

    const zone = tree && findGroupOfPane(tree, pane)

    // Before the layout exists main is all there is.
    return !tree || (zone && !zone.minimized && displayedPaneInGroup(zone) === pane) ? pane : null
  }
)

/** The name a group chat's tab carries while it is shown: its room name, following a rename. */
const $groupCaption = computed([$groupChatInFront, $shownPane, $registryVersion], (group, pane) =>
  group && pane ? (contributionById(registry.getArea('panes'), pane)?.title?.trim() ?? '') : null
)

/** The stored id of the chat shown; null for a new chat, a group chat or anything that is no chat. */
const $shownChatId = computed([$focusedStoredSessionId, $shownPane, $groupChatInFront], (focused, pane, group) =>
  pane && !group ? focused : null
)

/** The chat in front as its tab knows it: the exact copy it shows. Recents, routines and messaging
 *  chats each have their own list, and two agents or machines can hold the same id, so an id alone
 *  could name somebody else's chat. */
const $focusedChat = computed(
  [
    $shownChatId,
    $focusedSessionIsTile,
    $sessions,
    $cronSessions,
    $messagingSessions,
    $unlistedSessionOwnerRows,
    $projectTree,
    $sessionTiles,
    $mainBoundOwner,
    $sessionOwnerHintsVersion,
    $sessionResumeRequest,
    $connection
  ],
  (focused, isTile) => (focused ? openTabChat(focused, isTile ? TILE_PANE_PREFIX + focused : MAIN_TAB_PANE) : null)
)

/** What the chat's tab was opened as. Hidden relationship chats (canonical Bot Chats) are absent
 *  from the list and, when they land in main, have no tile either: their Bot Mode scope is
 *  remembered per stored id in $botChatScopes. Same precedence as sessionTabScope: a legacy tile
 *  without a mode never shadows the remembered scope. Both are kept by id alone, so one that names
 *  another agent or machine than the chat's own is another copy's and says nothing here. */
const $focusedScope = computed(
  [$shownChatId, $focusedChat, $sessionTiles, $botChatScopes],
  (focused, chat, tiles, scopes) => {
    if (!focused || !chat?.certain) {
      return undefined
    }

    const tile = tiles.find(candidate => candidate.storedSessionId === focused)

    return [tile?.workspaceMode ? tile : undefined, scopes[focused], tile].find(
      scope =>
        scope &&
        // One remembered without its owner still has it in its key: `bot:<agent>`.
        ownsTabChat(scope.ownerRoute ?? scope.ownerProfile ?? scope.workspaceOwnerKey?.split(':').at(-1), chat)
    )
  }
)

const $focusedCaption = computed(
  [$shownChatId, $focusedChat, $focusedScope, $groupCaption, $workspaceOwnerLabels, $workspaceOwnerChats],
  (focused, chat, scope, group) => {
    if (group !== null || !focused || !chat?.certain) {
      return group ?? ''
    }

    const title = chat.row?.title?.trim() || scope?.workspaceTabTitle || ''
    const { connection_id = primaryConnectionId() ?? '', profile } = shownCopy(chat) ?? {}
    // Only the shown copy's own agent may claim it as its Bot Chat, not one whose chat has the same id.
    const claim = profile && {
      workspaceMode: 'bots' as const,
      workspaceOwnerKey: agentOwnerKey(connection_id, profile)
    }
    const owner = scope?.workspaceMode === 'bots' ? scope : claim || scope

    // A tab captioned with its bot's name has nothing to add to the agent's.
    return workspaceOwnerTitle(title, owner, focused) === title ? title : ''
  }
)

/** The agent the browser tab stands for, in its title and its icon: the shown chat's, else the window's. */
export const $browserTabAgent = computed(
  [
    $shownPane,
    $groupChatInFront,
    $focusedChat,
    $focusedScope,
    $focusedAgentOwner,
    $focusedAgentProfile,
    $activeConnectionId,
    $activeGatewayProfile,
    $workspaceOwnerLabels
  ],
  (pane, group, chat, scope, focusedOwner, focusedProfile, activeConnectionId, windowProfile, ownerLabels) => {
    // Not known which of two copies is shown: the window's agent rather than the wrong one's.
    if (!pane || group || chat?.certain === false) {
      return { connectionId: activeConnectionId, ownerLabel: undefined, profile: windowProfile }
    }

    // A hidden Bot Chat has no list row to name its agent; its tile or main-pane
    // botChatScope records the owner and workspace owner label.
    const owner = scope?.ownerRoute ?? chat?.ownerRoute ?? focusedOwner

    return {
      connectionId: owner?.connectionId || activeConnectionId,
      ownerLabel: ownerLabels[scope?.workspaceOwnerKey ?? ''],
      profile: owner?.profile ?? scope?.ownerProfile ?? chat?.profile ?? chat?.row?.profile ?? focusedProfile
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
  [$browserTabAgentName, $focusedCaption, $groupCaption, $attentionSessionIds, $workingSessionIds, $unreadSessionCount],
  (agent, caption, group, attention, working, unread) =>
    browserTabTitle({
      // A group chat is no single agent's: the one behind it is the private chat it covers.
      agent: group === null ? agent : APP_NAME,
      caption,
      needsInput: attention.length > 0,
      unread,
      working: working.length > 0
    })
)

/** Keep the tab title in step with session status. A no-op outside a browser
 *  host; returns the unsubscribe. */
export function installBrowserTabTitle(): () => void {
  if (typeof document === 'undefined' || !hostHas('tabTitleStatus')) {
    return () => {}
  }

  // While the tab is in the background, attention text stands in for the status title.
  const $shown = computed([$browserTabTitle, $tabFlashText], (status, flash) => flash ?? status)

  return $shown.subscribe(title => {
    if (document.title !== title) {
      document.title = title
    }
  })
}
