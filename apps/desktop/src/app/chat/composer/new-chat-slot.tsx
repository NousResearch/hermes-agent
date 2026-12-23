import { useState } from 'react'

import type { NewSessionSplitHandler } from '@/app/chat/new-session-drag'
import { $openNewSessionTile } from '@/app/chat/new-session-tab'
import { tileOwnerRoute } from '@/app/chat/session-tile-owner'
import { useSessionView } from '@/app/chat/session-view'
import { useChatDestinations } from '@/app/chat/sidebar/simplified-new-session'
import {
  newSessionSplitTarget,
  startProjectSession,
  startSimplifiedAgentSession
} from '@/app/chat/sidebar/simplified-new-session-model'
import {
  agentKey,
  sessionAgentKey,
  type SimplifiedAgent,
  useSimplifiedAgents
} from '@/app/chat/sidebar/use-simplified-agents'
import { sessionCreatedThisRun } from '@/app/session/hooks/use-session-actions/created-this-run'
import { ContribBoundary } from '@/contrib/react/boundary'
import { useContributions } from '@/contrib/react/use-contributions'
import type { Contribution } from '@/contrib/types'
import type { SessionInfo } from '@/hermes'
import { useStoresSelector } from '@/lib/use-session-slice'
import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import { $freshDraftKey, freshDraftScope, migrateSessionDraft, requestComposerDraftSync } from '@/store/composer'
import { $draftTabFolders, draftTabFolder, resolveFreshDraftCwd } from '@/store/fresh-draft-cwd'
import {
  $pendingPortalProjectForNewChat,
  $portalAgentProjects,
  agentPortalProjectsFor,
  type PortalProject,
  resolvePortalProjectForSession
} from '@/store/portal-projects'
import { landedPortalMembership } from '@/store/portal-projects-sync'
import {
  $activeGatewayProfile,
  $newChatConnectionId,
  $newChatProfile,
  $newChatRoute,
  resolveNewChatOwnerRoute
} from '@/store/profile'
import {
  $connection,
  $currentCwd,
  $newChatWorkspaceTarget,
  $sessionOwnerHintsVersion,
  $sessions,
  knownSessionOwner
} from '@/store/session'
import { TILE_PANE_PREFIX } from '@/store/session-focus'
import { $sessionTiles, captureTileDiscard } from '@/store/session-states'

import {
  COMPOSER_AREAS,
  type ComposerNewChatAgent,
  type ComposerNewChatContribution,
  type ComposerNewChatProps
} from './contrib'
import { type ComposerTarget, requestComposerFocus } from './focus'

type SessionView = ReturnType<typeof useSessionView>

const NO_CONTROLS: readonly Contribution[] = []
const NO_SESSIONS: SessionInfo[] = []

/** What `sendOwner` and `sendProject` read. */
const ownerStores = (view: SessionView) => [
  view.$storedId,
  $sessionTiles,
  $sessions,
  $sessionOwnerHintsVersion,
  $newChatRoute,
  $newChatProfile,
  $newChatConnectionId,
  $activeGatewayProfile,
  $connection
]

const projectStores = (view: SessionView) => [
  ...ownerStores(view),
  view.$cwd,
  $portalAgentProjects,
  $pendingPortalProjectForNewChat,
  $draftTabFolders,
  $newChatWorkspaceTarget,
  $currentCwd
]

/** Main's draft, or a chat this window created and nobody has written to. A chat still loading also
 *  has no messages, so a stored one counts only when this window minted it. */
function isUnsent(view: SessionView): boolean {
  const storedId = view.$storedId.get()

  if (!view.$messagesEmpty.get() || view.$busy.get()) {
    return false
  }

  return storedId
    ? sessionCreatedThisRun(storedId) &&
        $sessionTiles.get().find(tile => tile.storedSessionId === storedId)?.workspaceMode !== 'bots'
    : !view.$runtimeId.get()
}

/** The `composer.newChat` contributions to mount in this composer now. */
export function useNewChatControls(): readonly Contribution[] {
  const view = useSessionView()
  const items = useContributions(COMPOSER_AREAS.newChat)

  const unsent = useStoresSelector(
    [view.$storedId, view.$runtimeId, view.$messagesEmpty, view.$busy, $sessionTiles],
    () => isUnsent(view)
  )

  return unsent ? items : NO_CONTROLS
}

/** The agent this chat's Send goes to. */
function sendOwner(view: SessionView, machine: null | string): AgentSidebarOwner {
  const storedId = view.$storedId.get()

  const owner = storedId
    ? (tileOwnerRoute($sessionTiles.get(), $sessions.get(), storedId) ?? knownSessionOwner($sessions.get(), storedId))
    : (resolveNewChatOwnerRoute() ?? $newChatProfile.get())

  const route = typeof owner === 'string' ? { connectionId: machine, profile: owner } : owner

  return {
    connectionId: route?.connectionId ?? machine,
    profile: (route && 'targetProfile' in route && route.targetProfile) || route?.profile || $activeGatewayProfile.get()
  }
}

/** The project the sidebar will file this chat under. */
function sendProject(view: SessionView, owner: AgentSidebarOwner): null | string {
  const entry = agentPortalProjectsFor($portalAgentProjects.get(), owner)
  const storedId = view.$storedId.get()

  if (storedId) {
    const landed = landedPortalMembership(owner, storedId)

    return resolvePortalProjectForSession(entry, {
      cwd: draftTabFolder(view.$runtimeId.get() ?? undefined) ?? view.$cwd.get(),
      id: storedId,
      ...(landed === undefined ? {} : { project_id: landed })
    })
  }

  const armed = $pendingPortalProjectForNewChat.get()

  return armed && agentSidebarKey(armed.owner) === agentSidebarKey(owner)
    ? armed.projectId
    : resolvePortalProjectForSession(entry, { cwd: resolveFreshDraftCwd(), id: '' })
}

/** Move what is typed right now, keystrokes since the last save included, before the next composer loads. */
function carryDraft(target: ComposerTarget, from: string, to: string): void {
  requestComposerDraftSync('flush', target)
  migrateSessionDraft(from, to)
}

/** Restart an unsent chat on `agent` through the sidebar's own New chat paths. Main re-homes its draft.
 *  A tab's session already belongs to an agent, so a new tab takes its place once created. */
async function moveUnsentChat(
  view: SessionView,
  agent: SimplifiedAgent,
  project: PortalProject | undefined,
  listed: readonly string[]
): Promise<void> {
  const storedId = view.$storedId.get()

  if (view.kind === 'primary' || !storedId) {
    const from = storedId ?? freshDraftScope()

    const stop = $freshDraftKey.listen(to => {
      stop()
      carryDraft('main', from, to)
    })

    if (project) {
      startProjectSession(agent, project, listed)
    } else {
      startSimplifiedAgentSession(agent)
    }

    requestComposerFocus('main')

    return
  }

  const anchor = `${TILE_PANE_PREFIX}${storedId}`
  const discard = captureTileDiscard(storedId)
  let opened: Promise<void> | undefined
  let replacement = ''

  const open: NewSessionSplitHandler = (dir, target) => {
    opened = $openNewSessionTile.get()?.(dir, {
      ...target,
      anchor,
      before: anchor,
      listed: false,
      onCreated: created => {
        // Sent from the old tab while the new one was being created: that chat stays where it is.
        if (isUnsent(view)) {
          replacement = created
          carryDraft(`tile:${storedId}`, storedId, created)
        }
      }
    })
  }

  if (project) {
    startProjectSession(agent, project, listed, open, true)
  } else {
    open('center', newSessionSplitTarget(agent))
  }

  await opened

  if (replacement) {
    discard()
    requestComposerFocus(`tile:${replacement}`)
  }
}

function NewChatControls({ items }: { items: readonly Contribution[] }) {
  const view = useSessionView()
  const { agents: roster, owner: machine } = useSimplifiedAgents(NO_SESSIONS)
  const destinations = useChatDestinations(roster, machine, true)
  const [pending, setPending] = useState(false)

  const key = useStoresSelector(ownerStores(view), () => agentSidebarKey(sendOwner(view, machine)))
  const projectId = useStoresSelector(projectStores(view), () => sendProject(view, sendOwner(view, machine)))

  const agents = destinations
    .filter(item => !item.project)
    .map<ComposerNewChatAgent>(({ agent, disabled }) => ({
      available: !disabled,
      connectionId: agent.connectionId,
      gateway: agent.gateway,
      id: agent.id,
      label: agent.label,
      profile: agent.profile,
      projects: destinations.flatMap(item => (item.agent === agent && item.project ? [item.project] : []))
    }))

  const move: ComposerNewChatProps['move'] = (agentId, nextProjectId = null) => {
    const target = destinations.find(
      item => item.agent.id === agentId && (item.project?.id ?? null) === nextProjectId && !item.disabled
    )

    if (!target || pending) {
      return
    }

    const listed = $sessions.get().filter(row => sessionAgentKey(row, machine) === agentKey(target.agent))

    setPending(true)
    void moveUnsentChat(view, target.agent, target.project, listed.map(row => row.id)).finally(() => setPending(false))
  }

  return items.map(({ data, id, source }) => {
    const Render = (data as ComposerNewChatContribution)?.render

    return (
      typeof Render === 'function' && (
        <ContribBoundary id={id} key={`${source}:${id}`} variant="chip">
          <Render
            agentId={roster.find(agent => agentKey(agent) === key)?.id ?? null}
            agents={agents}
            move={move}
            pending={pending}
            projectId={projectId}
          />
        </ContribBoundary>
      )
    )
  })
}

export function NewChatSlot() {
  const items = useNewChatControls()

  return items.length > 0 ? <NewChatControls items={items} /> : null
}
