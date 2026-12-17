import { useStore } from '@nanostores/react'
import type { ReactNode } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { ContextMenu, ContextMenuContent, ContextMenuTrigger } from '@/components/ui/context-menu'
import { DropdownMenu, DropdownMenuContent, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { FigmaAgentIcon } from '@/components/ui/figma-agent-icon'
import { Tip } from '@/components/ui/tooltip'
import { useMediaQuery } from '@/hooks/use-media-query'
import { useI18n } from '@/i18n'
import { Bell, Check, Eye, EyeOff, Info, MoreVertical, Plus } from '@/lib/icons'
import { TOUCH_POINTER_QUERY } from '@/lib/touch-interaction'
import {
  $agentNotificationPolicies,
  agentSidebarKey,
  type AgentSidebarOwner,
  setAgentNotificationPolicy,
  setSidebarAgentHidden
} from '@/store/agent-sidebar-preferences'
import { recordAction } from '@/store/desktop-metrics'
import { recordIaAction } from '@/store/ia-metrics'
import { NOTIFICATION_LEVELS, type NotificationLevel } from '@/store/native-notification-policy'
import {
  $portalAgentProjects,
  $portalProjectBackendSupport,
  $portalProjectImportDismissed,
  agentPortalProjectsFor,
  legacyPortalProjectImportCandidates,
  openPortalCreateProjectDialog,
  ownerSupportsProjectMembership,
  resetPortalProjectImportDismissed
} from '@/store/portal-projects'
import { importLegacyPortalProjectMemberships } from '@/store/portal-projects-import'
import { runExportProfileFlow } from '@/store/profile-share'
import { canOpenNewWindow, openNewWindow } from '@/store/windows'

import { useHiddenAgentCopy } from '../hidden-agent-copy'
import { useBotModeLoaded } from '../simplified-bot-chat-row'
import { startSimplifiedAgentSession } from '../simplified-new-session-model'
import { agentOwner, type SimplifiedAgent } from '../use-simplified-agents'

import {
  type AgentMenuKit,
  CONTEXT_AGENT_MENU_KIT,
  DROPDOWN_AGENT_MENU_KIT,
  PortalBotAgentItems
} from './portal-bot-agent-items'
import { usePortalProjectsCopy } from './portal-projects-copy'
const LEVEL_LABEL = { all: 'notifyAll', 'needs-you': 'notifyNeedsYou', off: 'notifyOff' } as const satisfies Record<
  NotificationLevel,
  string
>

/** This agent's OS notifications on this Desktop, keyed like Hide (machine + profile). Unread counts
 *  and attention dots are untouched; approvals and questions keep alerting under Off unless the
 *  separate blocker box is ticked. */
function AgentNotificationsSubmenu({ kit, owner }: { kit: AgentMenuKit; owner: AgentSidebarOwner }) {
  const c = useHiddenAgentCopy()
  const policy = useStore($agentNotificationPolicies)[agentSidebarKey(owner)]
  const level = policy?.level ?? 'all'

  return (
    <kit.Sub>
      <kit.SubTrigger>
        <Bell aria-hidden />
        <span>{c.notifications}</span>
      </kit.SubTrigger>
      <kit.SubContent>
        {NOTIFICATION_LEVELS.map(option => (
          <kit.CheckboxItem
            checked={level === option}
            key={option}
            onSelect={() => setAgentNotificationPolicy(owner, { level: option })}
          >
            {c[LEVEL_LABEL[option]]}
          </kit.CheckboxItem>
        ))}
        <kit.Separator />
        <kit.CheckboxItem
          checked={level === 'off' && Boolean(policy?.muteBlockers)}
          disabled={level !== 'off'}
          onSelect={event => {
            event.preventDefault()
            setAgentNotificationPolicy(owner, { muteBlockers: !policy?.muteBlockers })
          }}
        >
          {c.notifyMuteBlockers}
        </kit.CheckboxItem>
      </kit.SubContent>
    </kit.Sub>
  )
}

function HiddenAgentExplanation() {
  const c = useHiddenAgentCopy()

  return (
    <div className="portal-hidden-explanation">
      <strong>{c.hiddenNotMuted}</strong>
      <p>{c.hideDescription}</p>
      <ul>
        <li>
          <Check aria-hidden />
          <span>{c.notificationsContinue}</span>
        </li>
        <li>
          <Check aria-hidden />
          <span>{c.attentionExplanation}</span>
        </li>
      </ul>
      <p className="portal-hidden-restore">{c.restoreExplanation}</p>
    </div>
  )
}

interface PortalAgentMenuProps {
  agent: SimplifiedAgent
  hidden: boolean
  pending: boolean
  onNewChat?: () => void
  onOpen: () => void
  /** Move this agent within its machine (HADESK-226); absent when it is alone. */
  moveDownDisabled?: boolean
  moveUpDisabled?: boolean
  onMove?: (delta: -1 | 1) => void
}

function PortalAgentMenuItems({
  agent,
  hidden,
  kit,
  moveDownDisabled,
  moveUpDisabled,
  onMove,
  onNewChat,
  onOpen,
  pending
}: PortalAgentMenuProps & { kit: AgentMenuKit }) {
  const { t } = useI18n()
  const c = useHiddenAgentCopy()
  const owner = agentOwner(agent)
  const ownerKey = agentSidebarKey(owner)
  const projectsCopy = usePortalProjectsCopy()
  const allProjects = useStore($portalAgentProjects)
  const backendSupport = useStore($portalProjectBackendSupport)
  const importDismissed = useStore($portalProjectImportDismissed)
  const legacyCount = legacyPortalProjectImportCandidates(
    agentPortalProjectsFor(allProjects, owner),
    ownerSupportsProjectMembership(owner, undefined, backendSupport)
  ).length
  const showRetryImport = legacyCount > 0 && Boolean(importDismissed[ownerKey])
  const botMode = useBotModeLoaded()
  const touchPointer = useMediaQuery(TOUCH_POINTER_QUERY)

  return (
    <>
      {/* Fine-pointer desktop uses the row "+" beside this menu (design review 2026-11-17).
          Touch hides that "+" via TOUCH_POINTER_QUERY in portal-sidebar.css, so the menu
          carries "New chat" under the same query (#166495). */}
      {touchPointer && (
        <kit.Item
          onSelect={() => {
            if (onNewChat) {
              onNewChat()

              return
            }

            recordAction('session.new', 'click')
            recordIaAction('ia.new_session.agent_row')
            startSimplifiedAgentSession(agent)
          }}
        >
          <Plus aria-hidden />
          {c.newChat}
        </kit.Item>
      )}
      <kit.Item disabled={pending} onSelect={onOpen}>
        <FigmaAgentIcon className="portal-agent-menu-icon" color="transparent" variant="outline" />
        {c.manageAgent}
      </kit.Item>
      <kit.Item onSelect={() => openPortalCreateProjectDialog({ agentLabel: agent.label, owner })}>
        <Codicon aria-hidden name="folder" size="1rem" />
        New project
      </kit.Item>
      {showRetryImport && (
        <kit.Item
          onSelect={() => {
            resetPortalProjectImportDismissed(owner)
            void importLegacyPortalProjectMemberships(owner)
          }}
        >
          <Codicon aria-hidden name="sync" size="1rem" />
          {projectsCopy.importRetry(legacyCount)}
        </kit.Item>
      )}
      {canOpenNewWindow() && (
        <kit.Item onSelect={() => void openNewWindow({ connectionId: owner.connectionId, profile: owner.profile })}>
          <Codicon aria-hidden name="empty-window" size="1rem" />
          {t.sidebar.row.newWindow}
        </kit.Item>
      )}
      <kit.Item onSelect={() => void runExportProfileFlow(owner.profile, { connectionId: owner.connectionId })}>
        <Codicon aria-hidden name="cloud-upload" size="1rem" />
        {t.profiles.exportProfile}
      </kit.Item>
      <AgentNotificationsSubmenu kit={kit} owner={owner} />
      {botMode && <PortalBotAgentItems agent={agent} kit={kit} />}
      {onMove && (
        <>
          <kit.Separator />
          <kit.Item disabled={moveUpDisabled} onSelect={() => onMove(-1)}>
            {t.sidebar.gatewayGroups.moveUp}
          </kit.Item>
          <kit.Item disabled={moveDownDisabled} onSelect={() => onMove(1)}>
            {t.sidebar.gatewayGroups.moveDown}
          </kit.Item>
        </>
      )}
      <kit.Separator />
      {hidden ? (
        <kit.Item onSelect={() => setSidebarAgentHidden(owner, false)}>
          <Eye aria-hidden />
          {c.showInChatList}
        </kit.Item>
      ) : (
        <Tip
          align="start"
          boundary="viewport"
          className="portal-hidden-help"
          label={<HiddenAgentExplanation />}
          side="right"
          sideOffset={12}
        >
          {/* The tooltip trigger would rename the row's slot; it stays a menu row, so it keeps the
              menu's row inset and its icon lines up with the rows above. */}
          <kit.Item data-slot="dropdown-menu-item" onSelect={() => setSidebarAgentHidden(owner, true)}>
            <EyeOff aria-hidden />
            <span className="flex-1">{c.hide}</span>
            <Info aria-hidden className="portal-hide-info" />
          </kit.Item>
        </Tip>
      )}
    </>
  )
}

export function PortalAgentMenu(props: PortalAgentMenuProps) {
  const c = useHiddenAgentCopy()

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button
          aria-label={`${c.actions}: ${props.agent.label} · ${props.agent.gateway}`}
          className="portal-agent-menu-trigger"
          size="icon-xs"
          variant="ghost"
        >
          <MoreVertical aria-hidden />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="portal-agent-menu">
        <PortalAgentMenuItems {...props} kit={DROPDOWN_AGENT_MENU_KIT} />
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

/** Right-click context menu on an agent heading row: mirrors the kebab menu verbatim. */
export function PortalAgentContextMenu({ children, ...props }: PortalAgentMenuProps & { children: ReactNode }) {
  return (
    <ContextMenu>
      <ContextMenuTrigger asChild>{children}</ContextMenuTrigger>
      <ContextMenuContent className="portal-agent-menu">
        <PortalAgentMenuItems {...props} kit={CONTEXT_AGENT_MENU_KIT} />
      </ContextMenuContent>
    </ContextMenu>
  )
}
