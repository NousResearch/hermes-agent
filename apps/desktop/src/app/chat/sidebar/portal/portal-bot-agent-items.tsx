import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { lazy, Suspense } from 'react'

import { togglePaneReveal } from '@/components/pane-shell'
import { Codicon } from '@/components/ui/codicon'
import {
  ContextMenuCheckboxItem,
  ContextMenuItem,
  ContextMenuSeparator,
  ContextMenuSub,
  ContextMenuSubContent,
  ContextMenuSubTrigger
} from '@/components/ui/context-menu'
import {
  DropdownMenuCheckboxItem,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger
} from '@/components/ui/dropdown-menu'
import { Monitor } from '@/lib/icons'
import { ensureBotMetadata, ensureBotProfile } from '@/plugins/hermes-bots/canonical-chat'
import { $botMeta, saveBotMeta } from '@/plugins/hermes-bots/data'
import { openGroupChat } from '@/plugins/hermes-bots/group-chat-view'
import { botGroups } from '@/plugins/hermes-bots/group-membership'
import { isBotPinned } from '@/plugins/hermes-bots/hidden-bots'
import { useBots } from '@/plugins/hermes-bots/i18n'
import { displayName } from '@/plugins/hermes-bots/labels'
import { botRecentSession, openBotRecentSession } from '@/plugins/hermes-bots/recent-session'
import { $activityToasts, openRosterBot, setActivityToasts } from '@/plugins/hermes-bots/roster-actions'
import { botRosterMeta } from '@/plugins/hermes-bots/routing'
import { toggleBotScreenAutoOpen } from '@/plugins/hermes-bots/screen-open'
import type { RosterRow } from '@/plugins/hermes-bots/types'
import { $botSections, botSectionId, createBotSection, moveBotsToSection } from '@/plugins/hermes-bots/user-sections'
import { refreshFleetRoster } from '@/store/fleet-roster'
import { notify, notifyError } from '@/store/notifications'
import { refreshProfiles } from '@/store/profile'
import { noteUserSessionOpen } from '@/store/session-open-intent'

import { useAgentRosterRow } from '../agent-sections'
import { agentOwner, type SimplifiedAgent } from '../use-simplified-agents'

import { openAgentScreen, useScreenBot } from './portal-agent-screen'

const LazyEditProfileDialog = lazy(async () => ({
  default: (await import('@/plugins/hermes-bots/edit-profile-dialog')).EditProfileDialog
}))
const LazyGroupDialog = lazy(async () => ({
  default: (await import('@/plugins/hermes-bots/create-dialog')).GroupDialog
}))
const LazySectionNameDialog = lazy(async () => ({
  default: (await import('@/plugins/hermes-bots/user-sections-ui')).SectionNameDialog
}))

const $portalEditBot = atom<RosterRow | null>(null)
const $portalGroupBot = atom<RosterRow | null>(null)
/** The bot whose "New section…" is open: the new section files it, as in the Bots pane. */
const $portalSectionBot = atom<RosterRow | null>(null)

export interface AgentMenuKit {
  CheckboxItem: typeof DropdownMenuCheckboxItem | typeof ContextMenuCheckboxItem
  Item: typeof DropdownMenuItem | typeof ContextMenuItem
  Separator: typeof DropdownMenuSeparator | typeof ContextMenuSeparator
  Sub: typeof DropdownMenuSub | typeof ContextMenuSub
  SubContent: typeof DropdownMenuSubContent | typeof ContextMenuSubContent
  SubTrigger: typeof DropdownMenuSubTrigger | typeof ContextMenuSubTrigger
}

export const DROPDOWN_AGENT_MENU_KIT: AgentMenuKit = {
  CheckboxItem: DropdownMenuCheckboxItem,
  Item: DropdownMenuItem,
  Separator: DropdownMenuSeparator,
  Sub: DropdownMenuSub,
  SubContent: DropdownMenuSubContent,
  SubTrigger: DropdownMenuSubTrigger
}

export const CONTEXT_AGENT_MENU_KIT: AgentMenuKit = {
  CheckboxItem: ContextMenuCheckboxItem,
  Item: ContextMenuItem,
  Separator: ContextMenuSeparator,
  Sub: ContextMenuSub,
  SubContent: ContextMenuSubContent,
  SubTrigger: ContextMenuSubTrigger
}

/** Move to section: filing, as the Bots pane's row menu does it (one field on the bot's own meta),
 *  for the sidebar's agent menu and the Agents page's cards alike. New section… hands the row to
 *  `onNewSection`, whose owner keeps the name dialog open after this menu closes. */
export function AgentSectionSubmenu({
  agent,
  kit,
  onNewSection
}: {
  agent: SimplifiedAgent
  kit: AgentMenuKit
  onNewSection: (row: RosterRow) => void
}) {
  const b = useBots()
  const meta = useStore($botMeta)
  const sections = useStore($botSections)
  // Filing reads and writes the row the agent lists group by.
  const filed = useAgentRosterRow(agent)
  const currentSectionId = botSectionId(filed, meta)

  return (
    <kit.Sub>
      <kit.SubTrigger>
        <Codicon aria-hidden name="folder" size="1rem" />
        <span>{b.sections.moveTo}</span>
      </kit.SubTrigger>
      <kit.SubContent>
        {sections.map(section => (
          <kit.Item
            disabled={section.id === currentSectionId}
            key={section.id}
            onSelect={() => void moveBotsToSection([filed], section.id)}
          >
            <Codicon aria-hidden name="folder" size="1rem" />
            <span>{section.name}</span>
          </kit.Item>
        ))}
        {sections.length ? <kit.Separator /> : null}
        <kit.Item onSelect={() => onNewSection(filed)}>
          <Codicon aria-hidden name="new-folder" size="1rem" />
          <span>{b.sections.newSectionEllipsis}</span>
        </kit.Item>
        {currentSectionId ? (
          <kit.Item onSelect={() => void moveBotsToSection([filed], null)}>
            <Codicon aria-hidden name="inbox" size="1rem" />
            <span>{b.sections.removeFromSection}</span>
          </kit.Item>
        ) : null}
      </kit.SubContent>
    </kit.Sub>
  )
}

/** Bot Mode actions inside the Redesign agent kebab & right-click menu. Mounted only while the
 *  hermes-bots plugin is loaded; keeps every verb functional and styled in the design system. */
export function PortalBotAgentItems({ agent, kit }: { agent: SimplifiedAgent; kit: AgentMenuKit }) {
  const b = useBots()
  const meta = useStore($botMeta)
  const activityToasts = useStore($activityToasts)
  const owner = agentOwner(agent)
  const bot = useScreenBot(owner.connectionId, owner.profile)
  const botMeta = botRosterMeta(bot, meta)
  const pinned = isBotPinned(bot, meta)
  const groups = botGroups(botMeta)
  const hasRecent = Boolean(botRecentSession(bot))

  const togglePin = () => {
    void ensureBotMetadata(bot)
      .then(current => {
        const nextPinned = !current.pinned
        void saveBotMeta(bot, { pinned: nextPinned })
        notify({
          kind: 'info',
          message: nextPinned
            ? b.bot.pinnedToast(displayName(bot, current))
            : b.bot.unpinnedToast(displayName(bot, current))
        })
      })
      .catch(error => notifyError(error, b.bot.metadataLoadFailed))
  }

  return (
    <>
      <kit.Separator />
      <kit.Item onSelect={() => void openRosterBot(bot, { intent: 'tab', label: agent.label })}>
        <Codicon aria-hidden name="go-to-file" size="1rem" />
        <span>{b.bot.openInNewTab}</span>
      </kit.Item>
      <kit.Item disabled={!hasRecent} onSelect={() => void openBotRecentSession(bot)}>
        <Codicon aria-hidden name="history" size="1rem" />
        <span>{b.bot.openRecentSession}</span>
      </kit.Item>
      <kit.Item onSelect={togglePin}>
        <Codicon aria-hidden name="pin" size="1rem" />
        <span>{pinned ? b.bot.unpin : b.bot.pinToTop}</span>
      </kit.Item>
      <kit.Item
        onSelect={() =>
          void ensureBotProfile(bot)
            .then(loaded => $portalEditBot.set(loaded))
            .catch(error => notifyError(error, b.bot.loadFailed))
        }
      >
        <Codicon aria-hidden name="edit" size="1rem" />
        <span>{b.bot.editMenu}</span>
      </kit.Item>
      <kit.Item
        onSelect={() =>
          void ensureBotMetadata(bot)
            .then(() => $portalGroupBot.set(bot))
            .catch(error => notifyError(error, b.bot.groupsLoadFailed))
        }
      >
        <Codicon aria-hidden name="organization" size="1rem" />
        <span>{groups.length ? b.bot.groupsMenu(groups.join(', ')) : b.bot.manageGroups}</span>
      </kit.Item>
      <AgentSectionSubmenu agent={agent} kit={kit} onNewSection={row => $portalSectionBot.set(row)} />
      <kit.Separator />
      <kit.Item
        onSelect={() => {
          togglePaneReveal('sessions', 'close')
          void openAgentScreen(owner.connectionId, owner.profile)
        }}
      >
        <Monitor aria-hidden />
        <span>{b.screen.menu}</span>
      </kit.Item>
      <kit.CheckboxItem
        checked={Boolean(botMeta?.screenAutoOpen)}
        className="portal-agent-menu-setting"
        onSelect={() => void toggleBotScreenAutoOpen(bot)}
      >
        {b.screen.autoOpenMenu}
      </kit.CheckboxItem>
      <kit.CheckboxItem
        checked={activityToasts}
        className="portal-agent-menu-setting"
        onSelect={() => setActivityToasts(!activityToasts)}
      >
        {b.bot.activityNotifications}
      </kit.CheckboxItem>
    </>
  )
}

/** Mounted once in PortalSidebar so Edit Bot / Avatar and Manage Groups dialogs stay alive after
 *  the dropdown or context menu closes. */
export function PortalBotAgentDialogs() {
  const editing = useStore($portalEditBot)
  const grouping = useStore($portalGroupBot)
  const filing = useStore($portalSectionBot)

  if (!editing && !grouping && !filing) {
    return null
  }

  return (
    <Suspense fallback={null}>
      {editing ? (
        <LazyEditProfileDialog
          bot={editing}
          onClose={() => {
            $portalEditBot.set(null)
            void refreshProfiles()
            void refreshFleetRoster({ force: true })
          }}
          open
        />
      ) : null}
      {grouping ? (
        <LazyGroupDialog
          bot={grouping}
          onClose={() => $portalGroupBot.set(null)}
          onCreated={(group, origin) => {
            noteUserSessionOpen()
            openGroupChat(group, origin)
          }}
        />
      ) : null}
      {filing ? (
        <LazySectionNameDialog
          initialName=""
          mode="create"
          onOpenChange={open => !open && $portalSectionBot.set(null)}
          onSubmit={name => createBotSection(name, [filing])}
          open
        />
      ) : null}
    </Suspense>
  )
}
