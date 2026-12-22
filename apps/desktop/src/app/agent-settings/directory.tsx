import './agent-settings.css'

import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'
import { useState } from 'react'
import { Link, useLocation, useNavigate } from 'react-router'

import { AgentOrb } from '@/components/ui/agent-orb'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { ContextMenu, ContextMenuContent, ContextMenuItem, ContextMenuTrigger } from '@/components/ui/context-menu'
import { ErrorState } from '@/components/ui/error-state'
import { SearchField } from '@/components/ui/search-field'
import { useI18n } from '@/i18n'
import { ChevronDown } from '@/lib/icons'
import { qualifiedAgentLabel } from '@/lib/machine-label'
import { $lastRoster } from '@/plugins/hermes-bots/data'
import { useBots } from '@/plugins/hermes-bots/i18n'
import type { RosterRow } from '@/plugins/hermes-bots/types'
import {
  $botSections,
  BOT_SECTION_DRAG_MIME,
  createBotSection,
  moveBotSection,
  moveBotsToSection,
  reorderBotSection
} from '@/plugins/hermes-bots/user-sections'
import { SectionNameDialog } from '@/plugins/hermes-bots/user-sections-ui'
import { $sidebarAgentExpanded } from '@/store/agent-sidebar-preferences'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $defaultProfileRoute } from '@/store/default-profile'
import { refreshFleetRoster } from '@/store/fleet-roster'
import { reorderDropEdge } from '@/store/portal-agent-order'
import { $profiles, refreshProfiles } from '@/store/profile'

import { agentRosterRow, type AgentSectionBlock, useAgentSections } from '../chat/sidebar/agent-sections'
import { AgentSectionSubmenu, CONTEXT_AGENT_MENU_KIT } from '../chat/sidebar/portal/portal-bot-agent-items'
import { useBotModeLoaded } from '../chat/sidebar/simplified-bot-chat-row'
import { useFleetRoster } from '../chat/sidebar/use-fleet-roster'
import { type SimplifiedAgent, useSimplifiedAgents, useSimplifiedOwner } from '../chat/sidebar/use-simplified-agents'
import { usePageFrameCopy } from '../overlays/page-frame-copy'
import { AgentsFrameFallback } from '../overlays/page-frame-fallback'
import { PageSidebarCaption, PageSidebarList, PageSidebarPanel, PageSidebarRow } from '../overlays/page-sidebar'
import { Panel, PanelEmpty } from '../overlays/panel'
import { UnfinishedDeletesNotice } from '../profiles/unfinished-deletes'
import { PageHeader } from '../redesign/page-header'
import { PageCard, PageSection, PageSectionHeader } from '../redesign/page-section'
import { CAPABILITIES_ROUTE, SETTINGS_ROUTE } from '../routes'

import { AgentCardChat } from './agent-card-chat'
import { useMachineOffline } from './agent-chat'
import { isDefaultAgent } from './default-agent'
import { useAgentDirectoryCopy } from './directory-copy'
import { agentMachine } from './landing'
import { NewAgentButton } from './new-agent-button'
/** A short roster is scanned, not searched; the field appears once the list outgrows a glance. */
const SEARCH_FROM = 9
/** A card dragged toward a section carries its agent id under a type only this page's sections take,
 *  so dropping it on the composer or a tab never pastes the id. */
const AGENT_CARD_DRAG_MIME = 'application/x-hermes-agent-directory-card'

/** Every gateway lists at least its default agent, so an empty roster is loading until this window's
 *  agent list and the roster have both been read again; still empty after that, the reads failed. */
function useEmptyRosterLoad(empty: boolean) {
  const load = useQuery({
    queryKey: ['agent-roster', 'empty-load'],
    queryFn: async () => {
      await Promise.all([refreshProfiles(), refreshFleetRoster({ force: true })])

      return true
    },
    enabled: empty,
    retry: false,
    staleTime: 0
  })

  return {
    failed: empty && !load.isFetching && (load.isError || load.isSuccess) ? { error: load.error } : null,
    retry: () => void load.refetch()
  }
}

/** The roster every Agents surface lists, with which row is the default agent. */
function useAgentRoster() {
  const profiles = useStore($profiles)
  const defaultRoute = useStore($defaultProfileRoute)
  const registry = useStore($connectionsRegistry)
  useFleetRoster(true)
  const { agents, owner } = useSimplifiedAgents([])
  const fallbackMachine = registry?.primary ?? owner

  const fallbackProfile =
    agentMachine(fallbackMachine) === agentMachine(owner) ? profiles.find(item => item.is_default)?.name : 'default'

  const load = useEmptyRosterLoad(agents.length === 0)

  const isDefault = (agent: SimplifiedAgent) =>
    isDefaultAgent(agent, defaultRoute, { connectionId: fallbackMachine, profile: fallbackProfile })

  return { agents, isDefault, ...load }
}

/** The roster could not be read: say so, with the one way forward. */
function RosterFailure({ error, onRetry }: { error: unknown; onRetry: () => void }) {
  const { t } = useI18n()

  return (
    <ErrorState
      className="mt-6"
      description={error instanceof Error ? error.message : undefined}
      title={t.profiles.failedLoad}
    >
      <Button onClick={onRetry} variant="secondary">
        {t.common.retry}
      </Button>
    </ErrorState>
  )
}

interface AgentRowsProps {
  agents: readonly SimplifiedAgent[]
  isDefault: (agent: SimplifiedAgent) => boolean
  selected?: (agent: SimplifiedAgent) => boolean
}

/** The chosen agent's page on whatever tab this window is already on: moving between agents in
 *  the sidebar keeps the tab (and its section) and changes only whose page it is. */
function agentTabHref(agent: SimplifiedAgent, search: string) {
  const params = new URLSearchParams(search)
  params.set('agentProfile', agent.profile)

  if (agent.connectionId) {
    params.set('connection', agent.connectionId)
  } else {
    params.delete('connection')
  }

  return `${SETTINGS_ROUTE}?${params}`
}

/** "N AGENTS" and one row per agent: tinted tile, name, DEFAULT chip (895:9473). */
function AgentRows({ agents, isDefault, selected }: AgentRowsProps) {
  const { t } = useI18n()
  const navigate = useNavigate()
  const { search } = useLocation()

  return (
    <PageSidebarList>
      <PageSidebarCaption>{t.agents.agentsCount(agents.length)}</PageSidebarCaption>
      {agents.map(agent => (
        <PageSidebarRow
          aria-label={qualifiedAgentLabel(agent.label, agent.gateway)}
          current={selected?.(agent)}
          key={agent.id}
          onClick={() => navigate(agentTabHref(agent, search))}
        >
          <AgentOrb connectionId={agent.connectionId} profile={agent.profile} size={24} />
          <span className="min-w-0 flex-1 truncate">{agent.label}</span>
          {isDefault(agent) && <span className="agent-management-default">{t.profiles.defaultBadge}</span>}
        </PageSidebarRow>
      ))}
    </PageSidebarList>
  )
}

interface AgentNavigationProps {
  profile: string
  connectionId: string
}

/** The agents list on every agent tab: the selected agent's neighbours stay one click away, and
 *  switching agents keeps whichever tab (and settings section) the page is on. */
export function AgentNavigation({ profile, connectionId }: AgentNavigationProps) {
  const { t } = useI18n()
  const { agents, isDefault, failed, retry } = useAgentRoster()

  return (
    <PageSidebarPanel
      action={<NewAgentButton owner={{ connectionId, profile }} row />}
      title={t.simplifiedAgents.agents}
    >
      {failed && <RosterFailure error={failed.error} onRetry={retry} />}
      {agents.length > 0 && (
        <AgentRows
          agents={agents}
          isDefault={isDefault}
          selected={agent => agent.profile === profile && (agent.connectionId ?? 'local') === connectionId}
        />
      )}
    </PageSidebarPanel>
  )
}

interface AgentDirectoryGridProps extends Omit<AgentRowsProps, 'selected'> {
  /** Present while the page shows sections: each card then files into one, by its right-click
   *  Move to section (the sidebar agent menu's own) or by dragging it onto the section. */
  onNewSection?: (row: RosterRow) => void
}

/** Full-page Agents card grid (Figma 2663:15013): 2-column surface with 50px orbs, machine subtitle,
 *  plain "Default · " prefix, Chat, and trailing chevron. */
function AgentDirectoryGrid({ agents, isDefault, onNewSection }: AgentDirectoryGridProps) {
  const { t } = useI18n()
  const navigate = useNavigate()
  const { search } = useLocation()
  const machineOffline = useMachineOffline()

  return (
    <PageCard>
      <div className="agent-directory-grid">
        {agents.map(agent => {
          const defaultAgent = isDefault(agent)
          const offline = machineOffline(agent.connectionId) ? t.shell.gatewayMenu.offline : ''
          const subtitle = [defaultAgent && t.profiles.defaultBadge, agent.gateway, offline].filter(Boolean).join(' · ')

          const card = (
            <button
              aria-label={[qualifiedAgentLabel(agent.label, agent.gateway), offline].filter(Boolean).join(' · ')}
              className="agent-directory-card"
              draggable={onNewSection ? true : undefined}
              onClick={() => navigate(agentTabHref(agent, search))}
              onDragStart={
                onNewSection
                  ? event => {
                      event.dataTransfer.setData(AGENT_CARD_DRAG_MIME, agent.id)
                      event.dataTransfer.effectAllowed = 'move'
                    }
                  : undefined
              }
              type="button"
            >
              <AgentOrb connectionId={agent.connectionId} profile={agent.profile} size={50} />
              <span className="agent-directory-card-copy">
                <span className="agent-directory-card-name">{agent.label}</span>
                <span className="agent-directory-card-meta">{subtitle}</span>
              </span>
            </button>
          )

          return (
            <div className="agent-directory-item" key={agent.id}>
              {onNewSection ? (
                <ContextMenu>
                  <ContextMenuTrigger asChild>{card}</ContextMenuTrigger>
                  <ContextMenuContent className="portal-agent-menu">
                    <AgentSectionSubmenu agent={agent} kit={CONTEXT_AGENT_MENU_KIT} onNewSection={onNewSection} />
                  </ContextMenuContent>
                </ContextMenu>
              ) : (
                card
              )}
              {/* As on the agent's own page, an offline machine offers no chat. */}
              {!offline && <AgentCardChat agent={agent} />}
              <Codicon aria-hidden className="agent-directory-card-chevron" name="chevron-right" />
            </div>
          )
        })}
      </div>
    </PageCard>
  )
}

interface AgentDirectorySectionsProps extends Omit<AgentRowsProps, 'agents' | 'selected'> {
  blocks: AgentSectionBlock[]
  /** A search holds every section open and drops the ones it emptied. */
  searching: boolean
}

/** The grid split into Bot Mode's roster sections, in their stored order with unfiled agents last,
 *  each a disclosure whose state persists with the sidebar's own. An empty section keeps its heading
 *  (it is somewhere the user made); an empty Unassigned does not. */
function AgentDirectorySections({ blocks, isDefault, searching }: AgentDirectorySectionsProps) {
  const b = useBots()
  const { t } = useI18n()
  const expanded = useStore($sidebarAgentExpanded)
  const roster = useStore($lastRoster)
  const owner = useSimplifiedOwner()
  const [dropTarget, setDropTarget] = useState<null | string>(null)
  // A section heading in flight: sections reorder by dropping one heading on another section, in
  // the one stored order the sidebar and the classic Bots pane read too.
  const [draggingSection, setDraggingSection] = useState<null | string>(null)
  const sectionOrder = useStore($botSections).map(section => section.id)
  // The card whose Move to section → New section… is naming a section that then files it.
  const [naming, setNaming] = useState<null | RosterRow>(null)
  const agentsById = new Map(blocks.flatMap(block => block.rows).map(agent => [agent.id, agent]))

  const sections = blocks
    .filter(block => block.rows.length > 0 || (block.id && !searching))
    .map(block => {
      const id = JSON.stringify(['agents-page-section', block.id])
      const open = searching || (expanded[id] ?? true)
      const name = block.name || b.sections.unassigned
      const sectionId = block.id
      // Unassigned has no record to reorder; a search narrows the page, so reordering waits for it.
      const reorderable = Boolean(sectionId) && !searching && sectionOrder.length > 1
      const sectionIndex = sectionId ? sectionOrder.indexOf(sectionId) : -1
      const takesSection = (types: readonly string[]) =>
        reorderable &&
        Boolean(draggingSection) &&
        draggingSection !== sectionId &&
        types.includes(BOT_SECTION_DRAG_MIME)
      const hovered = dropTarget === block.key

      const heading = (
        <PageSectionHeader
          heading="h3"
          meta={block.rows.length}
          title={
            <button
              aria-expanded={open}
              aria-label={`${open ? t.common.collapse : t.common.expand}: ${name}`}
              className="agent-directory-group-toggle"
              disabled={searching}
              onClick={() => $sidebarAgentExpanded.set({ ...$sidebarAgentExpanded.get(), [id]: !open })}
              type="button"
            >
              <span className="agent-directory-group-name">{name}</span>
              <ChevronDown aria-hidden className="agent-directory-group-chevron" />
            </button>
          }
        />
      )

      return (
        <div
          aria-label={name}
          className="agent-directory-group"
          data-dragging={draggingSection && draggingSection === sectionId ? 'true' : undefined}
          // A card dropped here is filed INTO the section (the outline); a section dropped here is
          // reordered beside it (a line on the edge it lands on, never the outline).
          data-drop-edge={
            hovered && draggingSection && sectionId
              ? reorderDropEdge(sectionOrder, draggingSection, sectionId)
              : undefined
          }
          data-drop-hover={hovered && !draggingSection ? 'true' : undefined}
          key={block.key}
          onDragLeave={event => {
            if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
              setDropTarget(null)
            }
          }}
          onDragOver={event => {
            if (!event.dataTransfer.types.includes(AGENT_CARD_DRAG_MIME) && !takesSection(event.dataTransfer.types)) {
              return
            }

            event.preventDefault()
            event.dataTransfer.dropEffect = 'move'
            setDropTarget(block.key)
          }}
          onDrop={event => {
            setDropTarget(null)

            if (takesSection(event.dataTransfer.types) && draggingSection && sectionId) {
              event.preventDefault()
              reorderBotSection(draggingSection, sectionId)
              setDraggingSection(null)

              return
            }

            const agent = agentsById.get(event.dataTransfer.getData(AGENT_CARD_DRAG_MIME))

            if (agent) {
              event.preventDefault()
              void moveBotsToSection([agentRosterRow(agent, roster, owner)], block.id)
            }
          }}
          role="group"
        >
          {reorderable && sectionId ? (
            <ContextMenu>
              <ContextMenuTrigger asChild>
                {/* The heading is the section's drag handle; its fold button stays a click. */}
                <div
                  className="agent-directory-group-head"
                  draggable
                  onDragEnd={() => {
                    setDraggingSection(null)
                    setDropTarget(null)
                  }}
                  onDragStart={event => {
                    event.dataTransfer.setData(BOT_SECTION_DRAG_MIME, sectionId)
                    event.dataTransfer.effectAllowed = 'move'
                    setDraggingSection(sectionId)
                  }}
                >
                  {heading}
                </div>
              </ContextMenuTrigger>
              <ContextMenuContent className="portal-agent-menu">
                <ContextMenuItem disabled={sectionIndex <= 0} onSelect={() => moveBotSection(sectionId, -1)}>
                  {b.sections.moveUp}
                </ContextMenuItem>
                <ContextMenuItem
                  disabled={sectionIndex < 0 || sectionIndex >= sectionOrder.length - 1}
                  onSelect={() => moveBotSection(sectionId, 1)}
                >
                  {b.sections.moveDown}
                </ContextMenuItem>
              </ContextMenuContent>
            </ContextMenu>
          ) : (
            heading
          )}
          {open && block.rows.length > 0 && (
            <AgentDirectoryGrid agents={block.rows} isDefault={isDefault} onNewSection={setNaming} />
          )}
        </div>
      )
    })

  return (
    <>
      {sections}
      {/* The sidebar menu's own New section… dialog: the section it makes files this card. */}
      <SectionNameDialog
        initialName=""
        mode="create"
        onOpenChange={open => !open && setNaming(null)}
        onSubmit={name => createBotSection(name, naming ? [naming] : [])}
        open={naming !== null}
      />
    </>
  )
}

/** Bot Mode's New section, from the Bots pane's own dialog and action: an empty section the agents'
 *  menus then file into. Offered only while Bot Mode is loaded. */
function NewSectionButton() {
  const copy = useAgentDirectoryCopy()
  const botMode = useBotModeLoaded()
  const [open, setOpen] = useState(false)

  if (!botMode) {
    return null
  }

  return (
    <>
      <Button onClick={() => setOpen(true)} variant="secondary">
        <Codicon name="new-folder" />
        {copy.addSection}
      </Button>
      <SectionNameDialog
        copy={copy.sectionDialog}
        initialName=""
        mode="create"
        onOpenChange={setOpen}
        onSubmit={name => createBotSection(name)}
        open={open}
      />
    </>
  )
}

/** The Agents destination (HADESK-265 §6 / Figma 2663:15013): lands directly on the full-page
 *  2-column Agents surface; selecting an agent opens its full-page view with an Agents / breadcrumb. */
export function AgentDirectory({ onClose }: { onClose: () => void }) {
  const { t } = useI18n()
  const copy = useAgentDirectoryCopy()
  const frame = usePageFrameCopy()
  const navigate = useNavigate()
  const [query, setQuery] = useState('')
  const { agents, isDefault, failed, retry } = useAgentRoster()
  const sectionsOf = useAgentSections()

  const headerActions = (
    <div className="flex flex-wrap items-center gap-3">
      <NewSectionButton />
      <Button
        onClick={() => void import('@/store/profile-share').then(mod => mod.runImportProfileFlow())}
        variant="secondary"
      >
        <Codicon name="cloud-download" />
        {copy.importAgent}
      </Button>
      <NewAgentButton label={copy.createAgent} />
    </div>
  )

  if (failed) {
    return (
      <Panel contentClassName="agent-directory page-stage" hideClose onClose={onClose}>
        <PageHeader
          actions={headerActions}
          className="agent-directory-header"
          description={frame.agentsDescription}
          title={t.profiles.title}
        />
        {/* An empty roster can still carry an unfinished delete: keep its recovery in view. */}
        <UnfinishedDeletesNotice className="mt-6" />
        <RosterFailure error={failed.error} onRetry={retry} />
      </Panel>
    )
  }

  if (agents.length === 0) {
    return <AgentsFrameFallback onClose={onClose} />
  }

  const needle = query.trim().toLocaleLowerCase()
  const visible = agents.filter(agent => `${agent.label} ${agent.gateway}`.toLocaleLowerCase().includes(needle))

  return (
    <Panel contentClassName="agent-directory page-stage" hideClose onClose={onClose}>
      <div className="agent-directory-scroll" data-scrolls="">
        <PageHeader
          actions={headerActions}
          className="agent-directory-header"
          description={frame.agentsDescription}
          title={t.profiles.title}
        />
        <UnfinishedDeletesNotice className="mb-6" />
        {agents.length >= SEARCH_FROM && (
          <SearchField
            aria-label={t.profiles.title}
            containerClassName="mb-6"
            escapeClears
            onChange={setQuery}
            placeholder={t.titlebar.search}
            value={query}
            variant="box"
          />
        )}
        <div className="agent-directory-sections">
          <PageSection
            action={
              <Link className="agent-directory-settings-link" to={`${CAPABILITIES_ROUTE}?tab=agents`}>
                {t.simplifiedAgents.browseMarket}
              </Link>
            }
            meta={visible.length}
            title="Your agents"
          >
            {visible.length === 0 ? (
              <PanelEmpty title={t.commandCenter.noResults} />
            ) : sectionsOf ? (
              <AgentDirectorySections blocks={sectionsOf(visible)} isDefault={isDefault} searching={Boolean(needle)} />
            ) : (
              <AgentDirectoryGrid agents={visible} isDefault={isDefault} />
            )}
          </PageSection>
          <PageSection title="All agents">
            <PageCard>
              <div className="agent-directory-shared-row">
                <div className="agent-directory-card-copy">
                  <span className="agent-directory-card-name">AI accounts &amp; keys</span>
                  <span className="agent-directory-card-meta">{copy.providersMeta}</span>
                </div>
                <button
                  className="agent-directory-settings-link"
                  onClick={() => navigate(`${SETTINGS_ROUTE}?tab=providers`)}
                  type="button"
                >
                  Open in Settings
                </button>
              </div>
            </PageCard>
          </PageSection>
        </div>
      </div>
    </Panel>
  )
}
