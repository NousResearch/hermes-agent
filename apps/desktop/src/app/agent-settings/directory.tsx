import './agent-settings.css'

import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'
import { useState } from 'react'
import { useLocation, useNavigate } from 'react-router'

import { AgentOrb } from '@/components/ui/agent-orb'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { ErrorState } from '@/components/ui/error-state'
import { SearchField } from '@/components/ui/search-field'
import { useI18n } from '@/i18n'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $defaultProfileRoute } from '@/store/default-profile'
import { refreshFleetRoster } from '@/store/fleet-roster'
import { $profiles, refreshProfiles } from '@/store/profile'

import { useFleetRoster } from '../chat/sidebar/use-fleet-roster'
import { type SimplifiedAgent, useSimplifiedAgents } from '../chat/sidebar/use-simplified-agents'
import { usePageFrameCopy } from '../overlays/page-frame-copy'
import { AgentsFrameFallback } from '../overlays/page-frame-fallback'
import { PageSidebarCaption, PageSidebarList, PageSidebarPanel, PageSidebarRow } from '../overlays/page-sidebar'
import { Panel, PanelEmpty } from '../overlays/panel'
import { PageHeader } from '../redesign/page-header'
import { SETTINGS_ROUTE } from '../routes'

import { isDefaultAgent } from './default-agent'
import { agentMachine } from './landing'
import { NewAgentButton } from './new-agent-button'
/** A short roster is scanned, not searched; the field appears once the list outgrows a glance. */
const SEARCH_FROM = 9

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
    agentMachine(fallbackMachine) === agentMachine(owner)
      ? profiles.find(item => item.is_default)?.name
      : 'default'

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
          aria-label={`${agent.label} · ${agent.gateway}`}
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

/** Full-page Agents card grid (Figma 2663:15013): 2-column surface with 50px orbs, machine subtitle,
 *  plain "Default · " prefix, and trailing chevron. */
function AgentDirectoryGrid({ agents, isDefault }: Omit<AgentRowsProps, 'selected'>) {
  const { t } = useI18n()
  const navigate = useNavigate()
  const { search } = useLocation()

  return (
    <div className="agent-directory-surface">
      <div className="agent-directory-grid">
        {agents.map(agent => {
          const defaultAgent = isDefault(agent)
          const subtitle = defaultAgent ? `${t.profiles.defaultBadge} · ${agent.gateway}` : agent.gateway

          return (
            <button
              aria-label={`${agent.label} · ${agent.gateway}`}
              className="agent-directory-card"
              key={agent.id}
              onClick={() => navigate(agentTabHref(agent, search))}
              type="button"
            >
              <AgentOrb connectionId={agent.connectionId} profile={agent.profile} size={50} />
              <span className="agent-directory-card-copy">
                <span className="agent-directory-card-name">{agent.label}</span>
                <span className="agent-directory-card-meta">{subtitle}</span>
              </span>
              <Codicon aria-hidden className="agent-directory-card-chevron" name="chevron-right" />
            </button>
          )
        })}
      </div>
    </div>
  )
}

/** The Agents destination (HADESK-265 §6 / Figma 2663:15013): lands directly on the full-page
 *  2-column Agents surface; selecting an agent opens its full-page view with an Agents / breadcrumb. */
export function AgentDirectory({ onClose }: { onClose: () => void }) {
  const { t } = useI18n()
  const frame = usePageFrameCopy()
  const navigate = useNavigate()
  const [query, setQuery] = useState('')
  const { agents, isDefault, failed, retry } = useAgentRoster()

  const headerActions = (
    <div className="flex items-center gap-3">
      <Button
        onClick={() => void import('@/store/profile-share').then(mod => mod.runImportProfileFlow())}
        variant="secondary"
      >
        <Codicon name="cloud-download" />
        {t.profiles.importProfile}
      </Button>
      <NewAgentButton />
    </div>
  )

  if (failed) {
    return (
      <Panel contentClassName="agent-directory page-stage" hideClose onClose={onClose}>
        <PageHeader actions={headerActions} description={frame.agentsDescription} title={t.profiles.title} />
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
        <PageHeader actions={headerActions} description={frame.agentsDescription} title={t.profiles.title} />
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
          <section className="agent-directory-section">
            <div className="agent-directory-section-head">
              <h2>Your agents</h2>
              <span className="agent-directory-section-count">{visible.length}</span>
            </div>
            {visible.length === 0 ? (
              <PanelEmpty title={t.commandCenter.noResults} />
            ) : (
              <AgentDirectoryGrid agents={visible} isDefault={isDefault} />
            )}
          </section>
          <section className="agent-directory-section">
            <div className="agent-directory-section-head">
              <h2>All agents</h2>
            </div>
            <div className="agent-directory-surface agent-directory-shared-surface">
              <div className="agent-directory-shared-row">
                <div className="agent-directory-card-copy">
                  <span className="agent-directory-card-name">AI accounts &amp; keys</span>
                  <span className="agent-directory-card-meta">Shared by all your agents. Managed in Settings.</span>
                </div>
                {/* <button
                  className="agent-directory-settings-link"
                  onClick={() => navigate(`${SETTINGS_ROUTE}?tab=billing`)}
                  type="button"
                >
                  Open in Settings
                </button> */}
              </div>
            </div>
          </section>
        </div>
      </div>
    </Panel>
  )
}
