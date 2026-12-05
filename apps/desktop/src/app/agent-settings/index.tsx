import './agent-settings.css'

import { useStore } from '@nanostores/react'
import { useQuery, type UseQueryResult } from '@tanstack/react-query'
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { Navigate, useLocation, useNavigate } from 'react-router'

import { $apiRequestScope } from '@/api/client'
import { requestComposerFocus } from '@/app/chat/composer/focus'
import { AgentScreenThumbnail, useAgentScreen } from '@/app/chat/sidebar/portal/portal-agent-screen'
import { useBotModeLoaded } from '@/app/chat/sidebar/simplified-bot-chat-row'
import { AgentOrb } from '@/components/ui/agent-orb'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { EmptyState } from '@/components/ui/empty-state'
import { PathText } from '@/components/ui/path-text'
import { RowButton } from '@/components/ui/row-button'
import { CountSkeleton } from '@/components/ui/skeleton'
import { OverflowTip } from '@/components/ui/tooltip'
import type { CronJob, MessagingPlatformsResponse } from '@/hermes'
import { type Translations, useI18n } from '@/i18n'
import { sessionTitle } from '@/lib/chat-runtime'
import { platformStatusTone } from '@/lib/platform-status'
import { asText } from '@/lib/text'
import { formatDateTime } from '@/lib/time'
import { withTimeout } from '@/lib/with-timeout'
import { useBots } from '@/plugins/hermes-bots/i18n'
import { openRosterBot } from '@/plugins/hermes-bots/roster-actions'
import { startBotScreen } from '@/plugins/hermes-bots/screen-open'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $activeConnectionId, selectConnection } from '@/store/connections'
import { $fleetRoster } from '@/store/fleet-roster'
import { notifyError } from '@/store/notifications'
import { $activeGatewayProfile, $profiles, defaultAgentDisplayName, ensureGatewayProfile } from '@/store/profile'
import { $gatewayState } from '@/store/session'
import type { HermesConfigRecord, ProfileInfo } from '@/types/hermes'

import { useConnectorsCount, usePluginsCount } from '../capabilities/capability-counts'
import { useSkillsQuery } from '../capabilities/skills/skills-data'
import { useToolsetsQuery } from '../capabilities/toolsets/toolsets-data'
import { gatewayLabel } from '../chat/sidebar/gateway-group-model'
import { useSimplifiedAgents } from '../chat/sidebar/use-simplified-agents'
import { useHermesConfigRecord } from '../hooks/use-config-record'
import { openSession } from '../open-session'
import { Panel } from '../overlays/panel'
import { PageBreadcrumb } from '../redesign/page-breadcrumb'
import { PageHeader, PageHeaderSentinel, PageStickyBar, PageTabs, usePageStickyTitle } from '../redesign/page-header'
import { PageHero } from '../redesign/page-hero'
import { PageCard, PageSection } from '../redesign/page-section'
import { CRON_ROUTE, PROFILES_ROUTE, SETTINGS_ROUTE } from '../routes'
import { useRoutinesPageLinks, useScheduleWords } from '../routines/agent-routines'
import { getNested } from '../settings/helpers'
import { SettingsOwnerContext, settingsScopeLabel } from '../settings/profile-scope'
import type { SettingsPageProps } from '../settings/types'

import { AgentChannelWarnings } from './channel-warning'
import { useAgentSettingsCopy } from './copy'
import type { AgentRouteOwner } from './data'
import { useIsDefaultAgent } from './default-agent'
import { AgentHistory } from './history'
import type { AgentSettingsLabels } from './labels'
import { agentMachine, rememberViewedAgent } from './landing'
import { AgentOverviewActions } from './overview-actions'
import { agentOverviewQueries } from './overview-queries'
import { useAgentSettingsEditorCopy } from './settings-copy'
import { agentCapabilityCounts } from './settings-counts'
import { AgentSettingsEditor, useAgentSettingsLabels } from './settings-editor'
import {
  agentConnectorsHref,
  type AgentSettingsSection,
  isAgentConnectorsLink,
  resolveAgentSettingsSection
} from './settings-routes'

interface AgentSettingsViewProps extends SettingsPageProps {
  /** Resolved once, on entry (entry.tsx): every read, write and cache key below uses this identity. */
  owner: AgentRouteOwner
}

/** The page pins every read and write to its owner (SettingsOwnerContext, owner-scoped helpers,
 *  requestGatewayForAgent), so any agent on this window's machine renders without being activated.
 *  Another machine stays gated behind an explicit "Open agent": never silently retarget. */
export function AgentSettingsView(props: AgentSettingsViewProps) {
  const c = useAgentSettingsCopy()
  const { t } = useI18n()
  const apiScope = useStore($apiRequestScope)
  const active = useStore($activeConnectionId)
  const profile = useStore($activeGatewayProfile)
  const location = useLocation()
  const { search } = location
  const navigate = useNavigate()
  const route = location.pathname + search
  const activeRoute = useRef<string | null>(route)
  useLayoutEffect(() => {
    activeRoute.current = route

    return () => {
      activeRoute.current = null
    }
  }, [route])
  const registry = useStore($connectionsRegistry)
  const [error, setError] = useState('')
  const [opening, setOpening] = useState(false)
  const { owner } = props

  const { label, machine } = useAgentMachine(owner)
  const sameConnection = owner.connectionId === agentMachine(apiScope.connectionId ?? active)
  const ownerActive = sameConnection && profile === owner.profile

  async function activate(targetProfile = owner.profile) {
    setOpening(true)
    setError('')

    try {
      if (registry?.connections.some(item => item.id === owner.connectionId)) {
        await selectConnection(owner.connectionId, { profile: targetProfile, preserveRoute: true })
      } else if (sameConnection) {
        await ensureGatewayProfile(targetProfile)
      } else {
        throw new Error(c.unavailable)
      }

      return true
    } catch (err) {
      setError(err instanceof Error ? err.message : t.errors.genericFailure)

      return false
    } finally {
      setOpening(false)
    }
  }

  if (!sameConnection) {
    // Opening another agent swaps this window's gateway profile, so it waits for a click; the page
    // keeps its frame (the Agents panel, the agent's name) around that one action.
    return (
      <Panel contentClassName="agent-management page-stage" hideClose onClose={props.onClose}>
        <PageBreadcrumb
          items={[
            { label: t.simplifiedAgents.agents, onClick: () => navigate(PROFILES_ROUTE) },
            { label }
          ]}
          label={t.simplifiedAgents.agents}
        />
        <EmptyState
          action={
            <Button disabled={opening} onClick={() => void activate()}>
              {c.openAgent}
            </Button>
          }
          className="mt-6"
          description={error ? <span role="alert">{error}</span> : c.openAgentDescription}
          // Every machine's default agent is "Hermes": the machine badge says which one this is.
          title={
            <span className="agent-management-gated-title">
              {label}
              <MachineBadge name={machine} />
            </span>
          }
        />
      </Panel>
    )
  }

  // Captured when the rename starts (the dialog holds this render's callback): a local rename
  // retires the old name's gateway, so a window that was ON this agent reopens it under the new
  // name. An agent the window was only viewing is followed by route alone, never activated.
  const reopenAfterRename = ownerActive

  async function onProfileRenamed(name: string) {
    // Only the route that initiated the rename may follow the new owner.
    if (activeRoute.current !== route || (reopenAfterRename && !(await activate(name)))) {
      return
    }

    if (activeRoute.current !== route) {
      return
    }

    const params = new URLSearchParams(search)
    params.set('agentProfile', name)
    navigate({ pathname: location.pathname, search: `?${params}` }, { replace: true })
  }

  return (
    <SettingsOwnerContext.Provider value={owner}>
      <AgentSettingsContent
        {...props}
        // The composer shows the ACTIVE agent's model: another agent's model change must not repaint it.
        onMainModelChanged={ownerActive ? props.onMainModelChanged : undefined}
        onProfileRenamed={onProfileRenamed}
      />
    </SettingsOwnerContext.Provider>
  )
}

function Section({ title, children, onOpen }: { title: string; children: ReactNode; onOpen?: () => void }) {
  return (
    <PageSection
      className="agent-overview-section"
      title={
        onOpen ? (
          <button className="agent-overview-section-link" onClick={onOpen} type="button">
            {title}
            <Codicon name="chevron-right" />
          </button>
        ) : (
          title
        )
      }
    >
      <PageCard className="agent-overview-card">{children}</PageCard>
    </PageSection>
  )
}

/** A value that has not arrived yet: a bar in the value's slot, so the row keeps its final size. */
const pendingValue = <CountSkeleton aria-hidden className="w-10" />

/** Rows standing in for a list that is still loading, at the rows' exact geometry. */
function SkeletonRows({ count, subtitle = false }: { count: number; subtitle?: boolean }) {
  return Array.from({ length: count }, (_, index) => (
    <div aria-hidden className="agent-overview-row" key={index}>
      <span className="min-w-0 flex-1">
        <span className="block">
          <CountSkeleton className="w-32" />
        </span>
        {subtitle && (
          <span className="agent-overview-row-subtitle mt-1 block text-[length:var(--portal-type-meta-size)]">
            <CountSkeleton className="w-20" />
          </span>
        )}
      </span>
      <Codicon name="chevron-right" />
    </div>
  ))
}

/** Starting a desktop session can take a while on a cold machine; past this it is not coming. */
const START_SCREEN_TIMEOUT_MS = 60_000

/** The agent's Screen (Bot Mode: its own desktop) and where it stands; it opens the Screen, which
 *  offers to install or start one that is not running. The Screen is a tab beside the chat, so the
 *  page steps aside for it. Absent where the agent cannot have one. */
function ScreenRow({ owner, onOpened }: { owner: AgentRouteOwner; onOpened: () => void }) {
  const b = useBots()
  const { bot, tone, says, open } = useAgentScreen(owner.connectionId, owner.profile)
  // Opening waits on a route lookup: by then the page may be gone, or a second click be waiting too.
  const page = useRef({ closed: false, shown: true })
  const [starting, setStarting] = useState(false)
  const startRequest = useRef<Promise<void> | null>(null)

  useEffect(() => {
    page.current.shown = true

    return () => {
      page.current.shown = false
    }
  }, [])

  if (tone === 'unsupported' || tone === 'unavailable') {
    return null
  }

  const start = async () => {
    setStarting(true)

    // One request at a time: a press after the wait ran out waits on the one still out, it does not
    // ask the machine for a second screen.
    startRequest.current ??= startBotScreen(bot).finally(() => {
      startRequest.current = null
    })

    try {
      // A backend that never answers must not leave Start disabled for good.
      await withTimeout(startRequest.current, START_SCREEN_TIMEOUT_MS, b.bot.openReasonTimeout(owner.profile))
    } catch (error) {
      // Nobody is on the page to be told.
      if (page.current.shown) {
        notifyError(error, b.screen.heroStart)
      }
    } finally {
      setStarting(false)
    }
  }

  const opened = (did: boolean) => {
    if (did && page.current.shown && !page.current.closed) {
      page.current.closed = true
      onOpened()
    }
  }

  // A running screen shows itself: the tile says who holds it (and when its picture is stale or
  // withheld), so the row would only repeat it. It sits in a row's place, on the rows' inset.
  if (tone === 'live' || tone === 'human' || tone === 'other') {
    return (
      <div className="agent-overview-row agent-overview-screen">
        <AgentScreenThumbnail bot={bot} onOpened={() => opened(true)} />
      </div>
    )
  }

  const row = <SettingRow detail={says} onClick={() => void open().then(opened)} title={b.screen.portalTitle} />

  // A screen that is installed and off starts from here; one that is not installed is the pane's
  // business, behind the row.
  return tone === 'off' ? (
    <div className="agent-overview-screen-stopped">
      {row}
      <Button disabled={starting} onClick={() => void start()} size="sm" variant="secondary">
        {b.screen.heroStart}
      </Button>
    </div>
  ) : (
    row
  )
}

function SettingRow({
  title,
  detail,
  subtitle,
  onClick
}: {
  title: string
  detail?: ReactNode
  subtitle?: string
  onClick: () => void
}) {
  return (
    <RowButton className="agent-overview-row portal-row-bleed-hover" onClick={onClick}>
      <span className="min-w-0 flex-1">
        <span className="block truncate">{title}</span>
        {subtitle && (
          <span className="agent-overview-row-subtitle mt-1 block truncate text-[length:var(--portal-type-meta-size)] text-(--ui-text-tertiary)">
            {subtitle}
          </span>
        )}
      </span>
      <span className="max-w-[50%] truncate text-(--ui-text-tertiary)">{detail}</span>
      <Codicon name="chevron-right" />
    </RowButton>
  )
}

interface MachineBadgeProps {
  children?: ReactNode
  connected?: boolean
  name: string
}

/** The agent's machine as a chip. A long name ends in an ellipsis (agent-settings.css), and two
 *  machines that differ only at the end ("… East" / "… West") would read the same: the full name
 *  opens on hover and on keyboard focus whenever the chip is cut. */
function MachineBadge({ children, connected, name }: MachineBadgeProps) {
  return (
    <OverflowTip label={name}>
      <span className="agent-management-machine" data-connected={connected} tabIndex={0}>
        {name}
        {children}
      </span>
    </OverflowTip>
  )
}

interface AgentManagementHeaderProps {
  breadcrumb: ReactNode
  gateway: string
  onOpenChat: () => void
  owner: AgentRouteOwner
  profile?: ProfileInfo
}

function AgentManagementHeader({ breadcrumb, gateway, onOpenChat, owner, profile }: AgentManagementHeaderProps) {
  const c = useAgentSettingsCopy()
  const { t } = useI18n()
  const { generalPage } = useAgentSettingsEditorCopy()
  const connected = useStore($gatewayState) === 'open'
  const isDefault = useIsDefaultAgent(owner, profile)

  return (
    <PageHeader
      actions={
        <>
          <Button onClick={onOpenChat} size="lg">
            {c.openChat}
          </Button>
          <AgentOverviewActions owner={owner} profile={profile} />
        </>
      }
      // The machine beside the name (18563:12863): green while this window's gateway is connected.
      badge={
        <MachineBadge connected={connected} name={gateway}>
          <span className="sr-only">{connected ? c.connected : c.disconnected}</span>
        </MachineBadge>
      }
      breadcrumb={breadcrumb}
      // The page's one-line description, after the default-agent chip (HADESK-387).
      description={
        <span className="agent-management-description">
          {isDefault && <span className="agent-management-role">{generalPage.defaultAgent}</span>}
          {t.pageDescriptions.agent}
        </span>
      }
      leading={
        <AgentOrb
          className="agent-management-avatar"
          connectionId={owner.connectionId}
          profile={owner.profile}
          size={56}
        />
      }
      title={profile ? settingsScopeLabel(profile) : owner.profile}
    />
  )
}

/** The agent's machine: the roster's label (what the chat opener records) and the label the chat
 *  sidebar shows ("Hermes host"), never the raw serving address; plus the agent's own name as the
 *  Agents list shows it ("Hermes" for a default). */
function useAgentMachine(owner: AgentRouteOwner) {
  const { t } = useI18n()
  const roster = useStore($fleetRoster)
  const registry = useStore($connectionsRegistry)
  const { agents } = useSimplifiedAgents([])

  const gateway =
    roster?.sources.find(source => source.connectionId === owner.connectionId)?.label ??
    gatewayLabel(owner.connectionId, registry, t.settings.gateway.webappHostTitle)

  const agent = agents.find(
    item => item.profile === owner.profile && agentMachine(item.connectionId) === owner.connectionId
  )

  return {
    gateway,
    label: agent?.label ?? defaultAgentDisplayName(owner.profile),
    machine: agent?.gateway ?? gateway
  }
}

/** Recent activity before (or without) rows: the query asks for five, so loading reserves five and
 *  the column below never jumps when they land. */
function RecentPlaceholder({ recent }: { recent: UseQueryResult<unknown> }) {
  const c = useAgentSettingsCopy()

  return recent.isPending ? (
    <SkeletonRows count={5} subtitle />
  ) : (
    <p className="agent-overview-empty">{recent.isError ? c.unavailable : c.noSessions}</p>
  )
}

/** The agent page's URL for a tab (`panel`) and settings page; unset parts are left out. */
function agentPanelHref(owner: AgentRouteOwner, parts: Record<'page' | 'panel' | 'tab', null | string | undefined>) {
  const query = new URLSearchParams({ agentProfile: owner.profile })
  const entries = Object.entries({ connection: owner.connectionId, ...parts })

  for (const [key, value] of entries) {
    if (value) {
      query.set(key, value)
    }
  }

  return `${SETTINGS_ROUTE}?${query}`
}

/** Everything the agent page reads about its agent, each read enabled only for the tabs that
 *  show it (the settings menu counts routines and channels; History needs neither). */
function useAgentPageData(owner: AgentRouteOwner, panel: null | string) {
  const config = useHermesConfigRecord(owner)
  const skills = useSkillsQuery(owner)
  const tools = useToolsetsQuery(owner)
  const connectors = useConnectorsCount(owner)
  const plugins = usePluginsCount(owner)

  const jobs = useQuery({
    ...agentOverviewQueries.routines(owner),
    // The settings sub-nav counts routines and channels too; History needs neither.
    enabled: panel !== 'history'
  })

  const messaging = useQuery({
    ...agentOverviewQueries.messaging(owner),
    enabled: panel !== 'history'
  })

  const recent = useQuery({
    ...agentOverviewQueries.recent(owner),
    enabled: !panel
  })

  const soul = useQuery({
    ...agentOverviewQueries.soul(owner),
    enabled: !panel
  })

  return { config, connectors, jobs, messaging, plugins, recent, skills, soul, tools }
}

/** The panel whose page the trail names, if any (Overview has no sub-page). */
function agentPageSection(panel: string | undefined, params: URLSearchParams) {
  return panel === 'settings' || panel === 'capabilities' || panel === 'messaging'
    ? resolveAgentSettingsSection(params)
    : null
}

/** An agent sub-page's trail label: History, or the settings section the URL resolves to. */
function agentSubpageLabel(
  panel: string | undefined,
  section: AgentSettingsSection | null,
  labels: AgentSettingsLabels,
  copy: ReturnType<typeof useAgentSettingsCopy>,
  t: Translations
): string | null {
  if (!panel) {
    return null
  }

  if (panel === 'history') {
    return copy.history
  }

  return section ? labels[section] : t.commandCenter.settings
}

function AgentSettingsContent({
  owner,
  ...props
}: AgentSettingsViewProps & { onProfileRenamed: (name: string) => Promise<void> }) {
  const { locale, t } = useI18n()
  const c = useAgentSettingsCopy()
  const sectionLabels = useAgentSettingsLabels()
  const navigate = useNavigate()
  const { search } = useLocation()
  const botMode = useBotModeLoaded()
  const params = new URLSearchParams(search)
  const panel = params.get('panel')
  const profiles = useStore($profiles)
  const profile = profiles.find(item => item.name === owner.profile)
  const roster = useStore($fleetRoster)

  const { config, connectors, jobs, messaging, plugins, recent, skills, soul, tools } = useAgentPageData(owner, panel)
  const history = panel === 'history'

  const configText = (path: string) => asText(getNested(config.data ?? {}, path))

  const pending = (failed: boolean, loading: boolean, detail: ReactNode) =>
    failed ? c.unavailable : loading ? pendingValue : detail

  const value = (path: string) => pending(config.isError, config.isPending, configText(path) || '—')

  function openPanel(next: string | null, tab?: string, page?: string) {
    navigate(agentPanelHref(owner, { panel: next, tab, page }))
  }

  const settings = (tab: string, page?: string) => openPanel('settings', `config:${tab}`, page)
  const back = () => openPanel(null)

  const { connectionId } = owner
  const { gateway, machine } = useAgentMachine(owner)

  // The Agents destination reopens the agent this window last showed.
  useEffect(() => rememberViewedAgent(owner), [owner])

  const failed =
    [config, skills, tools, jobs, messaging, recent, soul].some(query => query.isError) ||
    connectors.failed ||
    plugins.failed

  // The endpoint backfills pinned sessions on each page; render each session once.
  const sessions = useMemo(() => {
    const unique = new Map(recent.data?.sessions.map(session => [session.id, session]))

    return [...unique.values()].filter(session => !session.hidden && !session.archived)
  }, [recent.data])

  const selectedTab = history ? 'history' : panel ? 'settings' : 'overview'

  const counts = agentCapabilityCounts({
    connectors: connectors.value,
    plugins: plugins.value,
    jobs: jobs.data,
    messaging: messaging.data,
    skills: skills.data,
    tools: tools.data
  })

  function openChat() {
    // Dismiss the management route before the canonical opener owns navigation.
    props.onClose()
    void openRosterBot({
      name: owner.profile,
      connectionId,
      connectionLabel: gateway,
      targetProfile:
        roster?.agents.find(agent => agent.connectionId === connectionId && agent.profile === owner.profile)
          ?.targetProfile || owner.profile,
      sourceScoped: true
    })
    requestComposerFocus()
  }
  const sessionRows = sessions.map(session => (
    <SettingRow
      key={session.id}
      onClick={() => {
        props.onClose()
        openSession(session.id, navigate, 'in-place', {
          workspaceMode: 'sessions',
          ownerRoute: { connectionId, profile: owner.profile }
        })
      }}
      subtitle={session.last_active ? formatDateTime(new Date(session.last_active * 1000), locale) : undefined}
      title={sessionTitle(session)}
    />
  ))

  const emptySessions = <RecentPlaceholder recent={recent} />

  // The whole agent stage scrolls as one page: the header leaves, the tab bar stays. The sentinel
  // after the header tells the bar when to carry the compact agent name.
  const [scrollNode, setScrollNode] = useState<HTMLDivElement | null>(null)
  const [sentinelNode, setSentinelNode] = useState<HTMLDivElement | null>(null)
  const titleCollapsed = usePageStickyTitle(scrollNode, sentinelNode)
  const agentName = settingsScopeLabel(profile ?? { name: owner.profile })
  // A panel that is not the Overview is one of the agent page's sub-pages: its name is the trail's
  // last step (HADESK-387). ``sectionLabels`` names the settings section the URL resolves to.
  const settingsSection = agentPageSection(panel ?? undefined, params)
  const subpageLabel = agentSubpageLabel(panel ?? undefined, settingsSection, sectionLabels, c, t)
  const agentBreadcrumb = (
    <PageBreadcrumb
      items={[
        { label: t.simplifiedAgents.agents, onClick: () => navigate(PROFILES_ROUTE) },
        subpageLabel ? { label: agentName, onClick: () => openPanel(null) } : { label: agentName },
        ...(subpageLabel ? [{ label: subpageLabel }] : [])
      ]}
      label={t.simplifiedAgents.agents}
    />
  )

  // An old link to the Connectors page this agent's settings had.
  if (isAgentConnectorsLink(params)) {
    return <Navigate replace to={agentConnectorsHref(owner)} />
  }

  return (
    <Panel contentClassName="agent-management page-stage" hideClose onClose={props.onClose}>
      <div className="agent-page-scroll" data-slot="page-scroll" ref={setScrollNode}>
        {/* The tide artwork starts the single scroller, so it leaves with the title instead of
            staying pinned behind a header that does. */}
        <PageHero art="tide" />
        <AgentManagementHeader
          breadcrumb={agentBreadcrumb}
          gateway={machine}
          onOpenChat={openChat}
          owner={owner}
          profile={profile}
        />
        <PageHeaderSentinel ref={setSentinelNode} />
        <PageStickyBar
          showTitle={titleCollapsed}
          tabs={
            <PageTabs
              label={t.simplifiedAgents.settings}
              onChange={id => openPanel(id === 'overview' ? null : id)}
              tabs={[
                { id: 'overview', label: c.overview },
                { id: 'history', label: c.history },
                { id: 'settings', label: t.commandCenter.settings }
              ]}
              value={selectedTab}
            />
          }
          title={agentName}
        />
        {history ? (
          <AgentHistory key={JSON.stringify(owner)} onClose={props.onClose} owner={owner} />
        ) : panel === 'settings' || panel === 'capabilities' || panel === 'messaging' ? (
          <div className="agent-management-editor">
            <AgentSettingsEditor {...props} counts={counts} onClose={back} owner={owner} />
          </div>
        ) : (
          <div className="agent-management-scroll">
            {failed && (
              <div className="agent-management-error" role="alert">
                <span>{c.unavailable}</span>
                <Button
                  onClick={() => {
                    void Promise.all([
                      config.refetch(),
                      skills.refetch(),
                      tools.refetch(),
                      jobs.refetch(),
                      messaging.refetch(),
                      recent.refetch(),
                      soul.refetch()
                    ])
                    connectors.retry()
                    plugins.retry()
                  }}
                  variant="secondary"
                >
                  {c.retry}
                </Button>
              </div>
            )}
            <AgentChannelWarnings messaging={messaging.data} />
            <div className="agent-overview-grid">
              <div className="agent-overview-column">
                <AgentInstructions
                  content={soul.data?.content}
                  loading={soul.isPending}
                  onOpen={() => openPanel('settings', 'agent:instructions')}
                  path={profile?.path}
                  status={soul.isError ? c.unavailable : t.profiles.notSet}
                />
                <AgentBehavior
                  config={config}
                  model={value(configText('model.default') ? 'model.default' : 'model')}
                  onOpenProviders={() => openPanel('settings', 'agent:providers')}
                  onSettings={settings}
                  value={value}
                />
                <Section onOpen={() => openPanel('capabilities')} title={c.capabilities}>
                  {/* One count per capability, the same number the settings menu shows (settings-counts.ts). */}
                  <SettingRow
                    detail={pending(tools.isError, tools.isPending, counts.tools?.toolsets)}
                    onClick={() => openPanel('capabilities', 'toolsets')}
                    title={c.tools}
                  />
                  <SettingRow
                    detail={pending(skills.isError, skills.isPending, counts.skills)}
                    onClick={() => openPanel('capabilities', 'skills')}
                    title={c.skills}
                  />
                  <SettingRow
                    detail={pending(connectors.failed, counts.connectors === undefined, counts.connectors)}
                    // Connectors are set up on Capabilities, not in an agent's settings: there, for this agent.
                    onClick={() => navigate(agentConnectorsHref(owner))}
                    title={c.connectors}
                  />
                  <SettingRow
                    detail={pending(plugins.failed, counts.nav.plugins === undefined, counts.nav.plugins)}
                    onClick={() => openPanel('capabilities', 'plugins')}
                    title={t.skills.tabPlugins}
                  />
                  <SettingRow
                    detail={pending(jobs.isError, jobs.isPending, counts.nav.schedules)}
                    onClick={() => navigate(CRON_ROUTE)}
                    title={t.cron.title}
                  />
                  {botMode && <ScreenRow onOpened={props.onClose} owner={owner} />}
                </Section>
                <AgentRoutines jobs={jobs} owner={owner} />
              </div>
              <div className="agent-overview-column">
                <AgentChannels messaging={messaging} onOpen={() => openPanel('messaging')}>
                  <SettingRow detail={value('tts.provider')} onClick={() => settings('voice')} title={c.voice} />
                </AgentChannels>
                <Section onOpen={() => settings('safety')} title={c.approvals}>
                  <SettingRow
                    detail={value('approvals.mode')}
                    onClick={() => settings('safety', 'approvals')}
                    title={c.approvalMode}
                  />
                </Section>
                <Section onOpen={() => openPanel('history')} title={c.recent}>
                  {sessionRows.length ? sessionRows : emptySessions}
                  <div className="agent-overview-footer">
                    <Button onClick={() => openPanel('history')} variant="textStrong">
                      {c.viewHistory}
                    </Button>
                  </div>
                </Section>
              </div>
            </div>
          </div>
        )}
      </div>
    </Panel>
  )
}

interface AgentInstructionsProps {
  content?: string
  loading: boolean
  path?: string
  status: ReactNode
  onOpen: () => void
}

function AgentInstructions({ content, loading, path, status, onOpen }: AgentInstructionsProps) {
  const { t } = useI18n()
  const c = useAgentSettingsCopy()

  return (
    <Section onOpen={onOpen} title={c.instructions}>
      <button className="agent-instructions-preview portal-row-bleed-hover" onClick={onOpen} type="button">
        {loading ? (
          // The preview clamps to three lines; hold all three while SOUL.md loads.
          <p aria-hidden className="agent-instructions-skeleton">
            <CountSkeleton className="w-full" />
            <CountSkeleton className="w-full" />
            <CountSkeleton className="w-2/3" />
          </p>
        ) : (
          <p>{content || status}</p>
        )}
        <span className="agent-instructions-source">
          <span className="agent-instructions-path">
            SOUL.md
            {path && (
              <>
                <span aria-hidden>·</span>
                <PathText path={path} />
              </>
            )}
          </span>
          <span className="agent-instructions-edit">
            {t.preview.edit}
            <Codicon aria-hidden name="chevron-right" size="0.875rem" />
          </span>
        </span>
      </button>
    </Section>
  )
}

interface AgentRoutinesProps {
  jobs: UseQueryResult<CronJob[]>
  owner: AgentRouteOwner
}

/** The overview's routines, read only: each opens on the Routines page, where routines are created and
 *  changed, and New routine starts one there for this agent. */
function AgentRoutines({ jobs, owner }: AgentRoutinesProps) {
  const { t } = useI18n()
  const c = useAgentSettingsCopy()
  const links = useRoutinesPageLinks(owner)
  const schedule = useScheduleWords()

  return (
    <div>
      <Section title={t.cron.title}>
        {jobs.data?.map(job => (
          <SettingRow detail={schedule(job)} key={job.id} onClick={() => links.open(job)} title={job.name || job.id} />
        ))}
        {jobs.isPending ? (
          <SkeletonRows count={1} />
        ) : (
          !jobs.data?.length && (
            <p className="agent-overview-empty">{jobs.isError ? c.unavailable : t.cron.emptyTitleNew}</p>
          )
        )}
        <div className="agent-overview-footer">
          <Button onClick={links.create} variant="textStrong">
            <Codicon name="add" />
            {t.cron.newCron}
          </Button>
        </div>
      </Section>
    </div>
  )
}

interface AgentChannelsProps {
  messaging: UseQueryResult<MessagingPlatformsResponse>
  onOpen: () => void
  children: ReactNode
}

/** Messaging status stays owner-scoped; the caller supplies the separate voice setting. */
function AgentChannels({ messaging, onOpen, children }: AgentChannelsProps) {
  const { t } = useI18n()
  const c = useAgentSettingsCopy()

  return (
    <Section onOpen={onOpen} title={c.channels}>
      {(messaging.data?.platforms ?? [])
        .filter(platform => platform.id === 'telegram' || platform.id === 'discord' || platform.configured)
        .map(platform => (
          <SettingRow
            detail={
              platform.state === 'connected' ? (
                <span className="agent-channel-status" data-tone="connected">
                  {c.connected}
                </span>
              ) : platform.configured && platform.enabled && ['bad', 'warn'].includes(platformStatusTone(platform)) ? (
                <span className="agent-channel-status" data-tone="disconnected">
                  {c.disconnected}
                </span>
              ) : platform.configured ? (
                c.configured
              ) : (
                <span className="agent-channel-status" data-tone="disconnected">
                  {c.disconnected}
                </span>
              )
            }
            key={platform.id}
            onClick={onOpen}
            title={platform.name}
          />
        ))}
      {/* Telegram and Discord are always listed, so loading holds their two rows. */}
      {messaging.isPending && <SkeletonRows count={2} />}
      {messaging.isError && <SettingRow detail={c.unavailable} onClick={onOpen} title={c.connections} />}
      {children}
    </Section>
  )
}

interface AgentBehaviorProps {
  config: UseQueryResult<HermesConfigRecord>
  model: ReactNode
  value: (path: string) => ReactNode
  onOpenProviders: () => void
  onSettings: (tab: string, page?: string) => void
}

function AgentBehavior({ config, model, value, onOpenProviders, onSettings }: AgentBehaviorProps) {
  const c = useAgentSettingsCopy()
  const editor = useAgentSettingsEditorCopy()
  const fallbacks = getNested(config.data ?? {}, 'fallback_providers')

  return (
    <Section onOpen={() => onSettings('model')} title={c.behavior}>
      <SettingRow detail={model} onClick={() => onSettings('model', 'main')} title={c.model} />
      <SettingRow
        detail={
          config.isError
            ? c.unavailable
            : config.isPending
              ? pendingValue
              : Array.isArray(fallbacks)
                ? fallbacks.length
                : '—'
        }
        onClick={() => onSettings('model', 'fallbacks')}
        title={c.fallbacks}
      />
      <SettingRow onClick={onOpenProviders} title={editor.providers} />
      <SettingRow detail={value('memory.provider')} onClick={() => onSettings('memory')} title={c.memory} />
    </Section>
  )
}
