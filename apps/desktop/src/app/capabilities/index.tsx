import './ui/page.css'

import { useStore } from '@nanostores/react'
import type * as React from 'react'
import { Suspense, useCallback, useEffect, useMemo, useState } from 'react'
import { Link, useNavigate } from 'react-router'

import { PageLoader } from '@/components/page-loader'
import { Button } from '@/components/ui/button'
import { type Translations, useI18n } from '@/i18n'
import { brandMarketName } from '@/lib/branding'
import { lazyView } from '@/lib/lazy-view'
import { queryClient } from '@/lib/query-client'
import { invalidateSlashCompletions } from '@/lib/slash-completion-cache'
import { useStoreSelector } from '@/lib/use-session-slice'
import { $gateway, activeGatewayConnectionId } from '@/store/gateway'
import { OFFICIAL_SKILLS_KEY } from '@/store/hub-actions'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import { $capabilitiesManagedPerAgent } from '@/store/shell-policy'
import { usePortalShell } from '@/store/shell-variant'

import { useRefreshHotkey } from '../hooks/use-refresh-hotkey'
import { useRouteEnumParam } from '../hooks/use-route-enum-param'
import { PanelEmpty } from '../overlays/panel'
import { PageSearchShell, type PageShellTab } from '../page-search-shell'
import { MessagingView } from '../page-views'
import { SETTINGS_ROUTE } from '../routes'
import { SettingsOwnerContext, useSettingsOwner } from '../settings/profile-scope'
import type { SetStatusbarItemGroup } from '../shell/statusbar-controls'

import { useMarketAgentCount, useMarketTarget } from './agents/use-market-receipts'
import { type CapabilityCount, useConnectorsCount, useMessagingCount, usePluginsCount } from './capability-counts'
import { syncCatalogArcs } from './catalog/catalog-arc'
import { prefetchCatalogWhenIdle } from './catalog/catalog-data'
import { CatalogSkeleton } from './catalog/catalog-skeleton'
import { ConnectorsTab } from './connectors/connectors-tab'
import { type ConnectionsCopy, useConnectionsCopy } from './connectors/redesign/connections-copy'
import { capabilitiesPageDescription, useCapabilitiesPageCopy } from './page-copy'
import { PluginsTab } from './plugins/plugins-tab'
import {
  type CapabilityScope,
  CapabilityScopeSelector,
  profileScopeConnectionId,
  useCapabilityScope
} from './scope-selector'
import { SKILLS_QUERY_KEY, useSkillsQuery } from './skills/skills-data'
import { SkillsTab } from './skills/skills-tab'
import { AgentToolsets } from './toolsets/agent-toolsets'
import { refreshToolCalls } from './toolsets/tool-calls'
import { TOOLSETS_QUERY_KEY, toolsetSearchTerms, useToolsetsQuery, visibleToolsetCount } from './toolsets/toolsets-data'
import { ToolsetsTab } from './toolsets/toolsets-tab'
import { AgentCapabilitySkeleton } from './ui/agent-capability'
import { CapabilitySearch } from './ui/capability-search'

// Skills Hub browsing lives inside the Skills tab. Legacy `?tab=hub` links resolve to
// 'skills' through the tab aliases below, while a bare page opens on Plugins.
const CAPABILITY_MODES = ['plugins', 'skills', 'connectors', 'toolsets'] as const

// The redesign splits today's Capabilities page in two: Connections owns apps and messaging,
// Hermes Market adds agent discovery alongside the existing Plugins and Skills deep links.
const CONNECTIONS_MODES = ['connectors', 'messaging'] as const
const CAPABILITIES_MODES = ['plugins', 'skills'] as const
const MARKET_MODES = ['plugins', 'agents', 'skills'] as const
/** Old Hub links named the Skills tab; a bare `?tab=` value is not in `values`, so map it here. */
const CAPABILITY_TAB_ALIASES = { hub: 'skills' } as const

type CapabilityMode = (typeof CAPABILITY_MODES)[number] | (typeof CONNECTIONS_MODES)[number] | 'agents'
type CapabilitySurface = 'all' | 'capabilities' | 'connections'
interface CapabilitiesViewProps extends React.ComponentProps<'section'> {
  setStatusbarItemGroup?: SetStatusbarItemGroup
  /** Which half of the inventory this page shows in the redesign. Unset keeps classic's single
   *  every-tab surface (embedded editors and plugins); the routed pages pass their own half. */
  surface?: CapabilitySurface
  /** Embedded mode (plugin dialogs — e.g. Bot Mode's Advanced section): tab
   *  state lives in local React state instead of the route's `?tab=` param,
   *  so an embedding dialog never fights the page router. */
  embedded?: boolean
  /** Agent settings owns the navigation when a single capability is embedded. */
  fixedMode?: Exclude<CapabilityMode, 'agents'>
  /** The agent's own settings page: its Plugins list is what the agent has installed, with no
   *  library and no way to install. Dialogs that pin an agent do not ask for this. */
  installedPluginsOnly?: boolean
  /** Pin the WHOLE view to one profile: the scope selector is hidden and
   *  every tab reads/writes THAT profile. This is the plugin door — Bot Mode
   *  renders the real Capabilities surface pinned to a bot. */
  fixedProfile?: string
  /** Pin the view to a REGISTERED gateway connection alongside `fixedProfile`:
   *  every read/write routes to that machine's backend instead of the active
   *  gateway. `''`/`'local'` mean the local pool. This is Bot Mode's
   *  remote-target door — a bot living on another registered gateway gets the
   *  live surface pointed at ITS backend. Ignored without `fixedProfile`. */
  fixedConnection?: string
}

/** The Capabilities page SHELL: tab selection, the search header, the profile /
 *  connection scope, the refresh hotkey, and the dispatch to one tab component
 *  per tab. Each tab owns its list, detail pane and writes; the two installed
 *  lists are fetched here because the tab pills count them for the tab the user
 *  is NOT on. */
export function CapabilitiesView({
  embedded = false,
  installedPluginsOnly = false,
  fixedConnection,
  fixedProfile,
  fixedMode,
  setStatusbarItemGroup: _setStatusbarItemGroup,
  surface: requestedSurface,
  ...props
}: CapabilitiesViewProps) {
  const { t } = useI18n()
  const redesign = usePortalShell()
  const presentation = capabilitiesPresentation(redesign, embedded, Boolean(fixedProfile), installedPluginsOnly)
  const agentControls = !useStore($capabilitiesManagedPerAgent) || Boolean(fixedProfile)
  const surface = requestedSurface ?? 'all'
  const modes = capabilityModes(redesign, Boolean(fixedProfile), surface, embedded)
  const [selectedMode, setMode] = useSelectedMode(modes, embedded)
  const mode = fixedMode ?? selectedMode
  const connCopy = useConnectionsCopy()
  const gateway = useStoreSelector($gateway, g => (mode === 'connectors' ? g : null))
  const reloadsOwnerChat = useReloadsOwnerChat()

  const [query, setQuery] = useState('')
  const [connectorsSubview, setConnectorsSubview] = useState(false)
  // A category page owns the shell's header (HADESK-387); it belongs to the tab it was opened on.
  const [catalogDrilldown, setCatalogDrilldown] = useState(false)

  // A drill-down belongs to the tab it was opened on; leaving Connectors forgets it.
  useEffect(() => {
    if (mode !== 'connectors') {
      setConnectorsSubview(false)
    }
  }, [mode])

  const scope = useCapabilityScope({ fixedConnection, fixedProfile })

  // A scope switch remounts the tab's browser: the shell must not keep hiding its header.
  useEffect(() => {
    setCatalogDrilldown(false)
  }, [mode, scope.key])

  const pluginsReachable = usePluginsReachable(scope)

  const { agentSettingsHref, openAgentSettings } = useCapabilityAgentSettings(scope, mode)

  // The agent's switches are not on this page: its settings are one inline link in the description
  // (HADESK-336), not a control in either row of the tab header.
  const pageCopy = useCapabilitiesPageCopy(mode === 'connectors')
  const pageDescription =
    pageCopy.beforeAgentSettings === undefined ? (
      pageCopy.what
    ) : (
      <>
        {pageCopy.what}
        {pageCopy.beforeAgentSettings}
        <Link className="page-description-link" to={agentSettingsHref}>
          {t.skills.openAgentSettings}
        </Link>
        {pageCopy.afterAgentSettings}
      </>
    )

  // Only fetch installed Skills / Tools lists when the active surface includes those tabs.
  const wantsSkills = modes.includes('skills')
  const wantsToolsets = modes.includes('toolsets')
  const wantsPlugins = modes.includes('plugins')
  const { data: skills, isError: skillsFailed, error: skillsError } = useSkillsQuery(scope.profile, wantsSkills)
  const { data: toolsets, isError: toolsetsFailed } = useToolsetsQuery(scope.profile, wantsToolsets)
  const refreshCapabilities = useCallback(async () => {
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: SKILLS_QUERY_KEY }),
      queryClient.invalidateQueries({ queryKey: TOOLSETS_QUERY_KEY }),
      queryClient.invalidateQueries({ queryKey: OFFICIAL_SKILLS_KEY })
    ])

    invalidateSlashCompletions()

    void refreshToolCalls(scope.profile)
  }, [scope.profile])

  useRefreshHotkey(refreshCapabilities)

  // Plugins is small enough to warm from a sibling tab when this surface actually carries Plugins.
  usePluginCatalogWarmup(mode, presentation.installedPlugins || !wantsPlugins)
  // The redesign's cards are flat portal surfaces (catalog.css); only Classic runs the sweep.
  useEffect(() => syncCatalogArcs(!redesign), [redesign])

  // Rotating placeholder nudges from the user's own data — teach that search
  // understands tool names, not just titles.
  const toolsetHints = useMemo(
    () => (toolsets?.length ? toolsetSearchTerms(toolsets).map(term => t.common.tryHint(term)) : undefined),
    [t, toolsets]
  )

  // Preserve explicit `'local'` pins so selecting a local agent while a remote gateway is active
  // never falls back to the ambient remote connection (see api/client.ts `capabilityScoped`).
  const messagingConnectionId = profileScopeConnectionId(scope.profile) ?? undefined
  const messagingProfile = typeof scope.profile === 'string' ? scope.profile : (scope.profile?.profile ?? 'default')
  const messagingOwner = useMemo(
    () => ({ connectionId: messagingConnectionId, profile: messagingProfile }),
    [messagingConnectionId, messagingProfile]
  )
  // MCP and Plugins load independently of the installed Skills/Tools lists.
  const pending = mode === 'toolsets' && !(skills && toolsets)
  const redesignedInventory = presentation.inventoryFrame

  const tabContent = {
    agents: () => (
      <Suspense fallback={<PageLoader label={t.common.loading} />}>
        <AgentsTab scope={scope} />
      </Suspense>
    ),
    // The gateway instance backs ONLY the live `reload.mcp` RPC, and it is the
    // ACTIVE gateway's socket — for a scope pinned to a different backend that
    // (config edits still apply on that backend's next session).
    connectors: () => (
      // Connectors are switched here in both shells: in the redesign this page is the only place
      // they are managed (an agent's settings have no Connectors page), for the agent in its header.
      <ConnectorsTab
        agentControls={!scope.resolving}
        agentLayout={presentation.agentLayout}
        gateway={scope.crossBackend || !reloadsOwnerChat ? null : gateway}
        key={`connectors-${scope.key}`}
        onSubviewChange={setConnectorsSubview}
        ownerLabel={inventoryOwnerLabel(presentation, scope)}
        profile={scope.profile}
        redesignLayout={redesignedInventory}
      />
    ),
    messaging: () => (
      <SettingsOwnerContext.Provider value={messagingOwner}>
        <Suspense fallback={null}>
          <MessagingView embedded />
        </Suspense>
      </SettingsOwnerContext.Provider>
    ),
    plugins: () =>
      redesign && !pluginsReachable ? (
        <PluginsElsewhere onOpenAgentSettings={openAgentSettings} />
      ) : (
        <PluginsTab
          agentControls={agentControls}
          agentLayout={presentation.agentLayout}
          drilldownActive={catalogDrilldown}
          installedOnly={presentation.installedPlugins}
          key={`plugins-${scope.key}`}
          onDrilldownChange={setCatalogDrilldown}
          onQueryChange={setQuery}
          profile={scope.profile}
          query={query}
          scopeLabel={scope.label}
          scopeSelector={pluginsScopeSelector(agentControls, scope)}
        />
      ),
    skills: () => (
      <SkillsTab
        agentControls={agentControls}
        agentLayout={presentation.agentLayout}
        drilldownActive={catalogDrilldown}
        installedError={skillsError}
        installedPending={!skills || skillsFailed}
        key={`skills-${scope.key}`}
        onDrilldownChange={setCatalogDrilldown}
        onQueryChange={setQuery}
        onRefresh={() => void refreshCapabilities()}
        profile={scope.profile}
        query={query}
        skills={skills ?? []}
      />
    ),
    toolsets: () =>
      presentation.agentLayout ? (
        <AgentToolsets
          key={`toolsets-${scope.key}`}
          onQueryChange={setQuery}
          profile={scope.profile}
          query={query}
          toolsets={toolsets ?? []}
        />
      ) : (
        <ToolsetsTab
          hints={toolsetHints}
          key={`toolsets-${scope.key}`}
          onQueryChange={setQuery}
          profile={scope.profile}
          query={query}
          toolsets={toolsets ?? []}
        />
      )
  } satisfies Record<CapabilityMode, () => React.ReactNode>

  // The redesigned inventory names Connectors "Connections"; its own page owns the title, and a
  // category See-All or an app's Tools page owns the header entirely while open.
  const { drilldown: connectorsDrilldown, frame: connectorsFrame } = connectorsShellState(
    redesignedInventory,
    surface === 'connections',
    mode,
    connectorsSubview
  )
  const meta = capabilitiesShellMeta({
    catalogDrilldown,
    connCopy,
    connectorsDrilldown,
    connectorsFrame,
    connectorsLabel: redesignedInventory ? connCopy.page.appsTab : undefined,
    description: mode === 'agents' ? <AgentsDescription scope={scope} /> : pageDescription,
    fixedMode,
    modes,
    presentation,
    skills,
    t,
    toolsets
  })

  const {
    header: pageHeaderActions,
    secondary: secondaryAction,
    trailing: searchTrailingAction
  } = capabilitiesHeaderActions(presentation, mode, scope, agentControls)

  const shellProps: React.ComponentProps<typeof PageSearchShell> & { 'data-capabilities-v2'?: true } = {
    ...props,
    activeTab: mode,
    'data-capabilities-v2': presentation.pageFrame || undefined,
    hideHeader: meta.hideHeader,
    onTabChange: id => setMode(id as CapabilityMode),
    pageActions: pageHeaderActions,
    pageDescription: meta.pageDescription,
    pageTitle: meta.pageTitle,
    // Each tab supplies its own search and toolbar.
    searchHidden: true,
    searchTrailingAction,
    secondaryAction,
    tabs: meta.tabs,
    tabsAlign: 'start',
    children: (
      <CapabilitiesBody agentLayout={presentation.agentLayout}>
        <CapabilityLoadGate
          error={skillsError}
          failed={mode !== 'messaging' && (skillsFailed || toolsetsFailed)}
          onRefresh={refreshCapabilities}
          pending={pending}
          skeleton={capabilitiesSkeleton(presentation, query, setQuery)}
        >
          {tabContent[mode]()}
        </CapabilityLoadGate>
      </CapabilitiesBody>
    )
  }

  return presentation.pageFrame ? (
    <CountedCapabilitiesShell
      {...shellProps}
      pluginsReachable={pluginsReachable}
      providerApps={redesignedInventory && !presentation.agentLayout}
      scope={scope}
    />
  ) : (
    <PageSearchShell {...shellProps} />
  )
}

function AgentsDescription({ scope }: { scope: CapabilityScope }) {
  const { locale } = useI18n()
  const { remoteName } = useMarketTarget(scope)
  const [, , , agents, thisDevice] = capabilitiesPageDescription(locale)

  return agents(remoteName ?? thisDevice)
}

interface CountedCapabilitiesShellProps extends React.ComponentProps<typeof PageSearchShell> {
  scope: CapabilityScope
  pluginsReachable: boolean
  /** The Connections page lists model provider apps (ChatGPT); its Apps count includes them. */
  providerApps: boolean
}

/** The redesigned page also counts installed agents, plugins and connections; `null` reserves a
 *  count still loading. Their reads mount with this frame only, so classic and embedded views,
 *  which show no such counts, never fetch them. */
function CountedCapabilitiesShell({
  pluginsReachable,
  providerApps,
  scope,
  tabs,
  ...props
}: CountedCapabilitiesShellProps) {
  const hasAgentsTab = Boolean(tabs?.some(tab => tab.id === 'agents'))
  const hasPluginsTab = Boolean(tabs?.some(tab => tab.id === 'plugins'))
  const hasConnectorsTab = Boolean(tabs?.some(tab => tab.id === 'connectors'))
  const hasMessagingTab = Boolean(tabs?.some(tab => tab.id === 'messaging'))
  const agents = useMarketAgentCount(scope, hasAgentsTab)
  const plugins = usePluginsCount(scope.profile, pluginsReachable && hasPluginsTab)
  const connectors = useConnectorsCount(scope.profile, hasConnectorsTab, providerApps)
  const messaging = useMessagingCount(scope.profile, hasMessagingTab)
  const counts: Partial<Record<string, CapabilityCount>> = {
    ...(hasAgentsTab && { agents }),
    ...(hasConnectorsTab && { connectors }),
    ...(hasMessagingTab && { messaging }),
    ...(pluginsReachable && hasPluginsTab && { plugins })
  }
  const counted = tabs?.map((tab): PageShellTab => {
    const count = counts[tab.id]

    return count ? { ...tab, meta: count.failed ? undefined : (count.value ?? null) } : tab
  })

  return <PageSearchShell {...props} tabs={counted} />
}

interface ToolsetsSkeletonProps {
  agentLayout: boolean
  query: string
  onQueryChange: (query: string) => void
}

/** The Tools tab's first paint while its lists load (redesign): an agent's sections, or the library's
 *  live search over its shelves. */
function ToolsetsSkeleton({ agentLayout, query, onQueryChange }: ToolsetsSkeletonProps) {
  const { t } = useI18n()

  if (agentLayout) {
    return <AgentCapabilitySkeleton />
  }

  return (
    <div className="flex h-full min-h-0 flex-col">
      <header className="catalog-search-header shrink-0">
        <CapabilitySearch
          onChange={onQueryChange}
          placeholder={t.skills.searchToolsets}
          scope={t.skills.tabToolsets}
          value={query}
        />
      </header>
      <CatalogSkeleton />
    </div>
  )
}

interface CapabilitiesPresentation {
  /** The redesigned page frame (catalog hero art, v2 card layout). */
  pageFrame: boolean
  /** A routed page with its own H1 rather than a surface embedded in another page. */
  pageTitle: boolean
  /** One agent's enablement editor (agent settings, Bot Mode) rather than the inventory. */
  agentLayout: boolean
  /** The redesigned inventory proper: the page frame, not an agent's editor. */
  inventoryFrame: boolean
  /** The agent's own settings page lists only the plugins it has installed, and says so itself
   *  (`installedPluginsOnly`). A dialog that pins the same layout (creating or editing a bot) does
   *  not, and keeps the library and its ways in. */
  installedPlugins: boolean
  /** Classic keeps the scope selector beside the header search. */
  headerScope: boolean
}

/** One place derives how this view presents itself from the shell, embedding and pinning. */
function capabilitiesPresentation(
  redesign: boolean,
  embedded: boolean,
  pinned: boolean,
  installedPluginsOnly: boolean
): CapabilitiesPresentation {
  const pageFrame = redesign && !embedded
  const agentLayout = redesign && pinned

  return {
    pageFrame,
    pageTitle: !embedded && !(redesign && pinned),
    agentLayout,
    inventoryFrame: pageFrame && !agentLayout,
    installedPlugins: agentLayout && installedPluginsOnly,
    headerScope: !redesign
  }
}

// Feature-detection flag for plugins (Bot Mode): TRUE means this build's
// CapabilitiesView routes `fixedConnection` to the pinned connection's backend.
// Older builds export CapabilitiesView WITHOUT the prop — passing it there would
// silently read/write the ACTIVE gateway under the remote bot's profile name,
// which is exactly the wrong-machine bug the prop exists to prevent. A static
// property is probe-able without rendering.
CapabilitiesView.supportsFixedConnection = true as const

interface CapabilityLoadGateProps {
  /** The redesign's first paint while the lists load: the tab's frame, not a spinner. */
  skeleton?: React.ReactNode
  pending: boolean
  failed: boolean
  error: unknown
  onRefresh: () => Promise<void>
  children: React.ReactNode
}

function CapabilityLoadGate({ pending, failed, error, onRefresh, skeleton, children }: CapabilityLoadGateProps) {
  const { t } = useI18n()

  if (!pending) {
    return children
  }

  if (!failed) {
    return skeleton ?? <PageLoader label={t.skills.loading} />
  }

  return (
    <PanelEmpty
      action={
        <Button onClick={() => void onRefresh()} size="sm">
          {t.skills.refresh}
        </Button>
      }
      description={error instanceof Error ? error.message : undefined}
      icon="error"
      title={t.skills.skillsLoadFailed}
    />
  )
}

/** Keep the inventory's hand-off pinned to the same owner as its queries. */
/** The redesign's stand-in for a scope whose plugins this window cannot reach. Classic always
 *  lists them, as it always has. */
function PluginsElsewhere({ onOpenAgentSettings }: { onOpenAgentSettings: () => void }) {
  const { t } = useI18n()

  return (
    <div className="grid justify-items-start gap-3 p-5">
      <p>{t.skills.remotePluginHint}</p>
      <Button onClick={onOpenAgentSettings}>{t.skills.openAgentSettings}</Button>
    </div>
  )
}

/** The inventory's header owns the scope; an agent's own Plugins column names it. */
function pluginsScopeSelector(agentControls: boolean, scope: CapabilityScope) {
  return agentControls && scope.options.length > 1 ? <CapabilityScopeSelector compact scope={scope} /> : undefined
}

/** `reload.mcp` reloads the window's chat, which is the ACTIVE agent's: an agent page showing
 *  another agent leaves its MCP edits to that agent's next session instead. */
function useReloadsOwnerChat(): boolean {
  const owner = useSettingsOwner()
  const activeProfile = useStore($activeGatewayProfile)

  return !owner || normalizeProfileKey(owner.profile) === normalizeProfileKey(activeProfile)
}

/** The modes the page addresses. An agent's own settings pin this view to that agent and address
 *  every mode, Tools included; classic keeps its single page. The redesign's two pages each own
 *  one half. */
const capabilityModes = (
  redesign: boolean,
  pinned: boolean,
  surface: CapabilitySurface,
  embedded: boolean
): readonly CapabilityMode[] => {
  if (pinned) {
    return CAPABILITY_MODES
  }

  if (!redesign || surface === 'all') {
    return CAPABILITY_MODES
  }

  if (surface === 'connections') {
    return CONNECTIONS_MODES
  }

  return embedded ? CAPABILITIES_MODES : MARKET_MODES
}

/** The redesigned Connections destination: today's connector surface, with Messaging beside it. */
export function ConnectionsView(props: CapabilitiesViewProps) {
  return <CapabilitiesView {...props} surface="connections" />
}

/** The Connectors tab's drill-down owns the page header; both the frame and its state derive here. */
function connectorsShellState(
  inventoryFrame: boolean,
  connectionsPage: boolean,
  mode: CapabilityMode,
  subview: boolean
): { drilldown: boolean; frame: boolean } {
  const frame = inventoryFrame && (connectionsPage || mode === 'connectors')

  return { drilldown: frame && mode === 'connectors' && subview, frame }
}

interface CapabilitiesShellMeta {
  hideHeader: boolean
  pageDescription?: React.ReactNode
  pageTitle?: string
  tabs: PageShellTab[]
}

interface CapabilitiesShellMetaInput {
  catalogDrilldown: boolean
  connCopy: ConnectionsCopy
  connectorsDrilldown: boolean
  connectorsFrame: boolean
  connectorsLabel?: string
  description?: React.ReactNode
  fixedMode?: CapabilityMode
  modes: readonly CapabilityMode[]
  presentation: CapabilitiesPresentation
  skills?: unknown[]
  t: Translations
  toolsets?: Parameters<typeof visibleToolsetCount>[0]
}

/** The shell's own title, description and tabs: a drill-down hides the header (its surface draws the
 *  back link), the inventory names Connections, and a pinned agent editor drops the tabs. */
function capabilitiesShellMeta({
  catalogDrilldown,
  connCopy,
  connectorsDrilldown,
  connectorsFrame,
  connectorsLabel,
  description,
  fixedMode,
  modes,
  presentation,
  skills,
  t,
  toolsets
}: CapabilitiesShellMetaInput): CapabilitiesShellMeta {
  const tabs =
    fixedMode || connectorsDrilldown || catalogDrilldown
      ? []
      : capabilityTabs(modes, t, skills, toolsets, connectorsLabel)

  if (connectorsFrame) {
    return {
      hideHeader: connectorsDrilldown,
      pageDescription: connectorsDrilldown ? undefined : connCopy.page.subtitle,
      pageTitle: connCopy.page.title,
      tabs
    }
  }

  return {
    // Hermes Market's category page draws the HADESK-387 breadcrumb/H1 itself, like Connections'
    // category page; the shell hides its header and tabs while it is open.
    hideHeader: catalogDrilldown,
    pageDescription: presentation.pageTitle && !catalogDrilldown ? description : undefined,
    pageTitle: presentation.pageTitle && !catalogDrilldown ? brandMarketName() : undefined,
    tabs
  }
}

/** Classic keeps the scope selector beside the search; Plugins and Skills hand the inventory's scope
 *  to the page header (HADESK-624). Agents adds a new profile, not a capability of one. The
 *  tools row below stays the tab's own. Connections and Messaging keep it beside their one-row
 *  toolbar, so those pages never grow a second row. */
function capabilitiesHeaderActions(
  presentation: CapabilitiesPresentation,
  mode: CapabilityMode,
  scope: CapabilityScope,
  agentControls: boolean
): { header?: React.ReactNode; secondary?: React.ReactNode; trailing?: React.ReactNode } {
  if (presentation.headerScope) {
    return { trailing: mode === 'plugins' ? undefined : <CapabilityScopeSelector scope={scope} /> }
  }

  if (agentControls) {
    return {}
  }

  const scopeEl =
    scope.options.length > 1 ? (
      <div className="capability-header-scope" data-slot="capability-scope">
        <CapabilityScopeSelector align="start" quiet scope={scope} />
      </div>
    ) : undefined

  // `secondary: null` still mounts the tools row: the catalog portals its toolbar into it even when
  // the page itself has no action left to place there.
  if (mode === 'plugins' || mode === 'agents' || mode === 'skills') {
    return { header: mode === 'agents' ? undefined : scopeEl, secondary: null }
  }

  return { trailing: scopeEl }
}

// Loading the gallery eagerly would pull chat creation back into the settings and Bot Mode imports.
const AgentsTab = lazyView(async () => (await import('./agents/agents-tab')).AgentsTab)

/** An agent editor scrolls as one page, so its capability list sizes to content. */
function CapabilitiesBody({ agentLayout, children }: { agentLayout: boolean; children: React.ReactNode }) {
  return (
    <div className={agentLayout ? 'grid' : 'flex h-full flex-col'}>
      <div className={agentLayout ? 'grid' : 'flex min-h-0 flex-1 flex-col'}>{children}</div>
    </div>
  )
}

function capabilitiesSkeleton(
  presentation: CapabilitiesPresentation,
  query: string,
  onQueryChange: (query: string) => void
): React.ReactNode {
  if (!presentation.agentLayout && !presentation.pageFrame) {
    return undefined
  }

  return <ToolsetsSkeleton agentLayout={presentation.agentLayout} onQueryChange={onQueryChange} query={query} />
}

/** Plugins is small enough to warm from any other tab. An agent's own pages list only what it has
 *  installed: nothing there reads the library. */
function usePluginCatalogWarmup(mode: CapabilityMode, installedOnly: boolean) {
  const warms = mode !== 'plugins' && !installedOnly

  useEffect(() => (warms ? prefetchCatalogWhenIdle('plugins') : undefined), [warms])
}

/** The tab the page is on, and its setter. Both hooks run unconditionally (rules of hooks); embedded
 *  picks the local one so tab clicks inside a dialog don't rewrite the page URL. */
function useSelectedMode(modes: readonly CapabilityMode[], embedded?: boolean) {
  const routeTab = useRouteEnumParam('tab', modes, modes[0], CAPABILITY_TAB_ALIASES)
  const localTab = useState<CapabilityMode>(modes[0])

  return embedded ? localTab : routeTab
}

/** The page's tabs; the two installed lists count on theirs (`null` reserves a count still loading). */
function capabilityTabs(
  modes: readonly CapabilityMode[],
  t: Translations,
  skills?: unknown[],
  toolsets?: Parameters<typeof visibleToolsetCount>[0],
  /** The redesign calls the surface Connections; classic keeps Connectors. */
  connectorsLabel?: string
): PageShellTab[] {
  const tabs: Record<CapabilityMode, Omit<PageShellTab, 'id'>> = {
    agents: { label: t.simplifiedAgents.agents },
    skills: { label: t.skills.tabSkills, meta: skills?.length ?? null },
    plugins: { label: t.skills.tabPlugins },
    connectors: { label: connectorsLabel ?? t.connectorsPage.title },
    messaging: { label: t.sidebar.nav.messaging },
    toolsets: { label: t.skills.tabToolsets, meta: toolsets ? visibleToolsetCount(toolsets) : null }
  }
  return modes.map(id => ({ id, ...tabs[id] }))
}

/** Plugins rides the settings request: the active gateway, or inside an agent's own settings that
 *  agent's backend. A scope on any other machine is out of its reach. */
function usePluginsReachable(scope: CapabilityScope): boolean {
  const owner = useSettingsOwner()

  return (
    !scope.crossBackend ||
    (owner !== undefined && (owner.connectionId ?? 'local') === profileScopeConnectionId(scope.profile))
  )
}

function useCapabilityAgentSettings(scope: CapabilityScope, mode: CapabilityMode) {
  const navigate = useNavigate()

  const ownerProfile =
    typeof scope.profile === 'object' ? (scope.profile?.profile ?? 'default') : (scope.profile ?? 'default')

  const ownerConnection =
    (typeof scope.profile === 'object' ? scope.profile?.connectionId : undefined) ??
    activeGatewayConnectionId() ??
    'local'

  const ownerQuery = new URLSearchParams({
    agentProfile: ownerProfile,
    panel: 'capabilities',
    // Discovery has no per-agent settings tab. Open the capabilities group itself.
    ...(mode !== 'agents' && { tab: mode }),
    connection: ownerConnection
  })

  return {
    agentSettingsHref: `${SETTINGS_ROUTE}?${ownerQuery}`,
    openAgentSettings: () => navigate(`${SETTINGS_ROUTE}?${ownerQuery}`)
  }
}

/** Whose connectors the redesign's page is editing, for the tab to say beside its lists. */
function inventoryOwnerLabel(presentation: CapabilitiesPresentation, scope: CapabilityScope) {
  const profile = typeof scope.profile === 'object' ? scope.profile?.profile : scope.profile

  // The roster's name for it, or the profile's own while the roster loads.
  return presentation.pageFrame ? (scope.label ?? profile ?? undefined) : undefined
}
