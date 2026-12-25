import './agent-settings.css'

import { useStore } from '@nanostores/react'
import { useContext, useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { Navigate, useLocation, useNavigate } from 'react-router'

import { $apiRequestScope } from '@/api/client'
import { requestComposerFocus } from '@/app/chat/composer/focus'
import { Button } from '@/components/ui/button'
import { EmptyState } from '@/components/ui/empty-state'
import { OverflowTip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { offerCloudSignInRefusal } from '@/lib/browser-transport'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { openRosterBot } from '@/plugins/hermes-bots/roster-actions'
import { $agentPlugins, $agentPluginsOwnerKey, $agentPluginsProfile } from '@/store/agent-plugins'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $activeConnectionId, selectConnection } from '@/store/connections'
import { $fleetRoster, agentBackendProfile } from '@/store/fleet-roster'
import { $activeGatewayProfile, $profiles, defaultAgentDisplayName, ensureGatewayProfile } from '@/store/profile'

import { gatewayLabel } from '../chat/sidebar/gateway-group-model'
import { useSimplifiedAgents } from '../chat/sidebar/use-simplified-agents'
import { Panel } from '../overlays/panel'
import { PageBreadcrumb } from '../redesign/page-breadcrumb'
import { PageHeader } from '../redesign/page-header'
import { PageHero } from '../redesign/page-hero'
import { PROFILES_ROUTE } from '../routes'
import { SettingsOwnerContext, settingsScopeLabel } from '../settings/profile-scope'
import type { SettingsPageProps } from '../settings/types'

import { agentPageHref, type AgentPageRoute, agentPluginSettingsHref, agentSettingsPage } from './agent-page-route'
import { AgentCollectionPage } from './collection-page'
import { type ConnectedApps, ConnectedAppsPage, useConnectedApps } from './connected-apps'
import { useAgentSettingsCopy } from './copy'
import type { AgentRouteOwner } from './data'
import { LeaveInstructionsDialog } from './instructions-dialog'
import { armInstructionsGuard, type InstructionsGuard } from './instructions-guard'
import type { AgentSettingsLabels } from './labels'
import { agentMachine, rememberViewedAgent } from './landing'
import { AgentOverview } from './overview'
import { type AgentOverviewCopy, useAgentOverviewCopy } from './overview-copy'
import { AskBeforeActingSheet, ConversationStyleSheet, ModelSheet, NameColorSheet } from './overview-sheets'
import type { EditorCopy } from './settings-copy'
import { useAgentSettingsEditorCopy } from './settings-copy'
import { AgentSettingsEditor, useAgentSettingsLabels } from './settings-editor'
import { AgentInstructionsDraftContext, AgentInstructionsSettings } from './settings-general'
import { agentConnectorsHref, isAgentConnectorsLink } from './settings-routes'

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
      // A refused Nous login reads as the sign-in prompt's own words, and offers that prompt.
      setError(offerCloudSignInRefusal(err)?.message ?? (err instanceof Error ? err.message : t.errors.genericFailure))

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
          items={[{ label: t.simplifiedAgents.agents, onClick: () => navigate(PROFILES_ROUTE) }, { label }]}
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
    void navigate({ pathname: location.pathname, search: `?${params}` }, { replace: true })
  }

  return (
    <SettingsOwnerContext.Provider value={owner}>
      <AgentSettingsRoute
        {...props}
        // The composer shows the ACTIVE agent's model: another agent's model change must not repaint it.
        onMainModelChanged={ownerActive ? props.onMainModelChanged : undefined}
        onProfileRenamed={onProfileRenamed}
      />
    </SettingsOwnerContext.Provider>
  )
}

type ContentProps = AgentSettingsViewProps & { onProfileRenamed: (name: string) => Promise<void> }
function AgentSettingsRoute(props: ContentProps) {
  const { search } = useLocation()
  const route = agentSettingsPage(new URLSearchParams(search))
  return window.hermesDesktop?.portalAgentAccess && (route.kind === 'overview' || route.kind === 'connections') ? (
    <WithConnectedApps {...props} />
  ) : (
    <AgentSettingsContent {...props} />
  )
}
function WithConnectedApps(props: ContentProps) {
  const view = useConnectedApps(props.owner)
  return <AgentSettingsContent {...props} apps={view} />
}
function AgentSettingsContent({ owner, apps, ...props }: ContentProps & { apps?: ConnectedApps }) {
  const { t } = useI18n()
  const c = useAgentSettingsCopy()
  const copy = useAgentOverviewCopy()
  const editorCopy = useAgentSettingsEditorCopy()
  const sectionLabels = useAgentSettingsLabels()
  const navigate = useNavigate()
  const { search } = useLocation()
  const location = useLocation()
  const params = new URLSearchParams(search)
  const profiles = useStore($profiles)
  const profile = profiles.find(item => item.name === owner.profile)
  const roster = useStore($fleetRoster)
  const route = agentSettingsPage(params, apps?.showPage)
  const requestedPlugin = requestedPluginKey(route, params)
  const pluginTitle = useAgentPluginTitle(owner, requestedPlugin)
  const pageKey = agentPageKey(route, requestedPlugin)
  const pageScroll = useRef<HTMLDivElement | null>(null)

  // A subpage is a fresh page: entering Skills/Chats/Instructions from a deep Overview position
  // must start with the breadcrumb and H1 on screen, not at the previous page's scrollTop.
  useLayoutEffect(() => {
    if (pageScroll.current) {
      pageScroll.current.scrollTop = 0
    }
  }, [pageKey])

  const instructions = useContext(AgentInstructionsDraftContext)
  // The editor stores `null` whenever its text matches the saved SOUL.md (settings-general.tsx).
  const dirty = Boolean(instructions && instructions[0].text !== null)
  const [leaveTarget, setLeaveTarget] = useState<null | string>(null)
  const [blockedNavigation, setBlockedNavigation] = useState(0)
  const guard = useRef<InstructionsGuard | null>(null)
  const here = location.pathname + search

  // The router's own navigation runs through window.history; the guard module stops it before
  // React Router renders the next route and asks THIS page, through the callback it armed with.
  // The draft never unmounts. Another mounted agent page arms and releases only its own entry.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- the ref holds this page's guard release handle, not an atom mirror
  useEffect(() => {
    if (!dirty) {
      return
    }

    const armed = armInstructionsGuard(window.location.href, () => setBlockedNavigation(value => value + 1))
    guard.current = armed

    return armed.release
  }, [dirty, here])

  // Electron shows no dialog for a refused unload: a guarded reload or window close would just do
  // nothing, so only a browser tab (which asks natively) keeps the unload prompt.
  useEffect(() => {
    if (!dirty || !isBrowserHostedDesktop()) {
      return
    }

    const beforeUnload = (event: BeforeUnloadEvent) => {
      event.preventDefault()
      event.returnValue = ''
    }

    window.addEventListener('beforeunload', beforeUnload)

    return () => window.removeEventListener('beforeunload', beforeUnload)
  }, [dirty])

  const go = (target: string) => {
    if (dirty) {
      setLeaveTarget(target)

      return
    }

    void navigate(target)
  }

  function discardAndGo() {
    instructions?.[1](current => ({ ...current, error: '', revision: current.revision, saving: false, text: null }))

    // Replay the blocked navigation first: it owns its own native history call and must run before
    // any state update tears the guarded entry down. Only a pure breadcrumb falls through here.
    if (guard.current?.hasPending()) {
      setLeaveTarget(null)
      setBlockedNavigation(0)
      guard.current.discard()

      return
    }

    const target = leaveTarget
    setLeaveTarget(null)
    guard.current?.release()
    void navigate(target ?? agentPageHref(owner, { kind: 'overview', choice: null }))
  }

  const { connectionId } = owner
  const { gateway, machine } = useAgentMachine(owner)

  // The Agents destination reopens the agent this window last showed.
  useEffect(() => rememberViewedAgent(owner), [owner])

  function openChat() {
    // Dismiss the management route before the canonical opener owns navigation.
    props.onClose()
    void openRosterBot({
      name: owner.profile,
      connectionId,
      connectionLabel: gateway,
      targetProfile: agentBackendProfile(owner, roster) ?? owner.profile,
      sourceScoped: true
    })
    requestComposerFocus()
  }

  const agentName = settingsScopeLabel(profile ?? { name: owner.profile })
  const subpage = pluginTitle
    ? { label: pluginTitle }
    : subpageLabel(route, copy, sectionLabels, editorCopy, t.connectors.access.appsDescription)
  const breadcrumbItems = agentBreadcrumbItems({
    agentName,
    agentsLabel: t.simplifiedAgents.agents,
    go,
    owner,
    pluginsLabel: copy.plugins,
    pluginTitle,
    subpage
  })
  const redirectTarget = agentRedirectTarget(owner, route, params)

  if (redirectTarget) {
    return <Navigate replace to={redirectTarget} />
  }
  const closeSheet = () => navigate(agentPageHref(owner, { kind: 'overview', choice: null }))

  return (
    <Panel contentClassName="agent-management page-stage" hideClose onClose={props.onClose}>
      <div className="agent-page-scroll" data-slot="page-scroll" ref={pageScroll}>
        {route.kind === 'overview' ? (
          <>
            <AgentOverview
              appsCount={apps?.count}
              onClose={props.onClose}
              onOpenChat={openChat}
              owner={owner}
              profile={profile}
            />
            {route.choice === 'name' && (
              <NameColorSheet onClose={closeSheet} onRenamed={props.onProfileRenamed} owner={owner} profile={profile} />
            )}
            {route.choice === 'style' && <ConversationStyleSheet onClose={closeSheet} owner={owner} />}
            {route.choice === 'model' && (
              <ModelSheet onClose={closeSheet} onMainModelChanged={props.onMainModelChanged} owner={owner} />
            )}
            {route.choice === 'approvals' && <AskBeforeActingSheet onClose={closeSheet} owner={owner} />}
          </>
        ) : (
          <>
            <PageHero art="tide" />
            <PageHeader
              breadcrumb={<PageBreadcrumb items={breadcrumbItems} label={t.simplifiedAgents.agents} />}
              description={subpage?.description}
              title={subpage?.label ?? agentName}
            />
            {route.kind === 'apps' && <ConnectedAppsPage owner={owner} view={apps} />}
            {route.kind === 'instructions' && (
              <section className="agent-instructions-page">
                <AgentInstructionsSettings owner={owner} />
              </section>
            )}
            {route.kind === 'collection' && <AgentCollectionPage collection={route.collection} owner={owner} />}
            {route.kind === 'legacy' && (
              <div className="agent-management-editor">
                <AgentSettingsEditor {...props} chrome={false} owner={owner} />
              </div>
            )}
          </>
        )}
      </div>
      <LeaveInstructionsDialog
        onDiscard={discardAndGo}
        onKeepEditing={() => {
          guard.current?.keepEditing()
          setLeaveTarget(null)
          setBlockedNavigation(0)
        }}
        open={leaveTarget !== null || blockedNavigation > 0}
      />
    </Panel>
  )
}

function agentRedirectTarget(owner: AgentRouteOwner, route: AgentPageRoute, params: URLSearchParams): null | string {
  // An old link to the Connectors page this agent's settings had.
  if (isAgentConnectorsLink(params)) {
    return agentConnectorsHref(owner)
  }

  // An agent's routines and connected apps have their own pages; an old section link goes there.
  if (route.kind === 'routines' || route.kind === 'connections') {
    return agentPageHref(owner, route)
  }

  // Pre-HADESK-622 agent plugin settings links wrote `?plugin=<key>` instead of `?agent=<key>`.
  const legacyPlugin =
    route.kind === 'legacy' && route.section === 'plugins' && !params.get('agent') && !params.get('ppage')
      ? params.get('plugin')
      : null

  return legacyPlugin ? agentPluginSettingsHref(owner, legacyPlugin) : null
}

function requestedPluginKey(route: AgentPageRoute, params: URLSearchParams): null | string {
  return route.kind === 'legacy' && route.section === 'plugins' ? params.get('agent') : null
}

function useAgentPluginTitle(owner: AgentRouteOwner, requested: null | string): null | string {
  const rows = useStore($agentPlugins)
  const loadedOwnerKey = useStore($agentPluginsOwnerKey)
  const loadedProfile = useStore($agentPluginsProfile)

  if (!requested) {
    return null
  }

  const ownerKey = JSON.stringify([owner.connectionId ?? '', owner.profile])
  const matched =
    loadedOwnerKey === ownerKey && loadedProfile === owner.profile
      ? rows.find(row => row.key === requested)?.name
      : undefined

  return matched || requested
}

function agentPageKey(route: AgentPageRoute, requestedPlugin: null | string): string {
  if (route.kind === 'collection') {
    return `collection:${route.collection}`
  }

  if (route.kind === 'legacy') {
    return requestedPlugin ? `legacy:${route.section}:${requestedPlugin}` : `legacy:${route.section}`
  }

  return route.kind
}

function agentBreadcrumbItems({
  agentName,
  agentsLabel,
  go,
  owner,
  pluginsLabel,
  pluginTitle,
  subpage
}: {
  agentName: string
  agentsLabel: string
  go: (target: string) => void
  owner: AgentRouteOwner
  pluginsLabel: string
  pluginTitle: null | string
  subpage: { label: string } | null
}) {
  const trail: { label: string; onClick?: () => void }[] = [
    { label: agentsLabel, onClick: () => go(PROFILES_ROUTE) },
    {
      label: agentName,
      onClick: subpage ? () => go(agentPageHref(owner, { kind: 'overview', choice: null })) : undefined
    }
  ]

  if (pluginTitle) {
    trail.push(
      { label: pluginsLabel, onClick: () => go(agentPageHref(owner, { collection: 'plugins', kind: 'collection' })) },
      { label: pluginTitle }
    )

    return trail
  }

  if (subpage) {
    trail.push({ label: subpage.label })
  }

  return trail
}

function subpageLabel(
  route: AgentPageRoute,
  copy: AgentOverviewCopy,
  sectionLabels: AgentSettingsLabels,
  editorCopy: EditorCopy,
  appsDescription: string
): { label: string; description?: string } | null {
  if (route.kind === 'overview' || route.kind === 'routines' || route.kind === 'connections') {
    return null
  }

  if (route.kind === 'apps') {
    return { label: copy.connectedApps, description: appsDescription }
  }
  if (route.kind === 'instructions') {
    return { description: copy.instructionsPageDescription, label: copy.instructions }
  }

  if (route.kind === 'collection') {
    return {
      actions: { description: copy.actionsDescription, label: copy.actions },
      plugins: { description: copy.pluginsDescription, label: copy.plugins },
      browser: { description: copy.browserPageDescription, label: copy.websiteLogins },
      memory: { description: copy.memoryPageDescription, label: copy.memory },
      skills: { description: copy.skillsDescription, label: copy.skills }
    }[route.collection]
  }

  if (route.section === 'messaging') {
    return { description: copy.chatAppsDescription, label: copy.chatApps }
  }

  const description = editorCopy.descriptions[route.section as Exclude<typeof route.section, 'tools-advanced'>]

  return { description, label: sectionLabels[route.section] }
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
