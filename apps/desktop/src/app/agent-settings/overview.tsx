import { compactNumber } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'
import { type ReactNode, useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router'

import { AgentScreenThumbnail, useAgentScreen } from '@/app/chat/sidebar/portal/portal-agent-screen'
import { useBotModeLoaded } from '@/app/chat/sidebar/simplified-bot-chat-row'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { RowButton } from '@/components/ui/row-button'
import { OverflowTip } from '@/components/ui/tooltip'
import type { CronJob, MessagingPlatformsResponse } from '@/hermes'
import { useI18n } from '@/i18n'
import { isDesktopToolsetVisible } from '@/lib/desktop-toolsets'
import { platformStatusTone } from '@/lib/platform-status'
import { withTimeout } from '@/lib/with-timeout'
import { useBots } from '@/plugins/hermes-bots/i18n'
import { startBotScreen } from '@/plugins/hermes-bots/screen-open'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $activeConnectionId } from '@/store/connections'
import { $fleetRoster, refreshFleetRoster } from '@/store/fleet-roster'
import { reconnectSecondaryGateways } from '@/store/gateway'
import { reconnectGateway } from '@/store/gateway-reconnect'
import { $interfaceMode } from '@/store/interface-mode'
import { notifyError } from '@/store/notifications'
import { machineOrderKey } from '@/store/portal-agent-order'
import { $profiles } from '@/store/profile'
import { $gatewayState, $sessionProfilesUsage } from '@/store/session'
import type { ProfileInfo, ToolsetInfo } from '@/types/hermes'

import { useConnectorsCount, usePluginsCount } from '../capabilities/capability-counts'
import { useSkillsQuery } from '../capabilities/skills/skills-data'
import { useToolsetsQuery } from '../capabilities/toolsets/toolsets-data'
import { gatewayLabel } from '../chat/sidebar/gateway-group-model'
import { useSimplifiedAgents } from '../chat/sidebar/use-simplified-agents'
import { useHermesConfigRecord } from '../hooks/use-config-record'
import { PageBreadcrumb } from '../redesign/page-breadcrumb'
import { PageHeader, PageHeaderSentinel } from '../redesign/page-header'
import { PageHero } from '../redesign/page-hero'
import { PageCard, PageSection } from '../redesign/page-section'
import { StatusLabel } from '../redesign/status-label'
import { CRON_ROUTE, PROFILES_ROUTE, SETTINGS_ROUTE } from '../routes'
import { useMarkedRoutines } from '../routines/routine-dismissal'
import { routineIssue } from '../routines/routine-model'
import { selectRoutine } from '../routines/routines-store'
import { getNested, toolsetDisplayLabel } from '../settings/helpers'
import { settingsScopeLabel } from '../settings/profile-scope'

import { type AgentChoiceSheet, agentPageHref } from './agent-page-route'
import { useAgentSettingsCopy } from './copy'
import type { AgentRouteOwner } from './data'
import { useIsDefaultAgent } from './default-agent'
import { agentMachine } from './landing'
import { AgentOverviewActions } from './overview-actions'
import { type AgentOverviewCopy, useAgentOverviewCopy } from './overview-copy'
import { agentOverviewQueries } from './overview-queries'
import { useAgentSettingsEditorCopy } from './settings-copy'
import { agentCapabilityCounts } from './settings-counts'
import { agentConnectionsHref, agentSettingsFullHref } from './settings-routes'
import { useAgentUserDevice, UserDeviceSwitch } from './user-device-setting'

interface AgentOverviewProps {
  onClose: () => void
  onOpenChat: () => void
  owner: AgentRouteOwner
  profile?: ProfileInfo
}

/** Layer 1 (HADESK-380): one scrolling Overview, no tabs and no settings list. The page is the
 *  agent: attention first when something is wrong, then the four sections that answer
 *  who it is, how it thinks, what it can use and how it works on its own. */
// health: allow CC -- HADESK-380: one Overview gathers five row groups whose bodies are already separate components (rows, sheets, collections); the remaining branches are the section list itself
export function AgentOverview({ onClose, onOpenChat, owner, profile }: AgentOverviewProps) {
  const { t } = useI18n()
  const c = useAgentSettingsCopy()
  const editor = useAgentSettingsEditorCopy()
  const general = editor.generalPage
  const copy = useAgentOverviewCopy()
  const navigate = useNavigate()
  const botMode = useBotModeLoaded()
  const advanced = useStore($interfaceMode) === 'advanced'
  const usage = useStore($sessionProfilesUsage)
  const switchProfiles = useMachineSwitchProfiles(owner)
  const connected = useStore($gatewayState) === 'open'
  const gateway = useAgentMachineLabel(owner)
  const offline = useAgentMachineOffline(owner)

  const config = useHermesConfigRecord(owner)
  const skills = useSkillsQuery(owner)
  const tools = useToolsetsQuery(owner)
  // Its row opens the Connections page, which lists a signed-in ChatGPT: the count includes it too.
  const connectors = useConnectorsCount(owner, true, true)
  const plugins = usePluginsCount(owner)
  const jobs = useQuery(agentOverviewQueries.routines(owner))
  const routines = useMarkedRoutines(jobs.data, owner)
  const messaging = useQuery(agentOverviewQueries.messaging(owner))

  const configValue = (path: string) => {
    const value = getNested(config.data ?? {}, path)

    return typeof value === 'string' ? value.trim() : ''
  }

  const values = agentCapabilityCounts({
    connectors: connectors.value,
    jobs: jobs.data,
    messaging: messaging.data,
    plugins: plugins.value,
    skills: skills.data,
    tools: tools.data
  })

  const attention = attentionRows({
    configReady: Boolean(config.data),
    disconnected: c.disconnected,
    jobs: routines,
    messaging: messaging.data,
    model: configValue('model.default') || configValue('model'),
    onFixProviders: () => navigate(agentPageHref(owner, { kind: 'legacy', section: 'providers' })),
    onOpenMessaging: () => navigate(agentPageHref(owner, { kind: 'legacy', section: 'messaging' })),
    onOpenRoutine: job => {
      onClose()
      selectRoutine({ id: job.id, profile: job.profile ?? owner.profile })
      void navigate(CRON_ROUTE)
    },
    copy
  })

  const connectedPlatforms = (messaging.data?.platforms ?? [])
    .filter(platform => platform.configured && platform.enabled && platformStatusTone(platform) !== 'bad')
    .map(platform => platform.name)
  const failing = (routines ?? []).filter(job => routineIssue(job) !== null)
  const tokenUsage = usage[owner.profile]?.tokens

  const open = (choice: AgentChoiceSheet) =>
    navigate(agentPageHref(owner, { kind: 'overview', choice }))

  const setupReason = needsSetupReason(tools.data, copy)

  const refetchAllRows = () => {
    void config.refetch()
    void skills.refetch()
    void tools.refetch()
    void jobs.refetch()
    void messaging.refetch()
    connectors.retry()
    plugins.retry()
  }

  // Machine back online (HADESK-305 §2): rows that failed while it was offline read again once it
  // answers, whether Retry brought it back or it reconnected by itself. This window's own machine
  // counts as back only once its socket is open, not while it is still connecting. The recovery is
  // keyed to the machine (and whether it is this window's), so it never carries to another agent's.
  const activeMachine = useStore($activeConnectionId)
  const machine = `${machineOrderKey(owner.connectionId)}:${machineOrderKey(activeMachine)}`
  const [recovery, setRecovery] = useState<{ machine: string; state: 'other' | 'selected' } | null>(null)
  const recovering = recovery?.machine === machine ? recovery.state : false

  // A reconnect dial (closed -> connecting -> closed) is still offline: the notice, the hidden New
  // chat and the label-only rows hold until the socket opens instead of flickering on each dial.
  const machineOffline = offline || (recovering === 'selected' && !connected ? 'selected' : false)

  useEffect(() => {
    if (offline) {
      setRecovery(prev => (prev?.machine === machine && prev.state === offline ? prev : { machine, state: offline }))

      return
    }

    if (!recovering || (recovering === 'selected' && !connected)) {
      return
    }

    setRecovery(null)
    refetchAllRows()
    // Only the offline -> online edge re-reads; the row handles change every render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [connected, machine, offline, recovering])

  // One Retry asks the roster (and, for this window's own machine, the gateway) again. For this
  // window's machine the rows wait for the socket: the online effect above re-reads them once it
  // opens, so nothing is asked of a closed socket.
  const retryMachine = () => {
    void refreshFleetRoster({ force: true })

    if (machineOffline === 'selected') {
      void reconnectGateway().catch(() => undefined)

      return
    }

    // Another machine's kept socket may be parked: re-arm it as a focus/wake nudge does.
    if (machineOffline === 'other') {
      reconnectSecondaryGateways()
    }

    refetchAllRows()
  }

  const agentName = settingsScopeLabel(profile ?? { name: owner.profile })
  const isDefault = useIsDefaultAgent(owner, profile)

  // Offline, a row is its label alone and opens nothing; a row whose own read failed reads
  // Couldn't load with its Retry while the rest of the page keeps working.
  const row = (
    title: string,
    options: Omit<OverviewRowProps, 'onClick' | 'title'> & { onClick: () => void }
  ) =>
    machineOffline ? (
      <OverviewRow description={options.description} offline title={title} />
    ) : (
      <OverviewRow {...options} onClick={options.onClick} title={title} />
    )

  const configFailed = !config.data && config.isError
  const retryConfig = configFailed ? () => void config.refetch() : undefined
  const value = (content: ReactNode) => (configFailed ? undefined : content)

  return (
    <>
      <PageHero art="tide" />
      <PageHeader
        actions={
          <>
            {!machineOffline && (
              <button className="agent-open-chat" onClick={onOpenChat} type="button">
                {c.openChat}
              </button>
            )}
            <AgentOverviewActions owner={owner} profile={profile} />
          </>
        }
        badge={
          <OverflowTip label={gateway}>
            <span className="agent-management-machine" data-connected={connected} tabIndex={0}>
              {gateway}
              <span className="sr-only">{connected ? c.connected : c.disconnected}</span>
            </span>
          </OverflowTip>
        }
        breadcrumb={
          <PageBreadcrumb
            items={[
              { label: t.simplifiedAgents.agents, onClick: () => navigate(PROFILES_ROUTE) },
              { label: agentName }
            ]}
            label={t.simplifiedAgents.agents}
          />
        }
        description={isDefault ? <span className="agent-management-role">{general.defaultAgent}</span> : undefined}
        title={
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <button className="agent-title-switch" type="button">
                <span>{agentName}</span>
                <Codicon aria-hidden name="chevron-down" />
              </button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="start" aria-label={t.simplifiedAgents.agents}>
              {switchProfiles.map(item => (
                <DropdownMenuItem
                  disabled={item.name === owner.profile}
                  key={item.name}
                  onSelect={() => {
                    const query = new URLSearchParams({ agentProfile: item.name })
                    query.set('connection', owner.connectionId)
                    void navigate(`${SETTINGS_ROUTE}?${query}`)
                  }}
                >
                  {settingsScopeLabel(item)}
                </DropdownMenuItem>
              ))}
            </DropdownMenuContent>
          </DropdownMenu>
        }
      />
      <PageHeaderSentinel />

      {machineOffline && (
        <div className="conn-banner conn-banner-error agent-overview-offline" role="alert">
          <div className="conn-banner-text">
            <strong>{copy.machineOffline(gateway)}</strong>
          </div>
          <button className="conn-retry" onClick={retryMachine} type="button">
            {copy.retry}
          </button>
        </div>
      )}

      <div className="agent-overview-stack">
        {!machineOffline && attention.length > 0 && (
          <Section alert title={copy.needsAttention}>
            {attention.map(item => (
              <OverviewRow
                description={item.description}
                key={item.id}
                onClick={item.onClick}
                status={item.status}
                title={item.title}
              />
            ))}
          </Section>
        )}

        <Section title={copy.whoItIs}>
          {row(copy.nameColor, {
            onClick: () => open('name'),
            value: agentName
          })}
          {/* The pair the user reaches for together: how the agent responds (its own SOUL.md)
              and what it knows about them (USER.md), each opening its own editor. */}
          {row(copy.howIRespond, {
            description: copy.howIRespondDescription,
            onClick: () => navigate(agentPageHref(owner, { kind: 'instructions' }))
          })}
          {row(copy.whatIKnow, {
            description: copy.whatIKnowDescription,
            onClick: () => navigate(agentPageHref(owner, { kind: 'about-you' }))
          })}
          {row(copy.conversationStyle, {
            onClick: () => open('style'),
            onRetry: retryConfig,
            value: value(prettyValue(configValue('display.personality')) || copy.defaultOption)
          })}
          {row(copy.voice, {
            onClick: () => navigate(agentSettingsFullHref(owner, 'voice')),
            onRetry: retryConfig,
            value: value(prettyValue(configValue('tts.provider')) || '—')
          })}
        </Section>

        <Section title={copy.howItThinks}>
          {row(copy.aiModel, {
            onClick: () => open('model'),
            onRetry: retryConfig,
            value: value(configValue('model.default') || configValue('model') || '—')
          })}
          {row(copy.memory, {
            description: copy.memoryDescription,
            onClick: () => navigate(agentPageHref(owner, { kind: 'collection', collection: 'memory' }))
          })}
          {tokenUsage !== undefined &&
            row(copy.usage, {
              onClick: () => navigate(`${SETTINGS_ROUTE}?tab=usage`),
              value: copy.usageValue(compactNumber(tokenUsage))
            })}
          {row(copy.providers, {
            description: copy.providersDescription,
            onClick: () => navigate(agentPageHref(owner, { kind: 'legacy', section: 'providers' }))
          })}
        </Section>

        <Section title={copy.whatItCanUse}>
          {row(copy.connectedApps, {
            description: copy.connectedAppsDescription,
            onClick: () => navigate(agentConnectionsHref(owner)),
            onRetry: connectors.failed ? connectors.retry : undefined,
            value: connectors.value === undefined ? undefined : String(connectors.value)
          })}
          {row(copy.skills, {
            description: copy.skillsDescription,
            onClick: () => navigate(agentPageHref(owner, { kind: 'collection', collection: 'skills' })),
            onRetry: !skills.data && skills.isError ? () => void skills.refetch() : undefined,
            value:
              values.skills === undefined || skills.data === undefined
                ? undefined
                : copy.skillsValue(values.skills, skills.data.length)
          })}
          {row(copy.actions, {
            description: copy.actionsDescription,
            onClick: () => navigate(agentPageHref(owner, { kind: 'collection', collection: 'actions' })),
            onRetry: !tools.data && tools.isError ? () => void tools.refetch() : undefined,
            reason: setupReason,
            value: values.actions && copy.actionsValue(values.actions.on, values.actions.total)
          })}
          {row(copy.plugins, {
            description: copy.pluginsDescription,
            onClick: () => navigate(agentPageHref(owner, { kind: 'collection', collection: 'plugins' })),
            onRetry: plugins.failed ? plugins.retry : undefined,
            value:
              plugins.value === undefined ? undefined : plugins.value ? String(plugins.value) : copy.pluginsNone
          })}
          {row(copy.websiteLogins, {
            description: copy.websiteLoginsDescription,
            onClick: () => navigate(agentPageHref(owner, { kind: 'collection', collection: 'browser' }))
          })}
          <ThisComputerRow owner={owner} />
        </Section>

        <Section title={copy.howItWorksOnItsOwn}>
          {row(copy.chatApps, {
            description: copy.chatAppsDescription,
            onClick: () => navigate(agentPageHref(owner, { kind: 'legacy', section: 'messaging' })),
            onRetry: !messaging.data && messaging.isError ? () => void messaging.refetch() : undefined,
            value:
              messaging.data === undefined
                ? undefined
                : connectedPlatforms.length
                  ? connectedPlatforms.join(', ')
                  : copy.notSetUp
          })}
          {row(copy.routines, {
            description: copy.routinesDescription,
            onClick: () => navigate(agentPageHref(owner, { kind: 'routines' })),
            onRetry: !jobs.data && jobs.isError ? () => void jobs.refetch() : undefined,
            value:
              jobs.data === undefined
                ? undefined
                : `${copy.routinesValue(jobs.data.length)}${failing.length ? ` · ${copy.routinesFailing(failing.length)}` : ''}`
          })}
          {row(copy.askBeforeActing, {
            description: copy.askBeforeActingDescription,
            onClick: () => open('approvals'),
            onRetry: retryConfig,
            value: value(approvalLabel(configValue('approvals.mode')))
          })}
        </Section>

        {botMode && !machineOffline && <AgentScreenRow onOpened={onClose} owner={owner} />}

        {advanced && (
          <Section title={copy.advanced}>
            {/* The Workspace page edits terminal.cwd (Working directory), so the row reads that
                value, not the profile's home folder. */}
            {row(copy.workspace, {
              onClick: () => navigate(agentPageHref(owner, { kind: 'legacy', section: 'workspace' })),
              onRetry: retryConfig,
              value: value(workspaceCwdLabel(configValue('terminal.cwd'), t.settings.config.notSet))
            })}
            {row(copy.runtimeLimits, {
              onClick: () => navigate(agentPageHref(owner, { kind: 'legacy', section: 'limits' }))
            })}
          </Section>
        )}
      </div>
    </>
  )
}

/** Starting a desktop session can take a while on a cold machine; past this it is not coming. */
const START_SCREEN_TIMEOUT_MS = 60_000

/** The agent's Screen (Bot Mode: its own desktop) on the Overview as its own titled section:
 *  a live thumbnail while it runs, a Start row while it is installed and off, nothing otherwise. */
export function AgentScreenRow({ onOpened, owner }: { onOpened: () => void; owner: AgentRouteOwner }) {
  const b = useBots()
  const { bot, tone, says, open } = useAgentScreen(owner.connectionId, owner.profile)
  // Opening waits on a route lookup: by then the page may be gone, or a second click be waiting too.
  const page = useRef({ closed: false, shown: true })
  const [starting, setStarting] = useState(false)
  const startRequest = useRef<Promise<void> | null>(null)

  useEffect(() => {
    const state = page.current

    state.shown = true

    return () => {
      state.shown = false
    }
  }, [])

  if (tone === 'unsupported' || tone === 'unavailable') {
    return null
  }

  const start = async () => {
    setStarting(true)

    // One request at a time: a press after the wait ran out waits on the one still out.
    startRequest.current ??= startBotScreen(bot).finally(() => {
      startRequest.current = null
    })

    try {
      await withTimeout(startRequest.current, START_SCREEN_TIMEOUT_MS, b.bot.openReasonTimeout(owner.profile))
    } catch (error) {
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

  // The Screen is a section of its own, headed like the bot's Screen view, so the preview reads
  // as one subject rather than a stray tile at the bottom of How it works on its own.
  const section = (children: ReactNode) => <Section title={b.screen.portalTitle}>{children}</Section>

  // A running screen shows itself: the tile says who holds it, so the row would only repeat it.
  if (tone === 'live' || tone === 'human' || tone === 'other') {
    return section(
      <div className="agent-overview-screen">
        <AgentScreenThumbnail bot={bot} onOpened={() => opened(true)} />
      </div>
    )
  }

  const row = (
    <OverviewRow
      onClick={() => void open().then(opened)}
      title={b.screen.portalTitle}
      value={says}
    />
  )

  // A screen that is installed and off starts from here; one that is not installed is the pane's
  // business, behind the row.
  return tone === 'off' ? (
    section(
      <div className="agent-overview-screen-stopped">
        {row}
        <Button disabled={starting} onClick={() => void start()} size="sm" variant="secondary">
          {b.screen.heroStart}
        </Button>
      </div>
    )
  ) : (
    section(row)
  )
}

/** Whether this agent, on another machine, may run commands and use apps on this one: a switch right on
 *  the Overview (the same setting as Safety ▸ This computer). Nothing for an agent on this computer. */
function ThisComputerRow({ owner }: { owner: AgentRouteOwner }) {
  const { t } = useI18n()
  const copy = t.settings.gateway.userDevice
  const device = useAgentUserDevice(owner)

  return device ? (
    <OverviewRow
      control={<UserDeviceSwitch device={device} label={copy.section} />}
      description={device.notAsked ? copy.notAsked : device.describe(copy.overviewDescription)}
      title={copy.section}
    />
  ) : null
}

function Section({ alert, title, children }: { alert?: boolean; title: string; children: ReactNode }) {
  return (
    <PageSection className="agent-overview-section" role={alert ? 'alert' : undefined} title={title}>
      <PageCard className="agent-overview-card">{children}</PageCard>
    </PageSection>
  )
}

interface OverviewRowProps {
  title: string
  /** A control the row holds itself (a switch): the row is then not a button. */
  control?: ReactNode
  description?: string
  /** The machine is offline: the row is its label alone and opens nothing. */
  offline?: boolean
  onClick?: () => void
  /** The row's own read failed: its value reads Couldn't load and this retries it. */
  onRetry?: () => void
  /** Why something behind the row needs setup, in place of the description (HADESK-305 §4). */
  reason?: string
  status?: ReactNode
  trailing?: string
  trailingLink?: boolean
  value?: ReactNode
}

/** One row of the shared card: 56px when it is a single line, 62px when a 12px description sits
 *  under the label. The whole row is the control, value and chevron included. A row that cannot
 *  open (machine offline, or its value failed to load) is a plain row: a Retry button cannot sit
 *  inside the row's own button. */
function OverviewRow({
  control,
  description,
  offline,
  onClick,
  onRetry,
  reason,
  status,
  title,
  trailing,
  trailingLink,
  value
}: OverviewRowProps) {
  const copy = useAgentOverviewCopy()
  const secondLine = reason ?? description

  const text = (
    <span className="agent-overview-row-text">
      <span className="agent-overview-row-title">{title}</span>
      {reason ? (
        <span className="agent-overview-row-reason">{reason}</span>
      ) : (
        description && <span className="agent-overview-row-description">{description}</span>
      )}
    </span>
  )

  if (offline || onRetry || !onClick) {
    return (
      <div
        className="agent-overview-row agent-overview-setting-row"
        data-offline={offline ? '' : undefined}
        data-two-line={secondLine ? '' : undefined}
      >
        {text}
        {control}
        {!offline && onRetry && (
          <>
            <span className="agent-overview-row-value">{copy.couldNotLoad}</span>
            <Button onClick={onRetry} size="sm" variant="textStrong">
              {copy.retry}
            </Button>
          </>
        )}
      </div>
    )
  }

  return (
    <RowButton
      className="agent-overview-row agent-overview-setting-row portal-row-bleed-hover"
      data-two-line={secondLine ? '' : undefined}
      onClick={onClick}
    >
      {text}
      {status}
      {value !== undefined && <span className="agent-overview-row-value">{value}</span>}
      {trailing && (
        <span className="agent-overview-row-link" data-link={trailingLink ? '' : undefined}>
          {trailing}
        </span>
      )}
      <Codicon aria-hidden name="chevron-right" />
    </RowButton>
  )
}

interface AttentionItem {
  id: string
  title: string
  description: string
  status: ReactNode
  onClick: () => void
}

function attentionRows({
  configReady,
  copy,
  disconnected,
  jobs,
  messaging,
  model,
  onFixProviders,
  onOpenMessaging,
  onOpenRoutine
}: {
  configReady: boolean
  copy: AgentOverviewCopy
  disconnected: string
  jobs?: CronJob[]
  messaging?: MessagingPlatformsResponse
  model: string
  onFixProviders: () => void
  onOpenMessaging: () => void
  onOpenRoutine: (job: CronJob) => void
}): AttentionItem[] {
  const items: AttentionItem[] = []

  if (configReady && !model) {
    items.push({
      description: copy.attentionNoProvider,
      id: 'provider',
      onClick: onFixProviders,
      status: <StatusLabel tone="warn">{copy.fix}</StatusLabel>,
      title: copy.providers
    })
  }

  for (const platform of messaging?.platforms ?? []) {
    if (!platform.configured || !platform.enabled) {
      continue
    }

    if (platformStatusTone(platform) !== 'good' || platform.state === 'disconnected') {
      items.push({
        description: copy.attentionChatApp(platform.name),
        id: `chat-app:${platform.id}`,
        onClick: onOpenMessaging,
        status: <StatusLabel tone="error">{disconnected}</StatusLabel>,
        title: platform.name
      })
    }
  }

  for (const job of jobs ?? []) {
    if (!routineIssue(job)) {
      continue
    }

    items.push({
      description: copy.attentionRoutine(job.name || job.id),
      id: `routine:${job.id}`,
      onClick: () => onOpenRoutine(job),
      status: <StatusLabel tone="error">{copy.failed}</StatusLabel>,
      title: job.name || job.id
    })
  }

  return items
}

function prettyValue(value: string) {
  if (!value) {
    return ''
  }

  return value
    .split(/[-_\s]+/)
    .filter(Boolean)
    .map(part => part.charAt(0).toUpperCase() + part.slice(1))
    .join(' ')
}

function approvalLabel(mode: string) {
  if (!mode) {
    return '—'
  }

  return prettyValue(mode)
}

function useAgentMachineLabel(owner: AgentRouteOwner) {
  const { t } = useI18n()
  const roster = useStore($fleetRoster)
  const registry = useStore($connectionsRegistry)
  const { agents } = useSimplifiedAgents([])

  const gateway =
    roster?.sources.find(source => source.connectionId === owner.connectionId)?.label ??
    gatewayLabel(owner.connectionId, registry, t.settings.gateway.webappHostTitle)

  return (
    agents.find(
      agent => agent.profile === owner.profile && agentMachine(agent.connectionId) === owner.connectionId
    )?.gateway ?? gateway
  )
}

/** Actions this agent has switched on but cannot use until they are set up, as the Actions row's
 *  reason line: "google-workspace needs setup", or the first and how many more. */
function needsSetupReason(tools: ToolsetInfo[] | undefined, copy: AgentOverviewCopy): string | undefined {
  const waiting = (tools ?? []).filter(
    toolset => toolset.enabled && !toolset.configured && isDesktopToolsetVisible(toolset.name)
  )

  return waiting.length ? copy.needsSetupSummary(toolsetDisplayLabel(waiting[0]), waiting.length - 1) : undefined
}

/** Whether the agent's machine is offline: this window's own machine by its gateway, another by
 *  the roster's last reach. A machine the roster only wakes on demand, or one waiting on sign-in,
 *  is not offline. `'selected'` names this window's machine so Retry also re-dials it. */
function useAgentMachineOffline(owner: AgentRouteOwner): 'other' | 'selected' | false {
  const roster = useStore($fleetRoster)
  const active = useStore($activeConnectionId)
  const gatewayState = useStore($gatewayState)
  const key = machineOrderKey(owner.connectionId)

  if (key === machineOrderKey(active)) {
    return gatewayState === 'closed' || gatewayState === 'error' ? 'selected' : false
  }

  const source = roster?.sources.find(candidate => machineOrderKey(candidate.connectionId) === key)

  return source && !source.reachable && source.error !== 'connect-on-demand' && !source.needsSignIn
    ? 'other'
    : false
}

/** Profiles available to switch between on the viewed agent's own machine: this window's live
 *  profiles when viewing the active machine, or the fleet roster's entries for a remote machine. */
function useMachineSwitchProfiles(owner: AgentRouteOwner): Pick<ProfileInfo, 'bot_title' | 'display_name' | 'name'>[] {
  const roster = useStore($fleetRoster)
  const active = useStore($activeConnectionId)
  const profiles = useStore($profiles)
  const key = machineOrderKey(owner.connectionId)

  if (key === machineOrderKey(active)) {
    return profiles
  }

  const seen = new Set<string>()
  const remote: Pick<ProfileInfo, 'bot_title' | 'display_name' | 'name'>[] = []

  for (const agent of roster?.agents ?? []) {
    if (machineOrderKey(agent.connectionId) !== key || seen.has(agent.profile)) {
      continue
    }

    seen.add(agent.profile)
    remote.push({
      bot_title: agent.profileMetadata?.title,
      display_name: agent.profileMetadata?.display_name,
      name: agent.profile
    })
  }

  return remote.length ? remote : [{ name: owner.profile }]
}

/** The Workspace row's folder. The config read includes defaults, and terminal.cwd defaults to
 *  "." (the launch folder), so "." and empty both mean the agent never chose one; the row then
 *  reads like the Working directory field's empty state ("Not set"), never a bare ".". */
function workspaceCwdLabel(cwd: string, notSet: string): string {
  return cwd && cwd !== '.' ? cwd : notSet
}
