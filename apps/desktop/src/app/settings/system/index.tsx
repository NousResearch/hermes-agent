import { useStore } from '@nanostores/react'
import { useCallback, useContext, useEffect, useState } from 'react'
import { useLocation } from 'react-router'

import { LogSearchField, useLogSearch } from '@/components/chat/log-search'
import { LogTail } from '@/components/chat/log-tail'
import { StatusDot } from '@/components/status-dot'
import { Button } from '@/components/ui/button'
import { LogView } from '@/components/ui/log-view'
import { ResponsiveTabs } from '@/components/ui/tab-dropdown'
import { getLogs } from '@/hermes'
import type { SessionInfo, StatusResponse } from '@/hermes'
import { useI18n } from '@/i18n'
import { isTurkishUiLocale } from '@/i18n/runtime'
import { platformStatusTone } from '@/lib/platform-status'
import type { RuntimeReadinessResult } from '@/lib/runtime-readiness'
import { cn } from '@/lib/utils'
import { requestGatewayForActiveRoute } from '@/store/active-route-request'
import { $activeConnectionId } from '@/store/connections'
import { useMachineState } from '@/store/machine-status'
import { $activeGatewayProfile } from '@/store/profile'
import { $gatewayState } from '@/store/session'
import { runGatewayRestart } from '@/store/system-actions'

import { useSimplifiedAgents, useSimplifiedOwner } from '../../chat/sidebar/use-simplified-agents'
import { MaintenancePanel } from '../../command-center/maintenance'
import { useStatusSnapshot } from '../../shell/hooks/use-status-snapshot'
import { GatewayAutostartSetting, useGatewayAutostartShown } from '../gateway-autostart-setting'
import { SettingsContent } from '../primitives'
import { SettingsCard, SettingsDisclosure, SettingsGroup, SettingsOverview, SettingsPageDescription } from '../settings-card'
import { SETTING_IDS, settingElementId } from '../settings-manifest'
import { useSettingDeepLink } from '../use-setting-deep-link'

import { SystemStatusItemsContext } from './status-items-context'

const LOG_FILES = ['agent', 'errors', 'gateway', 'desktop'] as const
const LOG_LEVELS = ['ALL', 'INFO', 'WARNING', 'ERROR'] as const
const LOG_NOISE_RE = /\bws (?:accepted|closed|response sent|ping|pong)\b/i
const TIMESTAMP_RE = /^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}[,.\d]*\s+/
const RUNTIME_BRACKET_RE = /^\[[^\]]+]\s+/
const EMPTY_SESSIONS: SessionInfo[] = []

const trimLogLine = (raw: string) => raw.trim().replace(TIMESTAMP_RE, '').replace(RUNTIME_BRACKET_RE, '')

const errorMessage = (error: unknown) => (error instanceof Error ? error.message : String(error))

function StatusRow({ good, label, value }: { good: boolean; label: string; value: string }) {
  return (
    <div className="flex min-h-7 items-center justify-between gap-3 border-b border-(--portal-stroke-hairline) py-1.5 last:border-b-0">
      <dt className="text-[length:var(--portal-type-micro-size)] text-(--ui-text-tertiary)">{label}</dt>
      <dd
        className={cn(
          'flex items-center gap-2 text-right text-[length:var(--portal-type-meta-size)] font-medium',
          good ? 'text-(--portal-status-online)' : 'text-(--ui-text-secondary)'
        )}
      >
        <StatusDot tone={good ? 'good' : 'muted'} />
        {value}
      </dd>
    </div>
  )
}

function RecentActivity() {
  const { t } = useI18n()
  const copy = t.shell.gatewayMenu
  const connectionId = useStore($activeConnectionId)
  const profile = useStore($activeGatewayProfile)
  const [lines, setLines] = useState<string[]>([])
  const [error, setError] = useState('')

  useEffect(() => {
    let cancelled = false

    const load = async () => {
      try {
        // getLogs throws synchronously when the desktop bridge is absent (plain browser) — await
        // inside this async body turns that into a caught rejection.
        const response = await getLogs({ file: 'gui', lines: 20 })

        if (!cancelled) {
          setLines(
            response.lines
              .map(line => line.trim())
              .filter(line => line && !LOG_NOISE_RE.test(line))
              .slice(-8)
          )
          setError('')
        }
      } catch (cause) {
        if (!cancelled) {
          setLines([])
          setError(errorMessage(cause))
        }
      }
    }

    void load()

    return () => void (cancelled = true)
  }, [connectionId, profile])

  return (
    <section>
      <div className="mb-1.5 text-[length:var(--portal-type-caption-size)] font-medium uppercase tracking-[var(--portal-tracking-caption)] text-(--portal-text-brand)">
        {copy.recentActivity}
      </div>
      {error ? (
        <p className="text-[length:var(--portal-type-caption-size)] text-destructive">{error}</p>
      ) : lines.length > 0 ? (
        <LogView className="max-h-32 rounded-[var(--portal-radius-surface)] border-(--portal-stroke-hairline) text-[length:var(--portal-type-caption-size)] leading-normal">
          {lines.map(trimLogLine).join('\n')}
        </LogView>
      ) : (
        <p className="text-[length:var(--portal-type-caption-size)] text-(--ui-text-tertiary)">
          {t.commandCenter.noLogs}
        </p>
      )}
    </section>
  )
}

interface SystemStatus {
  inferenceStatus: RuntimeReadinessResult | null
  statusSnapshot: StatusResponse | null
}

function useSystemStatus(): SystemStatus {
  const profile = useStore($activeGatewayProfile)
  const connectionId = useStore($activeConnectionId)
  const gatewayState = useStore($gatewayState)
  const requestStatus = useCallback(
    <T,>(method: string, params: Record<string, unknown> = {}) =>
      requestGatewayForActiveRoute<T>(profile, method, params),
    [profile]
  )

  return useStatusSnapshot(gatewayState, requestStatus, `${connectionId ?? ''}\0${profile}`)
}

function SystemStatusSection() {
  const { t } = useI18n()
  const cc = t.commandCenter
  const copy = t.shell.gatewayMenu
  const gatewayState = useStore($gatewayState)
  const owner = useSimplifiedOwner()
  const { agents } = useSimplifiedAgents(EMPTY_SESSIONS)
  const statusItems = useContext(SystemStatusItemsContext)
  const { inferenceStatus, statusSnapshot } = useSystemStatus()
  const [restarting, setRestarting] = useState(false)

  const ownerGateway = agents.find(agent => agent.connectionId === owner)?.gateway
  const machineName =
    ownerGateway === 'This device' && isTurkishUiLocale() ? 'Bu cihaz' : (ownerGateway ?? cc.thisDevice)
  // The connection row reads the machine status every surface shows; inference reads the socket.
  const machineStatus = useMachineState(useStore($activeConnectionId))
  const gatewayOpen = gatewayState === 'open'
  const inferenceReady = gatewayOpen && inferenceStatus?.ready === true
  const platforms = Object.entries(statusSnapshot?.gateway_platforms ?? {}).sort(([left], [right]) =>
    left.localeCompare(right)
  )
  const restart = () => {
    setRestarting(true)
    void runGatewayRestart(undefined, { confirm: true }).finally(() => setRestarting(false))
  }

  return (
    <SettingsGroup title={cc.status}>
      <SettingsCard>
        <div className="space-y-3 global-settings-card-body py-4">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="min-w-0">
              <div className="text-[length:var(--portal-type-micro-size)] uppercase tracking-[var(--portal-tracking-caption)] text-(--ui-text-tertiary)">
                {cc.thisDevice}
              </div>
              <div className="mt-0.5 truncate text-[length:var(--conversation-text-font-size)] font-semibold text-foreground">
                {machineName}
              </div>
            </div>
            <Button disabled={restarting} onClick={restart} size="xs" type="button" variant="outline">
              {cc.restartGateway}
            </Button>
          </div>

          <dl>
            <StatusRow
              good={machineStatus === 'open'}
              label={copy.connectionLabel}
              value={
                machineStatus === 'open'
                  ? copy.connected
                  : machineStatus === 'connecting'
                    ? copy.connecting
                    : copy.offline
              }
            />
            <StatusRow
              good={inferenceReady}
              label={copy.inferenceLabel}
              value={
                !gatewayOpen
                  ? copy.inferenceNotReady
                  : inferenceStatus?.ready
                    ? copy.inferenceReady
                    : copy.inferenceNotReady
              }
            />
          </dl>

          <div className="text-[length:var(--portal-type-meta-size)] text-(--ui-text-secondary)">
            {statusSnapshot?.gateway_running ? cc.gatewayRunning : cc.gatewayStopped}
          </div>
          {statusSnapshot && (
            <div className="text-[length:var(--portal-type-caption-size)] text-(--ui-text-tertiary)">
              {cc.versionLabel} {statusSnapshot.version} · {cc.activeChats} {statusSnapshot.active_sessions}
            </div>
          )}

          {platforms.length > 0 && (
            <section>
              <div className="mb-1.5 text-[length:var(--portal-type-caption-size)] font-medium uppercase tracking-[var(--portal-tracking-caption)] text-(--portal-text-brand)">
                {copy.messagingPlatforms}
              </div>
              <ul>
                {platforms.map(([name, platform]) => (
                  <li
                    className="flex min-h-6 items-center justify-between gap-2 border-b border-(--portal-stroke-hairline) py-1 last:border-b-0"
                    key={name}
                  >
                    <span className="truncate font-medium capitalize">{name}</span>
                    <span className="flex shrink-0 items-center gap-1.5 text-[length:var(--portal-type-micro-size)] text-(--ui-text-secondary)">
                      <StatusDot tone={platformStatusTone({ state: platform.state })} />
                      {platform.state.replace(/_/g, ' ')}
                    </span>
                  </li>
                ))}
              </ul>
            </section>
          )}

          <RecentActivity />
          {statusItems && <div className="border-t border-(--portal-stroke-hairline) pt-3">{statusItems}</div>}
        </div>
      </SettingsCard>
    </SettingsGroup>
  )
}

function SystemLogs({ open }: { open: boolean }) {
  const { t } = useI18n()
  const cc = t.commandCenter
  const connectionId = useStore($activeConnectionId)
  const profile = useStore($activeGatewayProfile)
  const [logs, setLogs] = useState<string[]>([])
  const [logFile, setLogFile] = useState<(typeof LOG_FILES)[number]>('agent')
  const [logLevel, setLogLevel] = useState<(typeof LOG_LEVELS)[number]>('ALL')
  const [logQuery, setLogQuery] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    if (!open) {
      return
    }

    let cancelled = false
    setLoading(true)

    const load = async () => {
      try {
        const response = await getLogs({ file: logFile, level: logLevel, lines: 200 })

        if (!cancelled) {
          setLogs(response.lines)
          setError('')
        }
      } catch (cause) {
        // The bridge can be gone mid-connection switch; never leave the old backend's rows up.
        if (!cancelled) {
          setLogs([])
          setError(errorMessage(cause))
        }
      } finally {
        if (!cancelled) {
          setLoading(false)
        }
      }
    }

    void load()

    return () => void (cancelled = true)
  }, [connectionId, logFile, logLevel, open, profile])

  const logSearch = useLogSearch(logs, logQuery)

  return (
    <div className="flex min-h-64 flex-col gap-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <ResponsiveTabs
          align="start"
          onChange={id => setLogFile(id as (typeof LOG_FILES)[number])}
          tabs={LOG_FILES.map(value => ({ id: value, label: value }))}
          value={logFile}
        />
        <ResponsiveTabs
          align="start"
          onChange={id => setLogLevel(id as (typeof LOG_LEVELS)[number])}
          tabs={LOG_LEVELS.map(value => ({
            id: value,
            label: value === 'ALL' ? 'all' : value.toLowerCase()
          }))}
          value={logLevel}
        />
        <LogSearchField
          containerClassName="w-44"
          onChange={setLogQuery}
          placeholder={cc.logSearchPlaceholder}
          search={logSearch}
          value={logQuery}
        />
      </div>
      {error && <p className="text-[length:var(--portal-type-caption-size)] text-destructive">{error}</p>}
      <LogTail
        className="min-h-56 flex-1 rounded-lg border border-(--ui-stroke-tertiary) bg-(--ui-bg-quinary)"
        emptyLabel={cc.noLogs}
        lines={loading && logs.length === 0 ? null : logs}
        search={logSearch}
      />
    </div>
  )
}

const LOGS_ANCHOR = 'logs'

/** Settings ▸ System: the machine glance (status), the maintenance operations under Troubleshooting
 *  (their Command Center wording is never the page's name), and the log viewer collapsed by
 *  default. The update door stays in About & Updates. */
export function SystemSettings() {
  const { t } = useI18n()
  const cc = t.commandCenter
  const autostartShown = useGatewayAutostartShown()
  const { hash, key } = useLocation()
  const [logsOpen, setLogsOpen] = useState(hash === `#${LOGS_ANCHOR}`)

  useSettingDeepLink('system')

  useEffect(() => {
    if (hash !== `#${LOGS_ANCHOR}`) {
      return
    }

    setLogsOpen(true)
    requestAnimationFrame(() =>
      document.getElementById(LOGS_ANCHOR)?.scrollIntoView?.({ block: 'start', behavior: 'smooth' })
    )
  }, [hash, key])

  return (
    <SettingsContent>
      <SettingsPageDescription>{cc.sectionEntries.system.detail}</SettingsPageDescription>
      <SettingsOverview>
        <SystemStatusSection />
        {autostartShown && (
          <SettingsGroup title={t.gatewayAutostart.sectionTitle}>
            <SettingsCard>
              <div id={settingElementId(SETTING_IDS.system.gatewayAutostart)}>
                <GatewayAutostartSetting />
              </div>
            </SettingsCard>
          </SettingsGroup>
        )}
        <SettingsGroup title={cc.troubleshooting}>
          <SettingsCard>
            <div className="global-settings-card-body py-4">
              <MaintenancePanel />
            </div>
          </SettingsCard>
        </SettingsGroup>
        <div className="system-logs-section" id={LOGS_ANCHOR}>
          <SettingsDisclosure
            className="system-logs-disclosure"
            onOpenChange={setLogsOpen}
            open={logsOpen}
            title={cc.logs}
          >
            <SystemLogs open={logsOpen} />
          </SettingsDisclosure>
        </div>
      </SettingsOverview>
    </SettingsContent>
  )
}
