import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import type { AnalyticsResponse, SessionInfo } from '@/hermes'
import { useI18n } from '@/i18n'
import { ExternalLink } from '@/lib/icons'
import { $activeConnectionId } from '@/store/connections'
import { usePortalShell } from '@/store/shell-variant'

import { type SimplifiedAgent, useSimplifiedAgents, useSimplifiedOwner } from '../../chat/sidebar/use-simplified-agents'
import { UsagePanel } from '../../command-center'
import type { UsagePeriod } from '../../command-center/header'
import { openExternal } from '../billing/open-external'
import { FALLBACK_PORTAL_BILLING_URL, useBillingState } from '../billing/use-billing-state'
import { SettingsContent } from '../primitives'
import { SettingsCard, SettingsOverview, SettingsPageDescription } from '../settings-card'

import { type AgentUsageScope, loadUsageAnalytics } from './load'
import { SpendWindow } from './spend-window'

const PERIODS: readonly UsagePeriod[] = [7, 30, 90]
const CUSTOM = 'custom'
const ALL_AGENTS = 'all'

type PeriodChoice = typeof CUSTOM | UsagePeriod

/** Stable empty list: a fresh `[]` per render busts `useSimplifiedAgents`' memo, which would feed
 *  this page a new agent array every render and refetch in a loop. */
const EMPTY_SESSIONS: SessionInfo[] = []

interface UsageResult {
  error: string
  loading: boolean
  usage: AnalyticsResponse | null
}

const agentScope = (agent: SimplifiedAgent): AgentUsageScope => ({
  connectionId: agent.connectionId,
  profile: agent.targetProfile || agent.profile
})

const scopeKey = (scope: AgentUsageScope) => `${scope.connectionId ?? ''}\0${scope.profile}`

/** One agent per backend scope: roster rows can name the same profile twice (a target profile and a
 *  profile row), and asking twice would double every total. */
function uniqueScopes(agents: readonly SimplifiedAgent[]): AgentUsageScope[] {
  const seen = new Set<string>()

  return agents.flatMap(agent => {
    const scope = agentScope(agent)
    const key = scopeKey(scope)

    if (seen.has(key)) {
      return []
    }

    seen.add(key)

    return [scope]
  })
}

function useAgentScopes(agentId: string, machineAgents: readonly SimplifiedAgent[]) {
  const scopes = useMemo(() => uniqueScopes(machineAgents), [machineAgents])
  const selectedScope = useMemo(() => {
    if (agentId === ALL_AGENTS) {
      return null
    }
    const agent = machineAgents.find(entry => entry.id === agentId)
    if (!agent) {
      return null
    }
    const target = agentScope(agent)
    return scopes.find(scope => scopeKey(scope) === scopeKey(target)) ?? null
  }, [agentId, machineAgents, scopes])
  const asked = useMemo(() => (selectedScope ? [selectedScope] : scopes), [scopes, selectedScope])

  return asked
}

function useAgentUsage(
  period: UsagePeriod,
  asked: readonly AgentUsageScope[],
  enabled: boolean
): UsageResult & { refresh: () => void } {
  const [result, setResult] = useState<UsageResult>({ error: '', loading: true, usage: null })
  const [reloadToken, setReloadToken] = useState(0)
  const requestRef = useRef(0)

  useEffect(() => {
    if (!enabled) {
      return
    }

    const requestId = ++requestRef.current

    setResult(previous => ({ error: '', loading: true, usage: previous.usage }))

    const run = async () => {
      try {
        const loaded = await loadUsageAnalytics(period, asked)
        if (requestRef.current === requestId) {
          setResult({ ...loaded, loading: false })
        }
      } catch (error) {
        if (requestRef.current === requestId) {
          setResult({
            error: error instanceof Error ? error.message : String(error),
            loading: false,
            usage: null
          })
        }
      }
    }

    void run()
  }, [asked, enabled, period, reloadToken])

  const refresh = useCallback(() => setReloadToken(token => token + 1), [])

  return { ...result, refresh }
}

/** Settings ▸ Usage (the Command Center Usage panel, redesigned): the same totals, daily chart,
 *  models and skills, with the period and an agent filter above them and the Portal billing door
 *  below. Classic keeps the Command Center panel untouched. */
export function UsageSettings() {
  const { t } = useI18n()
  const portal = usePortalShell()
  const cc = t.commandCenter
  const owner = useSimplifiedOwner()
  const activeConnectionId = useStore($activeConnectionId)
  const { agents } = useSimplifiedAgents(EMPTY_SESSIONS)
  const [choice, setChoice] = useState<PeriodChoice>(30)
  const period: UsagePeriod = choice === CUSTOM ? 30 : choice
  const [agentId, setAgentId] = useState(ALL_AGENTS)
  const billing = useBillingState(portal)
  const billingData = billing.data?.ok ? billing.data.data : undefined
  const billingUrl = billingData?.portal_url ?? FALLBACK_PORTAL_BILLING_URL

  const machineAgents = useMemo(
    () => agents.filter(agent => agent.connectionId === (owner ?? activeConnectionId)),
    [activeConnectionId, agents, owner]
  )

  useEffect(() => {
    if (agentId !== ALL_AGENTS && !machineAgents.some(agent => agent.id === agentId)) {
      setAgentId(ALL_AGENTS)
    }
  }, [agentId, machineAgents])

  const asked = useAgentScopes(agentId, machineAgents)
  const { error, loading, refresh, usage } = useAgentUsage(period, asked, choice !== CUSTOM)

  return (
    <SettingsContent>
      <SettingsPageDescription>{cc.sectionEntries.usage.detail}</SettingsPageDescription>
      <SettingsOverview>
        <SettingsCard>
          <div className="usage-settings-toolbar">
            <SegmentedControl
              onChange={id => setChoice(id === CUSTOM ? CUSTOM : (Number(id) as UsagePeriod))}
              options={[
                ...PERIODS.map(value => ({ id: String(value), label: cc.days(value) })),
                { id: CUSTOM, label: cc.spendWindow.custom }
              ]}
              value={String(choice)}
            />
            {machineAgents.length > 0 && (
              <Select onValueChange={setAgentId} value={agentId}>
                <SelectTrigger aria-label={cc.agentLabel} className="h-7 w-44 text-xs" size="sm">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent align="end">
                  <SelectItem value={ALL_AGENTS}>{cc.allAgents}</SelectItem>
                  {machineAgents.map(agent => (
                    <SelectItem key={agent.id} value={agent.id}>
                      {agent.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            )}
          </div>
          <div className="global-settings-card-body usage-settings-panel">
            {choice === CUSTOM ? (
              <SpendWindow scopes={asked} />
            ) : (
              <UsagePanel error={error} loading={loading} onRefresh={refresh} period={period} usage={usage} />
            )}
            <Button
              className="mt-3 text-(--portal-text-brand)"
              onClick={() => openExternal(billingUrl)}
              size="xs"
              type="button"
              variant="text"
            >
              {cc.portalBilling}
              <ExternalLink className="size-3.5" />
            </Button>
          </div>
        </SettingsCard>
      </SettingsOverview>
    </SettingsContent>
  )
}
