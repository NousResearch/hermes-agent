import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import type { AnalyticsResponse } from '@/hermes'
import { useI18n } from '@/i18n'
import { ExternalLink } from '@/lib/icons'
import { $activeConnectionId } from '@/store/connections'
import { $activeGatewayProfile } from '@/store/profile'
import { usePortalShell } from '@/store/shell-variant'

import { useSimplifiedAgents, useSimplifiedOwner } from '../../chat/sidebar/use-simplified-agents'
import { UsagePanel } from '../../command-center'
import type { UsagePeriod } from '../../command-center/header'
import { openExternal } from '../billing/open-external'
import { FALLBACK_PORTAL_BILLING_URL, useBillingState } from '../billing/use-billing-state'
import { SettingsContent } from '../primitives'
import { SettingsOverview, SettingsPageDescription } from '../settings-card'

import { loadUsageAnalytics } from './load'

const PERIODS: readonly UsagePeriod[] = [7, 30, 90]
const ALL_AGENTS = 'all'

interface UsageResult {
  error: string
  loading: boolean
  usage: AnalyticsResponse | null
}

function useAgentUsage(period: UsagePeriod, agentId: string): UsageResult & { refresh: () => void } {
  const owner = useSimplifiedOwner()
  const activeConnectionId = useStore($activeConnectionId)
  const activeProfile = useStore($activeGatewayProfile)
  const { agents } = useSimplifiedAgents([])
  const [result, setResult] = useState<UsageResult>({ error: '', loading: true, usage: null })
  const [reloadToken, setReloadToken] = useState(0)
  const requestRef = useRef(0)

  // Only agents this window can reach on its connected machine; another machine's roster row
  // cannot answer for this machine's usage.
  const machineAgents = useMemo(
    () => agents.filter(agent => agent.connectionId === (owner ?? activeConnectionId)),
    [activeConnectionId, agents, owner]
  )
  const selectedAgent = machineAgents.find(agent => agent.id === agentId)
  const scopeKey = `${activeConnectionId ?? ''}\0${activeProfile}\0${machineAgents.map(agent => agent.id).join(',')}`

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- request-sequence sentinel, not mirrored atom state
  useEffect(() => {
    const requestId = requestRef.current + 1
    requestRef.current = requestId
    setResult(previous => ({ ...previous, error: '', loading: true }))

    const settle = (next: UsageResult) => {
      if (requestRef.current === requestId) {
        setResult(next)
      }
    }

    const load = async () => {
      const scopes = machineAgents.map(agent => ({
        connectionId: agent.connectionId,
        profile: agent.targetProfile || agent.profile
      }))
      const selectedScope = machineAgents.flatMap((agent, index) =>
        agent.id === selectedAgent?.id ? [scopes[index]] : []
      )[0]

      try {
        const { error, usage } = await loadUsageAnalytics(period, selectedScope ? [selectedScope] : scopes)

        settle({ error, loading: false, usage })
      } catch (error) {
        settle({ error: error instanceof Error ? error.message : String(error), loading: false, usage: null })
      }
    }

    void load()
  }, [machineAgents, period, scopeKey, selectedAgent, reloadToken])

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
  const { agents } = useSimplifiedAgents([])
  const [period, setPeriod] = useState<UsagePeriod>(30)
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

  const { error, loading, refresh, usage } = useAgentUsage(period, agentId)

  return (
    <SettingsContent>
      <SettingsPageDescription>{cc.sectionEntries.usage.detail}</SettingsPageDescription>
      <SettingsOverview>
        <div className="flex flex-wrap items-center justify-between gap-2 py-2">
          <SegmentedControl
            onChange={id => setPeriod(Number(id) as UsagePeriod)}
            options={PERIODS.map(value => ({ id: String(value), label: cc.days(value) }))}
            value={String(period)}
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
        <UsagePanel error={error} loading={loading} onRefresh={refresh} period={period} usage={usage} />
        <Button
          className="mt-3 self-start text-(--portal-text-brand)"
          onClick={() => openExternal(billingUrl)}
          size="xs"
          type="button"
          variant="text"
        >
          {cc.portalBilling}
          <ExternalLink className="size-3.5" />
        </Button>
      </SettingsOverview>
    </SettingsContent>
  )
}
