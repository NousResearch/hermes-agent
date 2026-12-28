import { PROFILE_ID_ARG_RE } from '@hermes/shared/profile-id'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useLayoutEffect, useRef } from 'react'

import { $apiRequestScope } from '@/api/client'
import { type AgentStarter, type CatalogRelease, getProfiles, installCatalogProfile } from '@/api/profiles'
import { agentMachine } from '@/app/agent-settings/landing'
import { startSimplifiedAgentSession } from '@/app/chat/sidebar/simplified-new-session-model'
import { useI18n } from '@/i18n'
import { dropBrowserProfilePrefs } from '@/lib/browser-profile-prefs'
import { dropMarketSkips } from '@/lib/market-skip-prefs'
import { setAgentStarters } from '@/store/agent-starters'
import { $freshDraftKey, stashSessionDraft } from '@/store/composer'
import { $activeConnectionId } from '@/store/connections'
import { refreshFleetRoster } from '@/store/fleet-roster'
import { openGatewayForAgent } from '@/store/gateway'
import { notifyError } from '@/store/notifications'
import { currentNewChatIntent, freshSessionServed, refreshProfiles } from '@/store/profile'

import { CAPABILITY_PROFILES_KEY, type CapabilityScope } from '../scope-selector'

import { useMarketCopy } from './market-copy'
import { useMarketReceipts } from './use-market-receipts'

export function useMarketAgents(scope: CapabilityScope) {
  const { t } = useI18n()
  const copy = useMarketCopy()
  const client = useQueryClient()
  const { owner, setupRoute, machineId, machine, queryKey, receipts } = useMarketReceipts(scope)
  const { connectionId } = owner
  const namesKey = [...queryKey, 'names']
  const names = useQuery({
    queryKey: namesKey,
    enabled: !scope.resolving,
    networkMode: 'always',
    retry: false,
    staleTime: 0,
    queryFn: async () => (await getProfiles(owner)).profiles.map(row => row.name)
  })

  const pending = useRef(new Set<string>())
  async function add(
    id: string,
    name: string,
    displayName?: string,
    release?: CatalogRelease,
    starters?: readonly AgentStarter[]
  ) {
    if (scope.resolving) {
      throw new Error(copy.offline)
    }
    if (!PROFILE_ID_ARG_RE.test(name) || name === 'default') {
      throw new Error(t.profiles.invalidName(t.profiles.nameHint))
    }
    const key = `${machineId}::${name}`
    const known = client.getQueryData<string[]>(namesKey)
    if (pending.current.has(key) || known?.some(existing => existing.toLowerCase() === name)) {
      throw new Error(copy.taken)
    }

    pending.current.add(key)
    try {
      const title = displayName?.trim()
      const profile = title ? { id, name, display_name: title } : { id, name }
      const result = await installCatalogProfile({ ...profile, ...release }, owner)
      if (!PROFILE_ID_ARG_RE.test(result.name) || result.name === 'default') {
        throw new Error(copy.offline)
      }
      dropBrowserProfilePrefs(result.name, connectionId)
      if (connectionId) {
        dropMarketSkips(connectionId, result.name, client)
      }
      const recipeStarters =
        starters ?? client.getQueryData<typeof receipts.data>(queryKey)?.entries?.find(row => row.name === id)?.starters
      if (recipeStarters !== undefined) {
        setAgentStarters(connectionId, result.name, recipeStarters)
      }
      // The POST is authoritative even if the subsequent directory refresh fails.
      client.setQueryData<typeof receipts.data>(
        queryKey,
        current =>
          current && {
            ...current,
            installed: [...current.installed.filter(row => row.name !== result.name), { ...profile, name: result.name }]
          }
      )
      client.setQueryData<string[]>(namesKey, current => current && [...new Set([...current, result.name])])
      const foreground = agentMachine($apiRequestScope.get().connectionId ?? $activeConnectionId.get()) === machineId
      if (foreground) {
        void refreshProfiles().catch(error => notifyError(error, t.profiles.failedLoad))
        void client.invalidateQueries({ queryKey: CAPABILITY_PROFILES_KEY })
      }
      void refreshFleetRoster({ force: true })
      void client.invalidateQueries({ queryKey: ['capabilities-agent-roster'] })
      void client.invalidateQueries({
        predicate: ({ queryKey: key }) => key[0] === 'agent-settings' && key[1] === machineId && key[3] === 'profiles'
      })
      return result
    } finally {
      pending.current.delete(key)
      // Another window may have taken this name since we read the list.
      void client.invalidateQueries({ queryKey: ['market-agents', connectionId] })
    }
  }

  // Do not steal focus if the user left the page or picked another agent during the dial.
  const page = `${machineId}::${scope.key}`
  const opening = useRef<{ page: string; attempt: number } | null>(null)
  useLayoutEffect(() => {
    opening.current = { page, attempt: 0 }
    return () => {
      opening.current = null
    }
  }, [page])

  async function chat(name: string, draft?: string) {
    if (scope.resolving || !PROFILE_ID_ARG_RE.test(name) || name === 'default') {
      throw new Error(copy.offline)
    }
    const current = opening.current
    if (current?.page !== page) {
      return false
    }
    const attempt = ++current.attempt
    const before = currentNewChatIntent()
    await openGatewayForAgent(connectionId, name, { activationLease: true, spawnPriority: 'foreground' })
    if (opening.current !== current || current.attempt !== attempt || currentNewChatIntent() !== before) {
      return false
    }

    // Observe the rotation before requesting a session: the controller may serve it
    // immediately. Only the first key owned by this request can receive the draft.
    let intent: number | undefined
    let seeded = false
    const stop = draft
      ? $freshDraftKey.listen(key => {
          const revision = currentNewChatIntent()
          if (!seeded && revision !== before && (intent === undefined || revision === intent)) {
            seeded = true
            stashSessionDraft(key, draft, [])
          }
        })
      : undefined
    try {
      startSimplifiedAgentSession({ connectionId, profile: name })
      intent = currentNewChatIntent()
      await freshSessionServed()
      return currentNewChatIntent() === intent && (!draft || seeded)
    } finally {
      stop?.()
    }
  }

  return {
    setupRoute,
    entries: receipts.data?.entries,
    receiptsPending: receipts.isPending,
    installed: receipts.data?.installed.filter(row => PROFILE_ID_ARG_RE.test(row.name) && row.name !== 'default') ?? [],
    names: names.data ?? [],
    loading: receipts.isPending || names.isPending,
    error: receipts.error?.message ?? names.error?.message ?? null,
    connectionId,
    machine,
    refresh: () => {
      void receipts.refetch()
      void names.refetch()
    },
    add,
    chat
  }
}
