import type { ConnectorAccountRow, ConnectorToolsResult } from '@hermes/shared'
import { useMutation, useQuery } from '@tanstack/react-query'
import { useCallback, useEffect, useMemo } from 'react'

import { GATEWAY_NOT_CONNECTED_MESSAGE } from '@/api/client'
import type { ProfileScope } from '@/hermes'
import { translateNow } from '@/i18n'
import { isMissingRpcMethod, isOutOfSyncRpcParams } from '@/lib/gateway-rpc'
import { queryClient } from '@/lib/query-client'
import { $freeTierTurnCompleted, noteFreeTierAppConnected } from '@/store/free-tier-sign-in'
import { notifyError } from '@/store/notifications'
import { $gatewayState } from '@/store/session'

import { catalogPhase, hostedPhase } from '../derive'
import { toolReadStatus } from '../derive-tools'
import type { HostedConnectorInput, HostedPhase, LocalServerInput, ToolInput, ToolsEditorStatus } from '../types'

import {
  type ConnectorPolicyView,
  connectorTitles,
  EMPTY_POLICY,
  joinHostedConnectors,
  pluginServerRows,
  readPolicy
} from './join'
import {
  CONNECTOR_GC_TIME,
  CONNECTOR_LIFETIMES,
  connectorsAccountsQueryKey,
  connectorsCatalogQueryKey,
  connectorsListQueryKey,
  connectorsPolicyQueryKey,
  connectorToolsQueryKey,
  invalidateConnectorApp,
  invalidateConnectors,
  PLUGIN_SERVERS_STALE_TIME,
  pluginServersQueryKey
} from './keys'
import { clearPersisted, seedOptions } from './persist'
import {
  asConnectorError,
  connectorAccounts,
  connectorCatalog,
  connectorPolicy,
  connectorTools,
  listConnectors,
  listMcpServers,
  mcpServerStatus
} from './rpc'

const CONNECTING_RETRIES = 5

const retryWhileConnecting = (count: number, error: Error): boolean =>
  count < CONNECTING_RETRIES && error.message === GATEWAY_NOT_CONNECTED_MESSAGE

const read = (of: keyof typeof CONNECTOR_LIFETIMES) => ({
  gcTime: CONNECTOR_GC_TIME,
  // The gateway on this computer answers without internet; a paused read would look like loading forever.
  // Not an app's tools: offline it answers with its old saved list, which would then count as fresh for a day.
  networkMode: of === 'tools' ? ('online' as const) : ('always' as const),
  refetchOnReconnect: true,
  refetchOnWindowFocus: CONNECTOR_LIFETIMES[of].focusRefetch,
  retry: retryWhileConnecting,
  retryDelay: (attempt: number) => Math.min(8000, 1000 * 2 ** attempt),
  staleTime: CONNECTOR_LIFETIMES[of].staleTime
})

/**
 * The account read as one state every entry path reads. `pending`: no list yet and a read is underway
 * (a first read, or a retry after a failure). `failed`: no list and the read stopped with an error, so
 * only a new read can help. `ready`: a list is held, empty or not; a background refresh, or its failure,
 * keeps the list it had (an account missing from it is judged by `accountsLoaded`).
 */
export type AccountsReadStatus = 'failed' | 'pending' | 'ready'

export function accountsReadStatus(read: { data: unknown; isError: boolean; isFetching: boolean }): AccountsReadStatus {
  if (read.data !== undefined) {
    return 'ready'
  }

  return read.isError && !read.isFetching ? 'failed' : 'pending'
}

export interface HostedConnectorsView {
  accounts: readonly ConnectorAccountRow[]
  /** The account list has answered and no read is in flight, so an account missing from it is gone. */
  accountsLoaded: boolean
  /** Where the account list stands; see `accountsReadStatus`. */
  accountsStatus: AccountsReadStatus
  /** Where the account list alone stands: once `ready`, the connected apps are known. */
  listPhase: HostedPhase
  listSlugs: ReadonlySet<string>
  /** The list and the catalog together: what the page can say about the apps it shows. */
  phase: HostedPhase
  policy: ConnectorPolicyView
  refetch: () => void
  retryRules: () => void
  rows: HostedConnectorInput[]
  rulesFailed: boolean
  rulesSignedOut: boolean
  titles: Record<string, string>
}

/** The hosted connector list read, shared by the Connectors page and every count of it, so a count
 *  never fetches what the page already has (and paints from the persisted seed when there is one). */
export function useConnectorsListQuery(scope: ProfileScope, enabled = true) {
  const listSeed = useMemo(() => seedOptions<Awaited<ReturnType<typeof listConnectors>>>(scope, 'list'), [scope])

  return useQuery({
    ...read('list'),
    ...listSeed,
    enabled,
    queryFn: () => listConnectors(scope).catch(reportVersionSkew),
    queryKey: connectorsListQueryKey(scope)
  })
}

export function useHostedConnectors(scope: ProfileScope): HostedConnectorsView {
  const catalogSeed = useMemo(
    () => seedOptions<Awaited<ReturnType<typeof connectorCatalog>>>(scope, 'catalog'),
    [scope]
  )

  const list = useConnectorsListQuery(scope)

  const catalog = useQuery({
    ...read('catalog'),
    ...catalogSeed,
    queryFn: () => connectorCatalog(scope),
    queryKey: connectorsCatalogQueryKey(scope)
  })

  const accounts = useQuery({
    ...read('accounts'),
    queryFn: () => connectorAccounts(scope),
    queryKey: connectorsAccountsQueryKey(scope)
  })

  // Rules exist only for an identity. The page list is empty until one does (no token, no gateway
  // read), so rules are asked for once it has rows.
  const listed = (list.data?.connectors.length ?? 0) > 0

  // The identity can appear outside this page (an agent connect in a chat). Until the list has rows,
  // every finished turn or connect re-reads the list, catalog and accounts, which then move to the signed-in routes.
  useEffect(
    () =>
      listed
        ? undefined
        : $freeTierTurnCompleted.listen(() => invalidateConnectors(scope, 'list', 'catalog', 'accounts')),
    [listed, scope]
  )

  // A list read is where the backend first sees an app this page never watched connect (an
  // authorization past the watch, a connect by link) and arms the sign-in offer; re-read when it is due.
  // Only after a read from the backend: saved or cached rows arrive before the read that arms it.
  const anyConnected = list.data?.connectors.some(connector => connector.connected) ?? false
  const readFromBackend = list.isFetchedAfterMount && !list.isFetching

  useEffect(() => {
    if (anyConnected && readFromBackend) {
      noteFreeTierAppConnected()
    }
  }, [anyConnected, readFromBackend, list.dataUpdatedAt])

  const policy = useQuery({
    ...read('policy'),
    enabled: listed,
    queryFn: () => connectorPolicy(scope),
    queryKey: connectorsPolicyQueryKey(scope)
  })

  const listError = list.error === null ? null : asConnectorError(list.error)
  // A backend without the call has no catalog to wait for or to retry.
  const catalogError =
    catalog.error === null || isMissingRpcMethod(catalog.error) ? null : asConnectorError(catalog.error)
  const policyError = policy.error === null ? null : asConnectorError(policy.error)
  const rulesFailed = policyError !== null

  const policyView = useMemo(() => (policy.data ? readPolicy(policy.data) : EMPTY_POLICY), [policy.data])

  const joined = useMemo(() => {
    const input = {
      accounts: accounts.data?.accounts ?? [],
      catalog: catalog.data?.connectors ?? [],
      list: list.data?.connectors ?? [],
      policy: policyView,
      rulesReadable: !rulesFailed
    }

    return { rows: joinHostedConnectors(input), titles: connectorTitles(input) }
  }, [accounts.data, catalog.data, list.data, policyView, rulesFailed])

  const listPhase = hostedPhase({
    available: list.data?.available,
    errored: listError !== null,
    pending: list.isPending,
    reason: (listError ? listError.reason : list.data?.reason) ?? null
  })

  const phase = catalogPhase(listPhase, {
    errored: catalogError !== null,
    listed,
    pending: catalog.isPending,
    reason: catalogError?.reason ?? null
  })

  const blanked = phase === 'signedOut' || phase === 'unavailable'

  useEffect(() => {
    if (phase === 'signedOut') {
      clearPersisted(scope)
    }
  }, [phase, scope])

  const listSlugs = useMemo(
    () => new Set(blanked ? [] : (list.data?.connectors ?? []).flatMap(row => (row.connector ? [row.connector] : []))),
    [blanked, list.data]
  )

  const refetch = useCallback(() => invalidateConnectors(scope, 'accounts', 'catalog', 'list', 'policy'), [scope])

  const retryRules = useCallback(() => invalidateConnectors(scope, 'policy'), [scope])

  return {
    accounts: accounts.data?.accounts ?? [],
    accountsLoaded: accounts.data !== undefined && !accounts.isFetching,
    accountsStatus: accountsReadStatus(accounts),
    listPhase,
    listSlugs,
    phase,
    policy: policyView,
    refetch,
    retryRules,
    rows: blanked ? [] : joined.rows,
    rulesFailed,
    rulesSignedOut: policyError?.reason === 'NEEDS_NOUS_AUTH',
    titles: joined.titles
  }
}

const NO_PLUGIN_SERVERS: LocalServerInput[] = []

export function usePluginServers(scope: ProfileScope, enabled = true): LocalServerInput[] {
  const plugins = useQuery({
    enabled,
    gcTime: CONNECTOR_GC_TIME,
    queryFn: async () => {
      const [list, runtime] = await Promise.all([listMcpServers(scope), mcpServerStatus(scope)])

      return pluginServerRows({ runtime: runtime.servers, servers: list.servers })
    },
    queryKey: pluginServersQueryKey(scope),
    retry: (count, error) =>
      count < 3 && error instanceof Error && error.message.includes(GATEWAY_NOT_CONNECTED_MESSAGE),
    retryDelay: 800,
    staleTime: PLUGIN_SERVERS_STALE_TIME
  })

  useEffect(() => {
    if (!enabled) {
      return
    }

    const queryKey = pluginServersQueryKey(scope)

    return $gatewayState.listen((next, prev) => {
      if (prev !== 'open' && next === 'open' && queryClient.getQueryState(queryKey)?.status === 'error') {
        void queryClient.invalidateQueries({ queryKey })
      }
    })
  }, [enabled, scope])

  return plugins.data ?? NO_PLUGIN_SERVERS
}

function reportVersionSkew(cause: unknown): never {
  if (isMissingRpcMethod(cause) || isOutOfSyncRpcParams(cause instanceof Error ? cause : String(cause))) {
    notifyError(cause, translateNow('connectorsPage.page.hostedFailedTitle'))
  }

  throw cause
}

export function connectorToolsQueryOptions(scope: ProfileScope, slug: string) {
  return {
    ...read('tools'),
    ...seedOptions<ConnectorToolsResult>(scope, 'tools', slug),
    queryFn: () => connectorTools(scope, slug),
    queryKey: connectorToolsQueryKey(scope, slug)
  }
}

export interface ConnectorToolsView {
  refresh: () => void
  retry: () => void
  signedOut: boolean
  status: ToolsEditorStatus | null
  tools: ToolInput[]
}

export function useConnectorTools(scope: ProfileScope, slug: null | string, listHasApp: boolean): ConnectorToolsView {
  const key = connectorToolsQueryKey(scope, slug ?? '')
  const options = useMemo(() => connectorToolsQueryOptions(scope, slug ?? ''), [scope, slug])

  const tools = useQuery({ ...options, enabled: slug !== null })

  const revalidate = useMutation({
    mutationFn: () => connectorTools(scope, slug ?? '', true),
    onError: error => notifyError(error, translateNow('connectorsPage.page.refreshFailed')),
    onSuccess: data => queryClient.setQueryData(key, data)
  })

  const error = tools.error === null ? null : asConnectorError(tools.error)
  const reason = error === null ? null : (error.reason ?? 'CONNECTOR_REQUEST_FAILED')

  return {
    refresh: () => revalidate.mutate(),
    retry: () => invalidateConnectorApp(scope, slug ?? ''),
    signedOut: reason === 'NEEDS_NOUS_AUTH',
    status:
      slug === null
        ? null
        : toolReadStatus({ hasData: tools.data !== undefined, listHasApp, pending: tools.isPending, reason }),
    tools: tools.data?.tools ?? []
  }
}
