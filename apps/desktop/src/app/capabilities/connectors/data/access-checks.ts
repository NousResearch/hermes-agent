import type {
  ConnectorCheckRecord,
  ConnectorCheckResult,
  ConnectorDraftResult,
  ConnectorItemTool
} from '@hermes/shared'
import { useMutation, useQuery } from '@tanstack/react-query'

import type { ProfileScope } from '@/hermes'
import { queryClient } from '@/lib/query-client'

import type { AccountRow, ToolInput } from '../types'

import { connectorChecksQueryKey } from './keys'
import { connectorChecks, runConnectorCheck, runConnectorDraft } from './rpc'

/** What the last access check proves about one account right now. */
export type CheckFreshness =
  | { at: number; kind: 'current' }
  | { at: number; kind: 'expired' }
  | { kind: 'failed' }
  | { kind: 'never' }

/** A success is proof only until it expires; an old one is shown as expired, never as current. */
export function checkFreshness(record: ConnectorCheckRecord | undefined, nowMs: number): CheckFreshness {
  if (record?.last_success_at == null || record.expires_at == null) {
    return record && record.last_status !== 'ok' ? { kind: 'failed' } : { kind: 'never' }
  }

  const at = record.last_success_at * 1000

  if (record.expires_at * 1000 <= nowMs) {
    return { at, kind: 'expired' }
  }

  return record.last_status === 'ok' ? { at, kind: 'current' } : { kind: 'failed' }
}

/** A tool a check may run, with the one id argument it reads its item by. */
export interface CheckTool {
  argument: string
  tool: ToolInput
}

/** The tools a check may run: Hermes' single-item reads that this app's listing still marks read. */
export function checkableTools(itemTools: readonly ConnectorItemTool[], listing: readonly ToolInput[]): CheckTool[] {
  const argument = new Map(itemTools.map(row => [row.tool, row.argument]))

  return listing
    .filter(tool => !tool.deprecated && tool.facet === 'read' && argument.has(tool.slug))
    .map(tool => ({ argument: argument.get(tool.slug) as string, tool }))
}

/** The accounts a check may address: signed in, not retired. An app's only account may be unnamed. */
export function checkAccounts(accounts: readonly AccountRow[]): AccountRow[] {
  return accounts.filter(account => account.status === 'active' && !account.disabled)
}

/** The record key the backend uses for an account: its connection id, never its reusable alias. */
export const checkKey = (account: Pick<AccountRow, 'connection_id'>) => account.connection_id

export interface AccessChecksView {
  failed: boolean
  itemTools: readonly ConnectorItemTool[]
  loading: boolean
  records: ReadonlyMap<string, ConnectorCheckRecord>
  retry: () => void
}

const NO_TOOLS: readonly ConnectorItemTool[] = []

export function useAccessChecks(scope: ProfileScope, slug: null | string): AccessChecksView {
  const query = useQuery(
    {
      enabled: slug !== null,
      queryFn: () => connectorChecks(scope, slug ?? ''),
      queryKey: connectorChecksQueryKey(scope, slug ?? ''),
      staleTime: 60_000
    },
    // The app's one client, passed directly: the drawer also renders where no provider wraps it.
    queryClient
  )

  return {
    failed: query.isError,
    itemTools: query.data?.item_tools ?? NO_TOOLS,
    loading: query.isPending && slug !== null,
    records: new Map((query.data?.records ?? []).map(record => [record.connection_id, record])),
    retry: () => void query.refetch()
  }
}

/** One read of one item as one account: what a result or a draft is bound to. */
export interface CheckRequest {
  connection_id: string
  item: string
  tool: string
}

/** A result belongs to the request that produced it; after any edit it no longer describes the form. */
export const sameRequest = (a: CheckRequest | undefined, b: CheckRequest | null) =>
  a !== undefined && b !== null && a.connection_id === b.connection_id && a.tool === b.tool && a.item === b.item

export function useRunAccessCheck(scope: ProfileScope, slug: string) {
  return useMutation<ConnectorCheckResult, Error, CheckRequest>(
    {
      mutationFn: request => runConnectorCheck(scope, { ...request, slug }),
      onSettled: () => void queryClient.invalidateQueries({ queryKey: connectorChecksQueryKey(scope, slug) })
    },
    queryClient
  )
}

export function useDraftReply(scope: ProfileScope, slug: string) {
  return useMutation<ConnectorDraftResult, Error, CheckRequest>(
    {
      mutationFn: request => runConnectorDraft(scope, { ...request, slug }),
      onSettled: () => void queryClient.invalidateQueries({ queryKey: connectorChecksQueryKey(scope, slug) })
    },
    queryClient
  )
}
