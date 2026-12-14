import type { ConnectorCheckRecord, ConnectorCheckResult } from '@hermes/shared'
import { useMutation, useQuery } from '@tanstack/react-query'

import type { ProfileScope } from '@/hermes'
import { queryClient } from '@/lib/query-client'

import type { AccountRow, ToolInput } from '../types'

import { connectorChecksQueryKey } from './keys'
import { connectorChecks, runConnectorCheck } from './rpc'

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

/** The tools a check may run: on Hermes' read-only list AND marked read in this app's listing. */
export function checkableTools(readTools: readonly string[], listing: readonly ToolInput[]): ToolInput[] {
  const allowed = new Set(readTools)

  return listing.filter(tool => !tool.deprecated && tool.facet === 'read' && allowed.has(tool.slug))
}

/** The accounts a check may address: signed in, not retired. An app's only account may be unnamed. */
export function checkAccounts(accounts: readonly AccountRow[]): AccountRow[] {
  return accounts.filter(account => account.status === 'active' && !account.disabled)
}

/** The record key the backend uses for an account: its alias, or "" for an unnamed one. */
export const checkKey = (account: Pick<AccountRow, 'alias'>) => account.alias ?? ''

export interface AccessChecksView {
  failed: boolean
  loading: boolean
  readTools: readonly string[]
  records: ReadonlyMap<string, ConnectorCheckRecord>
}

const NO_TOOLS: readonly string[] = []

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
    loading: query.isPending && slug !== null,
    readTools: query.data?.read_tools ?? NO_TOOLS,
    records: new Map((query.data?.records ?? []).map(record => [record.account, record]))
  }
}

export interface CheckRequest {
  account: null | string
  arguments: Record<string, string>
  tool: string
}

export function useRunAccessCheck(scope: ProfileScope, slug: string) {
  return useMutation<ConnectorCheckResult, Error, CheckRequest>(
    {
      mutationFn: request =>
        runConnectorCheck(scope, { account: request.account, arguments: request.arguments, slug, tool: request.tool }),
      onSettled: () => void queryClient.invalidateQueries({ queryKey: connectorChecksQueryKey(scope, slug) })
    },
    queryClient
  )
}
