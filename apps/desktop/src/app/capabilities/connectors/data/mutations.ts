import type { ConnectorAccountsResult, ConnectorPolicyGetResult } from '@hermes/shared'
import { useCallback, useRef, useState } from 'react'

import type { ProfileScope } from '@/hermes'
import { translateNow } from '@/i18n'
import { queryClient } from '@/lib/query-client'
import { notifyError } from '@/store/notifications'

import type { AccountRow } from '../types'
import type { SaveResult } from '../use-tools-editor'

import {
  $accountOperations,
  abandonConnect,
  type AccountOperation,
  accountOperationOwner,
  clearAccountOperation,
  startAccountOperation
} from './account-operations'
import { accountsFor, memberDisabledTools, memberEnables, memberRevision, readPolicy } from './join'
import { connectorsAccountsQueryKey, connectorsPolicyQueryKey, invalidateConnectors } from './keys'
import { removeAccount, renameAccount, saveRules } from './own-rules'
import {
  asConnectorError,
  connectAccountConnectors,
  connectorAccounts,
  connectorOwner,
  connectorPolicy,
  type ConnectorRpcError,
  isConnectorReason,
  removeConnectorAccount,
  respondToAccountOperation,
  setConnectorPolicy
} from './rpc'

export type WriteOutcome = { error: ConnectorRpcError; ok: false } | { ok: true }

const failed = (error: ConnectorRpcError): WriteOutcome => ({ error, ok: false })

async function attempt<T>(run: () => Promise<T>): Promise<WriteOutcome> {
  try {
    await run()

    return { ok: true }
  } catch (error) {
    return failed(asConnectorError(error))
  }
}

interface WrittenRevision {
  after: string | undefined
  revision: string
}

const tokenFor = (written: null | WrittenRevision, seen: string | undefined): string | undefined =>
  written && written.after === seen ? written.revision : seen

const remember = (seen: string | undefined, revision: string | undefined): null | WrittenRevision =>
  revision === undefined ? null : { after: seen, revision }

function refusedSave(error: ConnectorRpcError): SaveResult {
  notifyError(error, translateNow('connectorsPage.tools.saveFailed'))

  return 'failed'
}

export interface ConnectorToolsSaver {
  onSave: (disabled: string[]) => Promise<SaveResult>
  reload: () => void
  theirs: string[] | null
}

export function useConnectorToolsSave(
  scope: ProfileScope,
  connector: string,
  seenRevision: string | undefined
): ConnectorToolsSaver {
  const [theirs, setTheirs] = useState<string[] | null>(null)
  const written = useRef<null | WrittenRevision>(null)

  const reload = useCallback(() => {
    setTheirs(null)
    invalidateConnectors(scope, 'policy')
  }, [scope])

  const onSave = useCallback(
    async (disabled: string[]): Promise<SaveResult> => {
      const expected = tokenFor(written.current, seenRevision)
      // The save and its conflict re-read stay on the machine the click happened on.
      const owner = connectorOwner(scope)

      if (expected === undefined) {
        return refusedSave(asConnectorError(new Error(translateNow('connectorsPage.dialog.rulesReadOnly'))))
      }

      try {
        const result = await saveRules(scope, owner, {
          gateway: () => setConnectorPolicy(owner, { connector, disabled_tools: disabled, type: 'tools' }, expected),
          person: (rules, agentId) =>
            rules.saveTools({ agentId, connector, disabledTools: disabled, expectedRevision: expected })
        })

        written.current = remember(seenRevision, result.revision)
      } catch (error) {
        if (!isConnectorReason(error, 'POLICY_CONFLICT')) {
          return refusedSave(asConnectorError(error))
        }

        try {
          const policy = readPolicy(await connectorPolicy(owner))

          written.current = remember(seenRevision, memberRevision(policy))
          setTheirs([...memberDisabledTools(policy, connector)])

          return 'conflict'
        } catch (reread) {
          return refusedSave(asConnectorError(reread))
        }
      }

      setTheirs(null)
      invalidateConnectors(scope, 'policy', 'list')

      return 'saved'
    },
    [connector, scope, seenRevision]
  )

  return { onSave, reload, theirs }
}

export interface ConnectorSwitch {
  pending: null | string
  setEnabled: (connector: string, enabled: boolean) => Promise<WriteOutcome>
}

export function useConnectorSwitch(scope: ProfileScope): ConnectorSwitch {
  const [pending, setPending] = useState<null | string>(null)
  const written = useRef<null | WrittenRevision>(null)

  const setEnabled = useCallback(
    async (connector: string, enabled: boolean): Promise<WriteOutcome> => {
      setPending(connector)
      // The read and the write it guards go to the machine the click happened on, even if the window moves between.
      const owner = connectorOwner(scope)

      try {
        return await attempt(async () => {
          const cached = queryClient.getQueryData<ConnectorPolicyGetResult>(connectorsPolicyQueryKey(scope))
          const rawPolicy = cached ?? (await connectorPolicy(owner))
          const policy = readPolicy(rawPolicy)
          const seen = memberRevision(policy)
          const expected = tokenFor(written.current, seen)

          if (expected === undefined) {
            throw new Error(translateNow('connectorsPage.dialog.rulesReadOnly'))
          }

          const change = (revision: string) =>
            setConnectorPolicy(owner, { connector, enabled, type: 'connector' }, revision)

          const saved = (revision: string) => {
            written.current = remember(seen, revision)
            invalidateConnectors(scope, 'policy', 'list')
          }

          if (enabled && !memberEnables(policy, connector)) {
            const rawMember = rawPolicy.layers.find(layer => layer.kind === 'member')
            const memberLayer =
              rawMember && rawMember.revision === expected
                ? {
                    ...(rawMember.body.mode === 'allow' ? { connectors: rawMember.body.connectors } : {}),
                    ...(rawMember.body.mode === 'deny'
                      ? { disabledConnectors: rawMember.body.disabled_connectors }
                      : {}),
                    mode: rawMember.body.mode,
                    revision: rawMember.revision
                  }
                : undefined

            // Off for every agent, by a rule from before each agent had its own switch. The gateway lifts that with
            // the same change; the person's login lifts only that, and the agent's own switch still follows.
            const lifted = await saveRules(scope, owner, {
              gateway: () => change(expected),
              person: (rules, agentId) => rules.turnAppOn({ agentId, connector, ...(memberLayer ? { memberLayer } : {}) })
            })

            saved(lifted.revision)

            if (lifted.by === 'gateway') {
              return
            }

            saved((await change(lifted.revision)).revision)
          } else {
            saved((await change(expected)).revision)
          }
        })
      } finally {
        setPending(null)
      }
    },
    [scope]
  )

  return { pending, setEnabled }
}

/**
 * The account list straight from the backend. A read already in flight may predate the last removal, so it is
 * cancelled rather than joined; the answer then refreshes the cache. A failed read throws.
 */
export async function readFreshAccounts(
  scope: ProfileScope,
  fetch: (scope: ProfileScope) => Promise<ConnectorAccountsResult> = connectorAccounts
): Promise<AccountRow[]> {
  const key = connectorsAccountsQueryKey(scope)
  await queryClient.cancelQueries({ queryKey: key })
  const data = await fetch(scope)
  queryClient.setQueryData(key, data)

  return data.accounts
}

/**
 * The one path every removal takes, one account or all: sign out the accounts the user confirmed, judged
 * against a fresh read. One already gone counts as done (an earlier try or a lost answer removed it); one
 * retired, moved to another app, or added since is never touched; an unreadable inventory is a failure.
 */
export async function disconnectConfirmed(
  slug: string,
  confirmedIds: readonly string[],
  readInventory: () => Promise<readonly AccountRow[]>,
  disconnect: (connectionId: string) => Promise<WriteOutcome>
): Promise<WriteOutcome> {
  let live: Set<string>

  try {
    live = new Set(accountsFor(await readInventory(), slug).map(row => row.connection_id))
  } catch (error) {
    return failed(asConnectorError(error))
  }

  for (const connectionId of confirmedIds) {
    if (!live.has(connectionId)) {
      continue
    }

    const outcome = await disconnect(connectionId)

    if (!outcome.ok) {
      return outcome
    }
  }

  return { ok: true }
}

export interface AccountDisconnect {
  /** `owner`: the route a multi-step removal captured when it started; absent means where the window is now. */
  disconnect: (connectionId: string, owner?: ProfileScope) => Promise<WriteOutcome>
  pending: boolean
}

export function useDisconnectAccount(scope: ProfileScope): AccountDisconnect {
  const [pending, setPending] = useState(false)

  const disconnect = useCallback(
    async (connectionId: string, owner: ProfileScope = connectorOwner(scope)): Promise<WriteOutcome> => {
      setPending(true)

      try {
        return await attempt(async () => {
          await removeAccount(scope, owner, connectionId)
          invalidateConnectors(scope, 'list', 'accounts')
        })
      } finally {
        setPending(false)
      }
    },
    [scope]
  )

  return { disconnect, pending }
}

export interface AccountRename {
  pending: null | string
  rename: (connectionId: string, alias: string) => Promise<WriteOutcome>
}

function writeAlias(scope: ProfileScope, connectionId: string, alias: null | string | undefined): void {
  queryClient.setQueryData<ConnectorAccountsResult>(connectorsAccountsQueryKey(scope), data =>
    data
      ? {
          ...data,
          accounts: data.accounts.map(row => (row.connection_id === connectionId ? { ...row, alias } : row))
        }
      : data
  )
}

/** Paints the new name in the accounts cache at once; the RPC answer reconciles it, a refusal restores the old one. */
export function useRenameAccount(scope: ProfileScope): AccountRename {
  const [pending, setPending] = useState<null | string>(null)
  // The newest rename per account; an older reply or rollback must not paint over it.
  const latest = useRef(new Map<string, number>())

  const rename = useCallback(
    async (connectionId: string, alias: string): Promise<WriteOutcome> => {
      const key = connectorsAccountsQueryKey(scope)

      const before = queryClient
        .getQueryData<ConnectorAccountsResult>(key)
        ?.accounts.find(row => row.connection_id === connectionId)

      const generation = (latest.current.get(connectionId) ?? 0) + 1
      const current = () => latest.current.get(connectionId) === generation

      latest.current.set(connectionId, generation)
      setPending(connectionId)
      await queryClient.cancelQueries({ queryKey: key })
      writeAlias(scope, connectionId, alias)

      try {
        const row = await renameAccount(scope, connectorOwner(scope), connectionId, alias)

        if (current()) {
          writeAlias(scope, connectionId, row.alias)
        }

        return { ok: true }
      } catch (error) {
        if (current()) {
          writeAlias(scope, connectionId, before?.alias)
        }

        return failed(asConnectorError(error))
      } finally {
        setPending(null)
        invalidateConnectors(scope, 'accounts')
      }
    },
    [scope]
  )

  return { pending, rename }
}

export type ConnectOutcome = { error: ConnectorRpcError; ok: false } | { ok: true; operation: AccountOperation }

export interface ConnectOptions {
  /** The account's name: a new account takes it; with `reconnect`, only that account is repaired. */
  alias?: string
  /** With `reconnect`, the existing account to repair; the only address an unnamed account has. */
  connectionId?: string
  reconnect?: boolean
  /** Where the browser's return shows the user; the Connectors page when absent. */
  returnRoute?: string
}

export interface ConnectorConnect {
  connect: (slug: string, options?: ConnectOptions) => Promise<ConnectOutcome>
  giveUp: (opId: string) => Promise<WriteOutcome>
  pending: null | string
}

export function useConnectConnector(scope: ProfileScope): ConnectorConnect {
  const [pending, setPending] = useState<null | string>(null)

  const connect = useCallback(
    async (slug: string, options?: ConnectOptions): Promise<ConnectOutcome> => {
      setPending(slug)
      // The machine and profile this sign-in starts on, fixed before any await: its later calls go there too.
      const owner = accountOperationOwner(scope)

      try {
        const request = {
          alias: options?.alias,
          connectionId: options?.connectionId,
          reconnect: options?.reconnect ?? false
        }

        const snapshot = await connectAccountConnectors(owner.route, [slug], request.reconnect, request)

        // The start already lists the new or repaired account as pending; the list must not wait for the settle.
        invalidateConnectors(scope, 'accounts')

        return {
          ok: true,
          operation: startAccountOperation(scope, [slug], snapshot, request, options?.returnRoute, owner)
        }
      } catch (error) {
        return { error: asConnectorError(error), ok: false }
      } finally {
        setPending(null)
      }
    },
    [scope]
  )

  const giveUp = useCallback(
    async (opId: string): Promise<WriteOutcome> => {
      const operation = $accountOperations.get()[opId]

      abandonConnect(operation?.connectors ?? [])
      clearAccountOperation(opId)

      // The cancel goes to the machine holding the sign-in, wherever the window is now.
      const outcome = await attempt(() =>
        respondToAccountOperation(operation?.owner?.route ?? scope, opId, { settled_by: 'continue' })
      )

      // Only a new sign-in's provisional account goes. A reconnect repairs an account the user already has, so
      // giving up on it (even once its link failed or expired) must leave that account in place.
      for (const target of operation?.request.reconnect ? [] : (operation?.targets ?? [])) {
        if (target.state !== 'connected' && target.connectionId) {
          await attempt(() => removeConnectorAccount(operation?.owner?.route ?? scope, target.connectionId))
        }
      }

      invalidateConnectors(scope, 'list', 'accounts')

      return outcome
    },
    [scope]
  )

  return { connect, giveUp, pending }
}
