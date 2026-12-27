import type {
  ConnectionOperationStatus,
  ConnectionSettleReason,
  ConnectionUpdatePayload,
  ConnectorsConnectResult
} from '@hermes/shared'
import { atom } from 'nanostores'

import type { ProfileScope } from '@/hermes'
import { type ConnectionTarget, parseConnectionTarget } from '@/store/connection-request'
import { noteFreeTierAppConnected } from '@/store/free-tier-sign-in'
import { activeGatewayConnectionId } from '@/store/gateway'
import { normalizeProfileKey } from '@/store/profile'

import { invalidateConnectors } from './keys'
import { accountOperationStatus, connectorOwner } from './rpc'

/** What started an operation, so a retry sends the same request and the backend reuses that operation. */
export interface AccountOperationRequest {
  alias?: string
  connectionId?: string
  reconnect: boolean
}

export interface AccountOperation {
  connectors: string[]
  deadlineAt: number
  opId: string
  request: AccountOperationRequest
  /** Where the sign-in started, fixed before its first await: every later call and every page lookup uses it.
   *  Every start sets it; absent only on a hand-built operation, which resolves its `scope` instead. */
  owner?: AccountOperationOwner
  /** Where the browser's return shows the user; absent means the app's Connectors page. */
  returnRoute?: string
  scope: ProfileScope
  seq: number
  settled: boolean
  settledBy: ConnectionSettleReason | null
  targets: ConnectionTarget[]
}

/** `route` is the backend the sign-in lives on (status, wake, cancel go there); `key` is its (connection,
 *  profile), so another machine's same-named profile neither shows nor cancels it. */
export interface AccountOperationOwner {
  key: string
  route: ProfileScope
}

export const $accountOperations = atom<Readonly<Record<string, AccountOperation>>>({})

export const $abandonedConnects = atom<readonly string[]>([])

export function abandonConnect(slugs: readonly string[]): void {
  const kept = $abandonedConnects.get().filter(slug => !slugs.includes(slug))

  $abandonedConnects.set([...kept, ...slugs])
}

function resumeConnect(slugs: readonly string[]): void {
  const next = $abandonedConnects.get().filter(slug => !slugs.includes(slug))

  if (next.length !== $abandonedConnects.get().length) {
    $abandonedConnects.set(next)
  }
}

const parseTargets = (targets: ConnectionUpdatePayload['targets']): ConnectionTarget[] =>
  targets.map(parseConnectionTarget).filter((target): target is ConnectionTarget => target !== null)

// A bare profile name rides the active connection, so `'home'` and `{connectionId: <active>, profile: 'home'}` are
// the same backend and must match.
function resolvedScopeKey(scope: ProfileScope): string {
  const active = activeGatewayConnectionId() ?? 'local'

  if (scope instanceof Object) {
    return `${(scope.connectionId ?? '').trim() || 'local'}::${normalizeProfileKey(scope.profile)}`
  }

  return `${active}::${normalizeProfileKey(scope)}`
}

/** The owner of a sign-in started now from `scope`; read it before the start's first await. */
export const accountOperationOwner = (scope: ProfileScope): AccountOperationOwner => ({
  key: resolvedScopeKey(scope),
  route: connectorOwner(scope)
})

/** The open (else newest) operation for one app in one profile scope; other profiles' sign-ins are not this one's. */
export function accountOperationFor(
  operations: Readonly<Record<string, AccountOperation>>,
  slug: string,
  scope: ProfileScope
): AccountOperation | null {
  const key = resolvedScopeKey(scope)

  const mine = Object.values(operations).filter(
    operation =>
      operation.connectors.includes(slug) && (operation.owner?.key ?? resolvedScopeKey(operation.scope)) === key
  )

  return mine.find(operation => !operation.settled) ?? mine[mine.length - 1] ?? null
}

const RETRYABLE: readonly ConnectionTarget['state'][] = ['failed', 'expired']

/**
 * An open operation whose every target failed or expired: nothing waits on a browser, and the backend keeps it
 * open so the same request can mint a fresh link. Only that request may run again; another account may not start.
 */
export const retryable = (operation: AccountOperation | null): operation is AccountOperation =>
  operation !== null &&
  !operation.settled &&
  operation.targets.length > 0 &&
  operation.targets.every(target => RETRYABLE.includes(target.state))

/** The account a retryable operation repairs, by the id its request named; null for an add or an app-level start. */
export const retryableAccount = (operation: AccountOperation | null): null | string =>
  retryable(operation) ? (operation.request.connectionId ?? null) : null

export function startAccountOperation(
  scope: ProfileScope,
  connectors: readonly string[],
  snapshot: ConnectorsConnectResult,
  request: AccountOperationRequest = { reconnect: false },
  returnRoute?: string,
  owner: AccountOperationOwner = accountOperationOwner(scope)
): AccountOperation {
  const operation: AccountOperation = {
    connectors: [...connectors],
    deadlineAt: snapshot.deadline_at,
    opId: snapshot.op_id,
    owner,
    request,
    returnRoute,
    scope,
    seq: snapshot.seq,
    settled: snapshot.settled,
    settledBy: snapshot.settled_by ?? null,
    targets: parseTargets(snapshot.targets)
  }

  resumeConnect(operation.connectors)

  const kept = Object.entries($accountOperations.get()).filter(
    ([, previous]) => !previous.settled || !previous.connectors.some(slug => operation.connectors.includes(slug))
  )

  $accountOperations.set({ ...Object.fromEntries(kept), [operation.opId]: operation })
  refetchOnSettle(operation)

  return operation
}

function carryLink(held: ConnectionTarget | undefined, target: ConnectionTarget): ConnectionTarget {
  if (!held) {
    return target
  }

  const reissued = target.state === 'initiated' && held.state !== 'initiated'

  return {
    ...target,
    connectUrl: target.connectUrl ?? (reissued ? null : held.connectUrl),
    connectionId: target.connectionId || held.connectionId
  }
}

type SnapshotSource = 'broadcast' | 'reply'

function applySnapshot(
  opId: string,
  snapshot: Pick<ConnectionOperationStatus, 'deadline_at' | 'seq' | 'settled' | 'settled_by' | 'targets'>,
  source: SnapshotSource
): void {
  const current = $accountOperations.get()[opId]

  if (!current || (source === 'broadcast' ? snapshot.seq <= current.seq : snapshot.seq < current.seq)) {
    return
  }

  const held = new Map(current.targets.map(target => [target.name, target] as const))

  const next: AccountOperation = {
    ...current,
    deadlineAt: snapshot.deadline_at,
    seq: snapshot.seq,
    settled: snapshot.settled,
    settledBy: snapshot.settled_by ?? null,
    targets: parseTargets(snapshot.targets).map(target => carryLink(held.get(target.name), target))
  }

  $accountOperations.set({ ...$accountOperations.get(), [next.opId]: next })
  refetchOnSettle(next)
}

export function applyAccountConnectionUpdate(payload: ConnectionUpdatePayload): void {
  if (payload.owner.type !== 'account') {
    return
  }

  applySnapshot(payload.op_id, payload, 'broadcast')
}

export async function syncAccountOperation(opId: string): Promise<void> {
  const operation = $accountOperations.get()[opId]

  if (!operation) {
    return
  }

  try {
    const status = await accountOperationStatus(operation.owner?.route ?? operation.scope, opId)
    applySnapshot(opId, status, 'reply')
    // eslint-disable-next-line no-empty
  } catch {}
}

export function clearAccountOperation(opId: string): void {
  const operations = $accountOperations.get()

  if (!(opId in operations)) {
    return
  }

  const next = { ...operations }
  delete next[opId]
  $accountOperations.set(next)
}

function refetchOnSettle(operation: AccountOperation): void {
  if (!operation.settled) {
    return
  }

  // The first connect can create the identity the page opened without, so its bundled catalog and
  // empty rules are re-read too.
  invalidateConnectors(operation.scope, 'list', 'accounts', 'catalog', 'policy')

  if (operation.targets.some(target => target.state === 'connected')) {
    noteFreeTierAppConnected()
  }
}
