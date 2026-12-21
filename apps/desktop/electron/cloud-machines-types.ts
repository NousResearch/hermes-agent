/**
 * The Hermes Cloud machines contract between the gateway's `/api/cloud/*` routes and the renderer.
 *
 * A Nous sign-in is pinned to ONE team, so the unit is an *account*: one person in one team.
 * The gateway the app is attached to (the local gateway for Desktop, the serving gateway for the
 * Webapp) holds the install's own Nous login, lists its machines and is the only writer of the
 * auto-saved `cloud` connections. The renderer implements this bridge once over those routes
 * (src/lib/cloud-machines-client.ts) for both shells.
 */

/** The server-owned machine link a saved row carries once the gateway's sync names it. */
export interface CloudMachineLink {
  accountId: string
  machineId: string
}

/** Normalize and deduplicate per-machine disconnect suppression entries. */
export function normalizeDisconnectedCloudMachines(raw: unknown): CloudMachineLink[] {
  if (!Array.isArray(raw)) {
    return []
  }

  const seen = new Set<string>()
  const out: CloudMachineLink[] = []

  for (const item of raw) {
    if (!item || typeof item !== 'object' || Array.isArray(item)) {
      continue
    }

    const row = item as Record<string, unknown>

    if (typeof row.accountId !== 'string' || typeof row.machineId !== 'string') {
      continue
    }

    const accountId = row.accountId.trim()
    const machineId = row.machineId.trim()
    const key = `${accountId}\0${machineId}`

    if (!accountId || !machineId || seen.has(key)) {
      continue
    }

    seen.add(key)
    out.push({ accountId, machineId })
  }

  return out
}

/** Registry field spread for `disconnectedCloudMachines`, omitted when empty. */
export function disconnectedCloudMachinesField(raw: unknown): { disconnectedCloudMachines?: CloudMachineLink[] } {
  const entries = normalizeDisconnectedCloudMachines(raw)

  return entries.length > 0 ? { disconnectedCloudMachines: entries } : {}
}

/**
 * THE identity for "is this saved row a Hermes Cloud machine": its `cloudAccountId` +
 * `cloudMachineId`, whatever its `kind`. A hand-saved `remote` row the sync adopted keeps its kind,
 * label and sign-in, and is still dialled with the machine pass and never woken by background polls.
 */
export function cloudMachineLink(
  row: null | undefined | { cloudAccountId?: unknown; cloudMachineId?: unknown }
): CloudMachineLink | null {
  const accountId = typeof row?.cloudAccountId === 'string' ? row.cloudAccountId.trim() : ''
  const machineId = typeof row?.cloudMachineId === 'string' ? row.cloudMachineId.trim() : ''

  return accountId && machineId ? { accountId, machineId } : null
}

/** Server-owned auto-label provenance carried on the `local` row only (absent when malformed). */
export function cloudSelfFields(
  kind: unknown,
  row: null | undefined | { cloudSelfAccountId?: unknown; cloudSelfLabel?: unknown }
): { cloudSelfAccountId?: string; cloudSelfLabel?: string } {
  if (kind !== 'local') {
    return {}
  }

  const accountId = typeof row?.cloudSelfAccountId === 'string' ? row.cloudSelfAccountId.trim() : ''
  const label = typeof row?.cloudSelfLabel === 'string' ? row.cloudSelfLabel.trim() : ''

  return accountId && label ? { cloudSelfAccountId: accountId, cloudSelfLabel: label } : {}
}

export interface CloudOrg {
  id: string
  slug: null | string
  name: string
  isPersonal: boolean
  /** OWNER | ADMIN | MEMBER */
  role: string
}

/** One signed-in Nous Portal account: a person (`userId`, the token's `sub`) in one team. */
export interface CloudAccount {
  /** Stable key `${userId}:${org.id}`; the IPC handle for every per-account call. */
  id: string
  userId: string
  /** Display identity when the portal reported one (email or name), else null. */
  label: null | string
  org: CloudOrg
  /** True when the sign-in granted `agents:write` (create and start machines). */
  canCreate: boolean
  /** Which sign-in this account is: `install` = the Hermes install's own Nous login (the
   *  model-provider sign-in the gateway holds; removed only with `hermes auth logout nous`). */
  source: 'install'
  /** False while the portal cannot mint machine tokens for this account's sign-in (no Cloud
   *  scope, or an older portal answering `unauthorized_client` to the exchange). */
  canConnect: boolean
}

/** A machine as the Machines page shows it: the portal row plus Desktop's own facts. */
export interface CloudMachine {
  id: string
  name: string
  /** Portal lifecycle: STARTING | RUNNING | STOPPED | ERROR | ... */
  status: string
  /** null until the machine has a provisioned dashboard. */
  dashboardUrl: null | string
  /** active | degraded | down | unknown */
  dashboardGatewayState: string
  accountId: string
  /** `null` when the machine cannot sleep or is not running. Listing never wakes it. */
  isSleeping: boolean | null
  /** The health monitor's last verdict: HEALTHY | DEGRADED | UNHEALTHY | UNKNOWN. */
  health: string
  /** The saved connection Desktop keeps for it, once it has a dashboard. */
  connectionId: null | string
  /** Saved earlier but missing from the account's latest listing (deleted or moved team). */
  missing: boolean
  /** Explicitly disconnected by the user; hidden from auto-discovery until reconnected or signed out. */
  disconnected: boolean
  /** The machine the gateway answering this listing IS ("This device"); never saved as a row. */
  self: boolean
}

export interface CloudAccountSnapshot {
  account: CloudAccount
  machines: CloudMachine[]
  /** `idle` before the first listing; `error` keeps the last good `machines`. */
  state: 'error' | 'idle' | 'loading' | 'ready'
  error: null | string
  /** Why the last listing failed, when the gateway names it: `cloud_scope_required` = this sign-in
   *  lacks the Hermes Cloud scope and must sign in again. */
  errorCode: null | string
  /** ms since epoch of the last successful listing. */
  listedAt: null | number
}

export interface CloudMachinesSnapshot {
  portalBaseUrl: string
  accounts: CloudAccountSnapshot[]
  /** True when the answering gateway persists `disconnectedCloudMachines` and serves `/connect`. */
  canDisconnect?: boolean
  /** The gateway's own Hermes Cloud machine id when running on one, else null. */
  self: { machineId: null | string }
}

/** A refused start carries the portal's code so the UI can say what to do. */
export interface CloudMachineActionError {
  code: 'internal_error' | 'temporarily_unavailable' | string
  message: string
  minBalanceUsd?: number
}

export interface CloudMachinesBridge {
  /** The install account and its last listing; never touches the network. */
  snapshot: () => Promise<CloudMachinesSnapshot>
  /** Re-list the account. Resolves with the new snapshot. */
  refresh: (accountId?: string) => Promise<CloudMachinesSnapshot>
  /** Clear disconnect suppression for one machine and re-save it. Resolves with the new snapshot. */
  connectMachine: (accountId: string, machineId: string) => Promise<CloudMachinesSnapshot>
  startMachine: (accountId: string, machineId: string) => Promise<CloudMachine>
  /** Fires after any listing or auto-saved connection change. */
  onChanged: (callback: (snapshot: CloudMachinesSnapshot) => void) => () => void
}
