/**
 * The Hermes Cloud machines contract between Electron and the renderer.
 *
 * A Nous Portal sign-in is pinned to ONE team (the portal mints a token per org), so the
 * unit Desktop holds is an *account*: one person in one team. Several can be signed in at
 * once (two people, or one person's two teams). Each account's machines are discovered with
 * its own bearer and, once listed, every connectable machine is saved as a `cloud` connection
 * by the main process, so the sidebar roster and Saved connections pick it up with no extra
 * step. Electron is the authority for accounts, discovery and the auto-saved rows; the
 * renderer reads snapshots and listens for `onChanged`.
 */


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
  /** Which sign-in this account is: `provider` = the local Hermes install's own Nous Portal
   *  login (the model-provider sign-in, held by the local gateway, which lists, connects and
   *  creates through `/api/cloud/agents*`; no extra browser step), or `desktop` = an extra
   *  account added here through the `hermes-desktop` browser sign-in. The provider account is
   *  never removed by `removeAccount` (that is `hermes auth logout nous`). */
  source: 'desktop' | 'provider'
  /** False while the portal cannot yet mint machine tokens for this account's sign-in (an older
   *  portal answering `unauthorized_client` to a provider exchange): its machines list, and
   *  Connect offers the desktop sign-in instead. */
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
}

export interface CloudAccountSnapshot {
  account: CloudAccount
  machines: CloudMachine[]
  /** `idle` before the first listing; `error` keeps the last good `machines`. */
  state: 'error' | 'idle' | 'loading' | 'ready'
  error: null | string
  /** ms since epoch of the last successful listing. */
  listedAt: null | number
}

export interface CloudMachinesSnapshot {
  portalBaseUrl: string
  accounts: CloudAccountSnapshot[]
}

/** `GET /api/agents/eligibility`'s `eligibility`, as create needs it. */
export interface CloudMachineSize {
  value: string
  label: string
  description: string
  vcpu: number
  ramGb: number
  diskGb: number
  priceUsdPerDay: { running: number; stopped: number }
  includedInPlan: boolean
  isDefault: boolean
  available: boolean
  unavailableReason: 'insufficient_balance' | 'rollout_capacity' | null
}

export interface CloudMachineModel {
  value: string
  label: string
  isDefault: boolean
}

export interface CloudMachineEligibility {
  canCreate: boolean
  blockedReason: 'insufficient_balance' | 'rollout_capacity' | null
  minBalanceUsd: null | number
  waitlisted: boolean
  capacityReached: boolean
  options: { sizes: CloudMachineSize[]; models: CloudMachineModel[] } | null
}

export interface CloudCreateMachineInput {
  accountId: string
  name: string
  size?: string
  model?: string
}

/** A refused create/start carries the portal's code so the UI can say what to do. */
export interface CloudMachineActionError {
  code:
    | 'agent_limit_reached'
    | 'capacity_unavailable'
    | 'create_in_progress'
    | 'create_refused'
    | 'insufficient_balance'
    | 'insufficient_scope'
    | 'internal_error'
    | 'invalid_request'
    | 'rollout_capacity'
    | 'temporarily_unavailable'
    | string
  message: string
  minBalanceUsd?: number
}

export interface CloudMachinesBridge {
  /** Every signed-in account and its last listing; never touches the network. */
  snapshot: () => Promise<CloudMachinesSnapshot>
  /** Re-list one account (or all). Resolves with the new snapshot. */
  refresh: (accountId?: string) => Promise<CloudMachinesSnapshot>
  /** Browser sign-in for one more account/team; requests `agents:write` so create works.
   *  `upgradeAccountId` re-runs it for an account that lacks write scope or is provider-only. */
  addAccount: (options?: { upgradeAccountId?: string }) => Promise<{ account: CloudAccount | null; cancelled: boolean }>
  /** Sign one account out: revokes its refresh token and removes the connections Desktop
   *  saved for it automatically (connections the user saved by hand stay). */
  removeAccount: (accountId: string) => Promise<CloudMachinesSnapshot>
  eligibility: (accountId: string) => Promise<CloudMachineEligibility>
  /** One Idempotency-Key per call, reused on its own retries. Resolves with the new
   *  machine (usually still STARTING); rejects with a CloudMachineActionError. */
  createMachine: (input: CloudCreateMachineInput) => Promise<CloudMachine>
  getMachine: (accountId: string, machineId: string) => Promise<CloudMachine>
  startMachine: (accountId: string, machineId: string) => Promise<CloudMachine>
  /** Fires after any account, listing or auto-saved connection change. */
  onChanged: (callback: (snapshot: CloudMachinesSnapshot) => void) => () => void
}
