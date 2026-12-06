/**
 * The Hermes Cloud machines contract between the gateway's `/api/cloud/*` routes and the renderer.
 *
 * A Nous sign-in is pinned to ONE team, so the unit is an *account*: one person in one team.
 * The gateway the app is attached to (the local gateway for Desktop, the serving gateway for the
 * Webapp) holds every account, lists their machines and is the only writer of the auto-saved
 * `cloud` connections. The renderer implements this bridge once over those routes
 * (src/lib/cloud-machines-client.ts) for both shells.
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
  /** Which sign-in this account is: `install` = the Hermes install's own Nous login (the
   *  model-provider sign-in the gateway holds; removed only with `hermes auth logout nous`), or
   *  `added` = an extra Nous login added from the Machines page with the device-code sign-in. */
  source: 'added' | 'install'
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
  /** The gateway's own Hermes Cloud machine id, when it runs on one. */
  self: { machineId: null | string }
}

/** `POST /api/cloud/accounts/sign-in`: a Nous device-code sign-in for one more account. */
export interface CloudSignInStart {
  flowId: string
  userCode: string
  verificationUri: string
  verificationUriComplete: null | string
  /** Seconds the code stays valid. */
  expiresIn: number
  /** Seconds between status polls. */
  interval: number
}

/** `GET /api/cloud/accounts/sign-in/{flowId}`. */
export interface CloudSignInStatus {
  status: 'denied' | 'done' | 'error' | 'expired' | 'pending'
  account?: CloudAccount
  message?: string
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
  /** Start a Nous device-code sign-in for one more account (one person in one team). */
  startSignIn: () => Promise<CloudSignInStart>
  pollSignIn: (flowId: string) => Promise<CloudSignInStatus>
  cancelSignIn: (flowId: string) => Promise<void>
  /** Sign an `added` account out: the gateway revokes it and removes the connections it saved
   *  for it automatically (connections the user saved by hand stay). */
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
