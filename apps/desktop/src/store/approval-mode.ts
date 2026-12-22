import { atom } from 'nanostores'

export type ApprovalMode = 'manual' | 'off' | 'smart'
export type ApprovalModeRequester = (method: string, params?: Record<string, unknown>) => Promise<unknown>

/** The agent an approval mode belongs to: a profile on ONE gateway. `default` on Box and `default`
 *  on This device are different agents with their own `approvals.mode`, so a bare profile name
 *  cannot key the cache (#166589). A blank connection is the window's own (`local`). As in
 *  `SessionOwnerRoute`, `targetProfile` is the backend profile when a remote override serves the
 *  Desktop-side `profile` under another name; the mode is that backend profile's. */
export interface ApprovalOwner {
  connectionId?: null | string
  profile: string
  targetProfile?: string
}

const APPROVAL_MODES = new Set<ApprovalMode>(['manual', 'smart', 'off'])
const revisions = new Map<string, number>()
const managedRevisions = new Map<string, number>()
const confirmedModes = new Map<string, ApprovalMode>()

/** Keyed by `approvalModeKey(owner)`. */
export const $approvalModes = atom<Record<string, ApprovalMode>>({})
export const $approvalModesManaged = atom<Record<string, boolean>>({})

function profileKey(profile: string): string {
  return profile.trim() || 'default'
}

/** The backend profile `owner`'s mode is read from and written to. */
function backendProfile({ profile, targetProfile }: ApprovalOwner): string {
  return targetProfile?.trim() || profile
}

export function approvalModeKey(owner: ApprovalOwner): string {
  return `${owner.connectionId?.trim() || 'local'}::${profileKey(backendProfile(owner))}`
}

/** Whether `owner`'s mode has been read from (or written to) its gateway in this snapshot. */
export function approvalModeRead(modes: Readonly<Record<string, ApprovalMode>>, owner: ApprovalOwner): boolean {
  return approvalModeKey(owner) in modes
}

/** Whether `owner`'s mode is pinned by administrator managed config in the last snapshot. */
export function approvalModeManagedIn(managed: Readonly<Record<string, boolean>>, owner: ApprovalOwner): boolean {
  return Boolean(managed[approvalModeKey(owner)])
}

export function approvalModeRevision(owner: ApprovalOwner): number {
  return revisions.get(approvalModeKey(owner)) ?? 0
}

/** The cached mode for `owner` in a `$approvalModes` snapshot; an unread agent reads Smart. */
export function approvalModeIn(modes: Readonly<Record<string, ApprovalMode>>, owner: ApprovalOwner): ApprovalMode {
  return modes[approvalModeKey(owner)] ?? 'smart'
}

// The gateway's `config.get` / `config.set` are `@_profile_scoped`: a request with no `profile`
// param resolves to the profile the backend was *launched* with. So an unscoped read/write targets
// the launch profile no matter which profile the menu is showing — the UI ends up displaying one
// profile's mode for all of them and a write silently edits the launch profile (#125969). Name the
// profile the call is for; a blank name IS the launch profile, so omit the param (keeping the
// backend's os.environ / session precedence) — the same rule `api/client.ts`'s `profileScoped()` uses.
function scopeToProfile(profile: string, params: Record<string, unknown>): Record<string, unknown> {
  const name = profile.trim()

  return name ? { ...params, profile: name } : params
}

function nextRevision(key: string): number {
  const revision = (revisions.get(key) ?? 0) + 1
  revisions.set(key, revision)

  return revision
}

function nextManagedRevision(key: string): number {
  const revision = (managedRevisions.get(key) ?? 0) + 1
  managedRevisions.set(key, revision)

  return revision
}

function normalizeApprovalMode(value: unknown): ApprovalMode {
  const normalized = String(value ?? '')
    .trim()
    .toLowerCase() as ApprovalMode

  return APPROVAL_MODES.has(normalized) ? normalized : 'manual'
}

export function approvalModeForOwner(owner: ApprovalOwner): ApprovalMode {
  return approvalModeIn($approvalModes.get(), owner)
}

function cacheApprovalMode(key: string, mode: ApprovalMode): void {
  $approvalModes.set({ ...$approvalModes.get(), [key]: mode })
}

function setApprovalModeManaged(key: string, managed: boolean): void {
  const current = $approvalModesManaged.get()

  if (managed) {
    if (current[key] === true) {
      return
    }

    $approvalModesManaged.set({ ...current, [key]: true })

    return
  }

  if (!(key in current)) {
    return
  }

  const { [key]: _dropped, ...rest } = current
  $approvalModesManaged.set(rest)
}

// A failed write returns to what the gateway last said; with nothing read yet the mode is unread
// again, not an assumed Smart.
function rollBackApprovalMode(key: string): void {
  const confirmed = confirmedModes.get(key)

  if (confirmed) {
    cacheApprovalMode(key, confirmed)

    return
  }

  const { [key]: _failed, ...rest } = $approvalModes.get()
  $approvalModes.set(rest)
}

export function reconcileApprovalModeForOwner(owner: ApprovalOwner, value: unknown): ApprovalMode {
  const key = approvalModeKey(owner)
  const mode = normalizeApprovalMode(value)
  nextRevision(key)
  confirmedModes.set(key, mode)
  cacheApprovalMode(key, mode)

  return mode
}

/** Drop `owner`'s cached mode: its gateway went away, so the last read no longer describes it. A
 *  read or write still in flight for it is superseded. */
export function forgetApprovalModeForOwner(owner: ApprovalOwner): void {
  const key = approvalModeKey(owner)

  if (!(key in $approvalModes.get()) && !(key in $approvalModesManaged.get()) && !confirmedModes.has(key)) {
    return
  }

  nextRevision(key)
  nextManagedRevision(key)
  confirmedModes.delete(key)
  setApprovalModeManaged(key, false)
  rollBackApprovalMode(key)
}

/** `requestGateway` must reach `owner`'s gateway; the params name only its profile. */
export async function syncApprovalModeForOwner(
  requestGateway: ApprovalModeRequester,
  owner: ApprovalOwner
): Promise<ApprovalMode> {
  const key = approvalModeKey(owner)
  const revision = nextRevision(key)
  const managedRevision = nextManagedRevision(key)

  const result = (await requestGateway(
    'config.get',
    scopeToProfile(backendProfile(owner), { key: 'approvals.mode' })
  )) as {
    managed?: boolean
    value?: string
  }

  const mode = normalizeApprovalMode(result?.value)

  if (revisions.get(key) === revision) {
    confirmedModes.set(key, mode)
    cacheApprovalMode(key, mode)
  }

  // `session.info` updates mode without carrying `managed`, so keep its revision separate.
  if (managedRevisions.get(key) === managedRevision) {
    setApprovalModeManaged(key, result?.managed === true)
  }

  return mode
}

export async function setApprovalModeForOwner(
  requestGateway: ApprovalModeRequester,
  owner: ApprovalOwner,
  mode: ApprovalMode
): Promise<ApprovalMode> {
  const key = approvalModeKey(owner)
  const revision = nextRevision(key)
  cacheApprovalMode(key, mode)

  try {
    const result = (await requestGateway(
      'config.set',
      scopeToProfile(backendProfile(owner), { key: 'approvals.mode', value: mode })
    )) as { value?: string }

    const authoritative = normalizeApprovalMode(result?.value)

    if (revisions.get(key) === revision) {
      confirmedModes.set(key, authoritative)
      cacheApprovalMode(key, authoritative)
    }

    return authoritative
  } catch (error) {
    if (revisions.get(key) === revision) {
      rollBackApprovalMode(key)
    }

    throw error
  }
}
