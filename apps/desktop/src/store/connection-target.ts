import type {
  CatalogApproved,
  CatalogAppState,
  CatalogScan,
  CatalogServerError,
  CatalogTier,
  ConnectionOperationTarget,
  ConnectionTargetAction,
  ConnectionTargetEnvField,
  ConnectionTargetKind,
  ConnectionTargetLaunch,
  ConnectionTargetState,
  InstallPhase
} from '@hermes/shared'

import type { SetupField } from '@/components/ui/setup-field-list'

/** The backend sends ``prompt`` as null when the catalog entry has none; the form takes an absent one. */
const envFields = (fields: ConnectionTargetEnvField[] | null | undefined): SetupField[] =>
  (fields ?? []).map(({ default: defaultValue, name, prompt, required, secret }) => ({
    default: defaultValue,
    name,
    prompt: prompt ?? undefined,
    required,
    secret
  }))

export type { ConnectionTargetState }

/** What the catalog says about a `plugin` / `skill` row (CATALOG-ROW-CONTRACT.md). The host resolved all of
 *  it; the model supplied only the id. */
export interface CatalogEntry {
  display: string
  description: string
  tier: CatalogTier | null
  /** Empty when the entry runs everywhere; the card shows a platform only when it is restricted. */
  platforms: string[]
  repo: string | null
  sha: string | null
  subdir: string | null
  scan: CatalogScan | null
  /** The Hermes version range the plugin needs; its env vars are the target's `requiredEnv`. */
  requiresHermes: string | null
  hasDesktopHalf: boolean
  /** The profile the row installs into; null when the chat's home is no named profile. */
  targetProfile: string | null
  appState: CatalogAppState | null
  /** On an installed skill row: the qualified name the model can now load. */
  skill: string | null
  /** The install step while the row is installing; the card words it. */
  phase: InstallPhase | null
  /** The non-secret choices the user approved; a Try again after the card settled repeats them. */
  approved: CatalogApproved | null
  /** Facts on an installed row: whether it was turned on, what it still needs, what did not connect. */
  enabled: boolean | null
  missingEnv: string[]
  serverErrors: CatalogServerError[]
  alreadyInstalled: boolean
  /** The backend's word that the row needs nothing more from the user: installed, skipped or failed. */
  resolved: boolean
}

/** One target of the operation as the renderer knows it. State comes only from the backend
 *  (a Connect card, or the Connectors page's `connectors.operation.status` and `connection.update`). */
export interface ConnectionTarget {
  name: string
  kind: ConnectionTargetKind
  action: ConnectionTargetAction
  state: ConnectionTargetState
  detail: string
  connectUrl: null | string
  /** The vendor account of a managed target once a mint named one; empty before that and on MCP targets. */
  connectionId: string
  /** The account name a managed target connects under; absent when the account has none. */
  alias?: null | string
  /** Toolkit metadata on connector targets; empty on an MCP target. */
  tools: string[]
  /** True when an MCP install updates an existing plain `mcp_servers` entry. */
  update?: boolean
  /** Credentials an MCP install is still waiting for; empty on every other target. */
  requiredEnv: SetupField[]
  /** What an MCP row runs or contacts, already scrubbed by the backend; absent on other kinds and older backends. */
  launch?: ConnectionTargetLaunch | null
  instructions: string | null
  discoveryError: string | null
  /** Present on `plugin` and `skill` rows only. */
  catalog?: CatalogEntry
}

const TARGET_STATES: readonly ConnectionTargetState[] = [
  'connected',
  'expired',
  'failed',
  'initiated',
  'not_connected',
  'pending',
  'skipped'
]

const KINDS: readonly ConnectionTargetKind[] = ['connector', 'mcp', 'plugin', 'skill']
const ACTIONS: readonly ConnectionTargetAction[] = [
  'authorize',
  'connect',
  'disable',
  'enable',
  'install',
  'reconnect',
  'remove'
]

// The wire carries these as typed literals already; the lookups defend against a backend a version ahead.
const oneOf =
  <T extends string>(allowed: readonly T[]) =>
  (value: null | string | undefined): T | undefined =>
    allowed.find(candidate => candidate === value)

const targetKind = oneOf(KINDS)
const targetState = oneOf(TARGET_STATES)
const targetAction = oneOf(ACTIONS)

export const isCatalogKind = (kind: ConnectionTargetKind): kind is 'plugin' | 'skill' =>
  kind === 'plugin' || kind === 'skill'

type InstalledFacts = Pick<CatalogEntry, 'alreadyInstalled' | 'enabled' | 'missingEnv' | 'serverErrors'>

const installedFacts = (entry: ConnectionOperationTarget): InstalledFacts => ({
  alreadyInstalled: entry.already_installed ?? false,
  enabled: entry.enabled ?? null,
  missingEnv: entry.missing_env ?? [],
  serverErrors: entry.server_errors ?? []
})

function catalogEntry(entry: ConnectionOperationTarget, name: string): CatalogEntry {
  return {
    ...installedFacts(entry),
    appState: entry.app_state ?? null,
    approved: entry.approved ?? null,
    description: entry.description ?? '',
    display: entry.display?.trim() || name,
    hasDesktopHalf: entry.has_desktop_half ?? false,
    phase: entry.phase ?? null,
    platforms: entry.platforms ?? [],
    repo: entry.repo ?? null,
    requiresHermes: entry.requires_hermes ?? null,
    resolved: entry.resolved ?? false,
    scan: entry.scan ?? null,
    sha: entry.sha ?? null,
    skill: entry.skill ?? null,
    subdir: entry.subdir ?? null,
    targetProfile: entry.target_profile?.trim() || null,
    tier: entry.tier ?? null
  }
}

export function parseConnectionTarget(entry: ConnectionOperationTarget): ConnectionTarget | null {
  const name = entry.name.trim()

  if (!name) {
    return null
  }

  // An unknown kind from a backend a version ahead renders as the generic MCP row.
  const kind = targetKind(entry.kind) ?? 'mcp'

  return {
    action: targetAction(entry.action) ?? 'install',
    catalog: isCatalogKind(kind) ? catalogEntry(entry, name) : undefined,
    connectUrl: entry.connect_url ?? null,
    detail: entry.detail ?? '',
    kind,
    name,
    state: targetState(entry.state) ?? 'pending',
    tools: entry.tools ?? [],
    update: Boolean(entry.update),
    connectionId: entry.connection_id ?? '',
    alias: entry.alias ?? null,
    requiredEnv: envFields(entry.required_env),
    launch: entry.launch ?? null,
    instructions: entry.instructions ?? null,
    discoveryError: entry.discovery_error ?? null
  }
}
