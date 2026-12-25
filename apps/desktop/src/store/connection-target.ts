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

export interface CatalogEntry {
  display: string
  description: string
  tier: CatalogTier | null
  platforms: string[]
  repo: string | null
  sha: string | null
  subdir: string | null
  scan: CatalogScan | null
  requiresHermes: string | null
  hasDesktopHalf: boolean
  targetProfile: string | null
  appState: CatalogAppState | null
  skill: string | null
  phase: InstallPhase | null
  approved: CatalogApproved | null
  enabled: boolean | null
  missingEnv: string[]
  serverErrors: CatalogServerError[]
  alreadyInstalled: boolean
  resolved: boolean
}

export interface ConnectionTarget {
  name: string
  kind: ConnectionTargetKind
  action: ConnectionTargetAction
  state: ConnectionTargetState
  detail: string
  connectUrl: null | string
  connectionId: string
  alias?: null | string
  tools: string[]
  update?: boolean
  requiredEnv: SetupField[]
  launch?: ConnectionTargetLaunch | null
  instructions: string | null
  discoveryError: string | null
  catalog?: CatalogEntry
}

const KNOWN_KINDS = new Set<ConnectionTargetKind>(['connector', 'mcp', 'plugin', 'skill'])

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
  const kind: ConnectionTargetKind = KNOWN_KINDS.has(entry.kind) ? entry.kind : 'mcp'

  return {
    action: entry.action ?? 'install',
    catalog: isCatalogKind(kind) ? catalogEntry(entry, name) : undefined,
    connectUrl: entry.connect_url ?? null,
    detail: entry.detail ?? '',
    kind,
    name,
    state: entry.state ?? 'pending',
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
