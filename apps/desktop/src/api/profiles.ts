import { PROFILE_ID_ARG_RE } from '@hermes/shared/profile-id'

import {
  clearAgentStarters,
  hydrateAgentStarters,
  moveAgentStarters,
  startersWriteRevision
} from '@/store/agent-starters'
import { transferOwner, updateTransferOwner } from '@/store/agent-transfer'
import { forgetUserDeviceAgent } from '@/store/user-device'
import type {
  ProfileCreatePayload,
  ProfileDesktopOverlay,
  ProfileSetupCommand,
  ProfileSoul,
  ProfilesResponse
} from '@/types/hermes'

import { $apiRequestScope, capabilityScoped, hermesApi, type ProfileScope, STARTUP_REQUEST_TIMEOUT_MS } from './client'
import { locateSupportFor } from './locate-sessions'

/** `passive` asks only a machine that is already answering: it starts no backend and wakes no Cloud machine. */
export function getProfiles(scope?: ProfileScope, options: { passive?: boolean } = {}): Promise<ProfilesResponse> {
  const target = scope === undefined ? {} : capabilityScoped(scope)
  const noteLocateSupport = locateSupportFor(target.connectionId)

  return hermesApi<ProfilesResponse>({
    ...target,
    path: '/api/profiles',
    timeoutMs: STARTUP_REQUEST_TIMEOUT_MS,
    ...(options.passive ? { passive: true } : {})
  }).then(response => {
    noteLocateSupport(response?.locate_sessions === true)

    return response
  })
}

/**
 * A connection's unscoped `/api/status`. `/api/profiles` lists every INSTALLED
 * profile; `gateway_shared_with` here is the set its gateway actually serves.
 */
export function getConnectionServedProfiles(connectionId: string): Promise<{ gateway_shared_with?: null | string[] }> {
  return hermesApi<{ gateway_shared_with?: null | string[] }>({
    ...capabilityScoped({ connectionId }),
    path: '/api/status',
    timeoutMs: STARTUP_REQUEST_TIMEOUT_MS
  })
}

// Matches CREATE_RPC_TIMEOUT (hermes_cli/profile_provision_gateway.py): fresh profile creation
// seeds bundled skills (up to 60s) and runs the bounded default-plugins preflight (120s).
export const PROFILE_CREATE_TIMEOUT_MS = 300_000

export interface AgentStarter {
  label: string
  prompt: string
}

export interface CatalogProfile {
  display_name?: string
  id: string
  name: string
  /** Why the catalog removed this agent. Its listing is gone, so the copy describes itself. */
  recalled?: string
  /** Whether a routine is still paused because of that. */
  recalled_paused?: boolean
  description?: string
  starters?: AgentStarter[]
  tier?: AgentCatalogRow['tier']
  version?: string
}

export interface AgentConnectorDecl {
  slug: string
  name?: string
  description?: string
  required?: boolean
}

export interface AgentPluginDecl {
  name: string
  ref?: string
  description?: string
  required?: boolean
}

export interface AgentMcpServerDecl {
  name: string
  description?: string
  required?: boolean
  url?: string | null
  command?: string | null
  args?: string[]
  /** Whether the copy has it on, or a new copy would. Absent or null when the backend does not say. */
  enabled?: boolean | null
  /** Names, with a `${NAME}` reference or, for an installed copy, a masked value. */
  headers?: Record<string, string>
  env?: Record<string, string>
}

export interface AgentEnvDecl {
  name: string
  description?: string
  required?: boolean
}

export interface AgentPlaybookDecl {
  name: string
  title?: string
  description?: string
}

export interface AgentRoutineDecl {
  id: string
  name: string
  schedule: string
  description?: string
  deliver?: string
}

/** The same discovery rows are published in the docs feed and returned by newer backends. */
export interface AgentCatalogRow {
  name: string
  title: string
  description: string
  instructions?: string
  job?: string
  notMyJob?: string
  connectors?: AgentConnectorDecl[]
  plugins?: AgentPluginDecl[]
  skills?: AgentPlaybookDecl[]
  mcpServers?: AgentMcpServerDecl[]
  envRequires?: AgentEnvDecl[]
  playbooks?: AgentPlaybookDecl[]
  routines?: AgentRoutineDecl[]
  tier: 'official' | 'verified' | 'community'
  category: string
  maintainer: string
  repo?: string
  sha?: string
  shaShort?: string
  subdir?: string
  bundled?: boolean
  version?: string
  /** Format of the listing, when it is not 1. The hosted feed spells it `manifestVersion`. */
  manifestVersion?: number
  manifest_version?: number
  requiresHermes?: string
  docsUrl?: string
  image?: string
  avatarPath?: string
  toolsets: string[]
  starters?: AgentStarter[]
  tags?: string[]
  featured?: number
}

/** The selected model's key, when a new agent does not get it by itself and it can be copied. `name` is its
 *  variable, or null for a key written in the config. Never the key. */
export interface CatalogModelKey {
  name: string | null
}

export function getCatalogProfiles(scope: ProfileScope, options?: { includeEntries?: boolean }) {
  const scoped = capabilityScoped(scope)
  const connectionId = scoped.connectionId ?? $apiRequestScope.get().connectionId
  const sinceRevision = startersWriteRevision()
  const path =
    options?.includeEntries === false ? '/api/profiles/catalog?include_entries=false' : '/api/profiles/catalog'
  return hermesApi<{ installed: CatalogProfile[]; entries?: AgentCatalogRow[]; model_key?: CatalogModelKey | null }>({
    ...scoped,
    path,
    timeoutMs: STARTUP_REQUEST_TIMEOUT_MS
  }).then(response => {
    hydrateAgentStarters(connectionId, response?.installed, { sinceRevision })
    return response
  })
}

export interface CatalogRelease {
  expected_version?: string
  expected_sha?: string
}

export interface CatalogAddOptions extends CatalogRelease {
  /** Only on the user's choice for this one Add. Older gateways refuse the field. */
  use_model_key?: true
}

export function installCatalogProfile(body: CatalogProfile & CatalogAddOptions, scope: ProfileScope) {
  return hermesApi<{ name: string; warnings: string[] }>({
    ...capabilityScoped(scope),
    path: '/api/profiles/catalog',
    method: 'POST',
    body,
    timeoutMs: PROFILE_CREATE_TIMEOUT_MS
  })
}

export type CatalogAttempt = 'done' | 'declined' | 'failed' | 'uncertain' | 'restart_required'

/** A backend assessment, never an installation instruction from the listing. */
export interface CatalogPluginReport {
  profile: string
  name: string
  ref: string
  required: boolean
  status: string
  action?: string | null
  attempt?: CatalogAttempt | null
  catalog_ref: string
  identifier: string
  title?: string
  description?: string
  known_issues?: string[]
  requires_env?: string[]
  missing_env?: string[]
  pending_capabilities?: string[]
  pending_capability_descriptions?: Record<string, string>
  installed_ref?: string
  plugin_key?: string
  has_desktop?: boolean | null
  installed: boolean
  enabled: boolean
  ready: boolean
  removed_reason?: string
}

/** An MCP row also says what its server runs, connects to and is sent. Older backends leave that out. */
export interface CatalogRequirement extends AgentMcpServerDecl {
  kind: 'env' | 'connector' | 'mcp'
  name: string
  title: string
  description: string
  required: boolean
  status: 'ready' | 'needs_setup' | 'unknown'
  missing_env: string[]
}

type RoutineText = Partial<Record<'prompt' | 'schedule' | 'delivery' | 'skills', string>>

/** A routine the update changes or pauses. before and after hold only what differs; files are the changed
 *  files it uses. */
export interface CatalogRoutineChange {
  id: string
  name: string
  active: boolean
  pauses: boolean
  can_keep: boolean
  before: RoutineText
  after: RoutineText
  files: string[]
}

export interface CatalogUpdate {
  installed_version: string
  version: string
  token: string
  changes: string[]
  preserved: string[]
  conflicts: string[]
  retired: string[]
  removed_dependencies: string[]
  active_routines: string[]
  /** Older backends send none of these three. */
  required_env?: string[]
  routines?: CatalogRoutineChange[]
  source_change?: { old: string; new: string } | null
  can_apply: boolean
  plugins: CatalogPluginReport[]
}

export interface CatalogSetup {
  id: string
  name: string | null
  version: string
  plugins: CatalogPluginReport[]
  requirements: CatalogRequirement[]
  /** The toolsets this copy, or a new copy on this machine, really gets. Older backends omit it. */
  toolsets?: string[]
  update: CatalogUpdate | null
  /** Why the next release is held back: only a newer Hermes can apply it. */
  update_error?: string
}

interface CatalogRoute {
  connectionId: string
  profile: string
}

function catalogScope({ connectionId, profile }: CatalogRoute, installed = true) {
  if (
    !connectionId.trim() ||
    connectionId.trim() !== connectionId ||
    !PROFILE_ID_ARG_RE.test(profile) ||
    (installed && profile === 'default')
  ) {
    throw new Error('Invalid agent route')
  }
  return capabilityScoped({ connectionId, profile })
}

/** The profile routing tag and the body/query copy name must never disagree. */
/** A first check can take well over ten seconds: it may have to download the package. */
const SETUP_CHECK_TIMEOUT_MS = 60_000

export function getCatalogSetup(id: string, route: CatalogRoute, installed: boolean) {
  const params = new URLSearchParams({ id })
  if (installed) {
    params.set('name', route.profile)
  }
  return hermesApi<CatalogSetup>({
    ...catalogScope(route, installed),
    path: `/api/profiles/catalog/setup?${params}`,
    timeoutMs: SETUP_CHECK_TIMEOUT_MS
  })
}

export function checkCatalogPlugin(
  route: CatalogRoute,
  check: { id: string; plugin: string; ref: string; expected_token?: string } & (
    | { phase: 'prepare' }
    | { phase: 'verify'; outcome: CatalogAttempt }
    | { phase: 'approve'; capabilities: string[]; installed_ref: string }
  )
) {
  return hermesApi<{ plugin: CatalogPluginReport }>({
    ...catalogScope(route),
    path: '/api/profiles/catalog/setup',
    method: 'POST',
    body: { ...check, name: route.profile },
    timeoutMs: PROFILE_CREATE_TIMEOUT_MS
  })
}

export interface CatalogUpdateChoices {
  /** Ids of changed routines to leave running. The others are paused. */
  keepRunning: readonly string[]
  acceptSource: boolean
}

export function updateCatalogProfile(
  route: CatalogRoute,
  id: string,
  expectedToken: string,
  { keepRunning, acceptSource }: CatalogUpdateChoices
) {
  // Older backends refuse fields they do not know, so send a choice only when there is one.
  const choices = {
    ...(keepRunning.length ? { keep_running: keepRunning } : {}),
    ...(acceptSource ? { accept_source: true } : {})
  }
  return hermesApi<{ name: string; version: string; warnings: string[] }>({
    ...catalogScope(route),
    path: '/api/profiles/catalog/update',
    method: 'POST',
    body: { id, name: route.profile, expected_token: expectedToken, ...choices },
    timeoutMs: PROFILE_CREATE_TIMEOUT_MS
  })
}

export function createProfile(
  body: ProfileCreatePayload,
  scope?: ProfileScope
): Promise<{ name: string; ok: boolean; path: string; soul_set?: boolean }> {
  return hermesApi<{ name: string; ok: boolean; path: string; soul_set?: boolean }>({
    ...(scope === undefined ? {} : capabilityScoped(scope)),
    path: '/api/profiles',
    method: 'POST',
    body,
    timeoutMs: PROFILE_CREATE_TIMEOUT_MS
  })
}

// Explicit (connection, profile) pin for a profile that lives on a gateway
// other than the foreground one — the fleet profile rail edits a remote
// square's SOUL/name in place. capabilityScoped now forwards a `'local'` pin
// itself (it must, or a remote registry PRIMARY absorbs "This device" reads),
// so this is a plain alias kept for the call sites' self-documenting name.
function profileOwnerScoped(scope?: ProfileScope): { connectionId?: string; profile?: string } {
  return capabilityScoped(scope)
}

/** The agent *name* on the machine *scope* reaches, as "Execution on this computer" keys it. */
function deviceAgent(name: string, scope?: ProfileScope) {
  return {
    connectionId: profileOwnerScoped(scope).connectionId ?? $apiRequestScope.get().connectionId,
    profile: name
  }
}

const PROFILE_RENAME_TIMEOUT_MS = 90_000

export async function renameProfile(
  name: string,
  newName: string,
  scope?: ProfileScope
): Promise<{ name: string; ok: boolean; path: string }> {
  const owner = deviceAgent(name, scope)
  const transfer = transferOwner(owner)
  const renamed = await hermesApi<{ name: string; ok: boolean; path: string }>({
    ...profileOwnerScoped(scope),
    path: `/api/profiles/${encodeURIComponent(name)}`,
    method: 'PATCH',
    body: { new_name: newName },
    // The gateway may wait a minute for the agent to come to rest; giving up earlier would bring the old name back.
    timeoutMs: PROFILE_RENAME_TIMEOUT_MS
  })

  if (renamed.ok) {
    const nextName = renamed.name || newName
    moveAgentStarters(owner.connectionId, name, nextName)
    updateTransferOwner(transfer, nextName)
    await forgetUserDeviceAgent(owner, nextName)
  }

  return renamed
}

export async function deleteProfile(name: string, scope?: ProfileScope): Promise<{ ok: boolean; path: string }> {
  const normalized = name.trim()
  const scopedProfile = scope && typeof scope === 'object' ? scope.profile?.trim() : undefined

  if (!normalized) {
    throw new Error('Profile name required')
  }

  if (normalized.toLowerCase() === 'default' || scopedProfile?.toLowerCase() === 'default') {
    throw new Error('The default profile cannot be deleted.')
  }

  const owner = deviceAgent(normalized, scope)
  const transfer = transferOwner(owner)
  const deleted = await hermesApi<{ ok: boolean; path: string }>({
    ...profileOwnerScoped(scope),
    path: `/api/profiles/${encodeURIComponent(normalized)}`,
    method: 'DELETE'
  })

  if (deleted.ok) {
    clearAgentStarters(owner.connectionId, normalized)
    updateTransferOwner(transfer)
    await forgetUserDeviceAgent(owner)
  }

  return deleted
}

export function getProfileSoul(name: string, scope?: ProfileScope): Promise<ProfileSoul> {
  return hermesApi<ProfileSoul>({
    ...profileOwnerScoped(scope),
    path: `/api/profiles/${encodeURIComponent(name)}/soul`
  })
}

export function updateProfileSoul(name: string, content: string, scope?: ProfileScope): Promise<{ ok: boolean }> {
  return hermesApi<{ ok: boolean }>({
    ...profileOwnerScoped(scope),
    path: `/api/profiles/${encodeURIComponent(name)}/soul`,
    method: 'PUT',
    body: { content }
  })
}

export function getProfileSetupCommand(name: string): Promise<ProfileSetupCommand> {
  return hermesApi<ProfileSetupCommand>({
    path: `/api/profiles/${encodeURIComponent(name)}/setup-command`
  })
}

export interface ProfileImportResult {
  desktop: null | ProfileDesktopOverlay
  /** config.yaml settings the import did not keep; absent on an older backend. */
  left_out?: string[]
  name: string
  ok: boolean
  path: string
}

/** Import a profile .tar.gz as a new profile. Returns the bundled desktop
 *  appearance overlay too (when the archive carried one) so the caller can
 *  apply theme/layout without another round-trip. */
export function importProfileArchive(
  archive: string,
  name?: string
): Promise<ProfileImportResult> {
  return hermesApi<ProfileImportResult>({
    path: '/api/profiles/import',
    method: 'POST',
    body: { archive, name: name || null },
    timeoutMs: PROFILE_CREATE_TIMEOUT_MS
  })
}
