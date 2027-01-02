import type { AgentMcpServerDecl } from '@/api/profiles'
import { agentPageHref } from '@/app/agent-settings/agent-page-route'
import { agentConnectionsHref, agentConnectorsHref } from '@/app/agent-settings/settings-routes'
import type { PluginRecord } from '@/contrib/plugins-store'
import { COMMIT_SHA_RE } from '@/store/agent-plugins'

import { type AppPackOwner, isAppPackOwner } from './app-pack-install'

export interface AppPackDependency {
  kind: 'plugin' | 'connector' | 'mcp' | 'env'
  name: string
  title?: string
  description?: string
  required: boolean
  ref?: string
  /** The commit the plugin catalog reviews now. An older backend can report another one as `ref`. */
  catalogRef?: string
  desktopStatus?: 'ready' | 'missing' | 'disabled' | 'failed' | 'blocked'
  scope?: 'agent' | 'desktop' | 'both'
  cost?: string
  status?:
    | 'missing'
    | 'ready'
    | 'enabled'
    | 'installed'
    | 'disabled'
    | 'needsCredentials'
    | 'skipped'
    | 'declined'
    | 'failed'
    | 'unknown'
    | 'blocked'
    | 'recalled'
    | 'needsConsent'
    | 'restart'
    | 'uncertain'
  removedReason?: string
  /** Only from the installed copy’s dependency check, never a hosted preview. */
  action?: 'install' | 'configure'
  missingEnv?: readonly string[]
  requiresEnv?: readonly string[]
  /** Backend-reviewed catalog identifier; compare only, never use as an installation source. */
  identifier?: string
  pluginKey?: string
  installedRef?: string
  /** The backend accepted the installed commit, which may be an earlier catalog release. */
  acceptedInstall?: boolean
  pendingCapabilities?: readonly string[]
  pendingCapabilityDescriptions?: Readonly<Record<string, string>>
  canApproveCapabilities?: boolean
  knownIssues?: readonly string[]
  /** For `mcp`: what turning the server on starts or contacts. */
  server?: AgentMcpServerDecl
}

/** Keep the existing setup and enablement surfaces bound to the selected copy. */
export function appPackConfigureHref(owner: AppPackOwner, item: AppPackDependency): string {
  if (!isAppPackOwner(owner)) {
    throw new Error('Invalid target')
  }
  switch (item.kind) {
    case 'connector':
      return agentConnectionsHref(owner)
    case 'mcp': {
      const base = agentConnectorsHref(owner)
      return item.name ? `${base}&server=${encodeURIComponent(item.name)}` : base
    }
    case 'plugin':
      return agentPageHref(owner, { kind: 'collection', collection: 'plugins' })
    case 'env':
      return agentPageHref(owner, { kind: 'legacy', section: 'tools-advanced' })
  }
}

const ACCEPTED_INSTALLS = new Set(['ready', 'disabled', 'needs_setup', 'needs_consent'])

/** The reviewed ref, the catalog's current commit, or the installed commit the backend accepted. */
function atReviewedPin(
  origin: PluginRecord['packageOrigin'],
  { ref, catalogRef, installedRef, acceptedInstall }: AppPackDependency
) {
  const pins = [ref, catalogRef, acceptedInstall ? installedRef : undefined]
  return pins.some(pin => Boolean(pin) && [origin?.pin, origin?.sha].includes(pin))
}

/** Only Desktop knows whether its half is present and switched on. A ready agent half
 * never implies a ready Desktop half, and an app-wide copy never proves an agent install. */
export function withDesktopState(item: AppPackDependency, records: Record<string, PluginRecord>): AppPackDependency {
  if (item.kind !== 'plugin' || item.status === 'recalled') {
    return item
  }
  const matches = Object.values(records).filter(r => r.packageOrigin?.catalogName === item.name)
  if (!matches.length && item.scope !== 'desktop' && item.scope !== 'both') {
    return item
  }
  const desktopStatus = !matches.length
    ? 'missing'
    : matches.length !== 1 || !atReviewedPin(matches[0].packageOrigin, item)
      ? 'blocked'
      : matches[0].status === 'loaded'
        ? 'ready'
        : matches[0].status === 'disabled'
          ? 'disabled'
          : 'failed'
  if (item.scope === 'desktop' && desktopStatus !== 'missing') {
    return { ...item, status: desktopStatus, action: undefined }
  }
  if (item.scope === 'desktop') {
    return item
  }
  return { ...item, scope: 'both', desktopStatus }
}

/** Read-only subset of the profile dependency report. No source URLs or credential values. */
export interface AppPackPluginReport {
  profile: string
  name: string
  ref: string
  required: boolean
  catalog_ref: string
  identifier: string
  title?: string
  description?: string
  status: string
  action?: string | null
  ready: boolean
  attempt?: string | null
  installed: boolean
  enabled: boolean
  plugin_key?: string
  installed_ref?: string
  requires_env?: readonly string[]
  missing_env?: readonly string[]
  pending_capabilities?: readonly string[]
  pending_capability_descriptions?: Readonly<Record<string, string>>
  known_issues?: readonly string[]
  has_desktop?: boolean | null
  removed_reason?: string
}

function reportMatches(
  owner: AppPackOwner | null,
  item: AppPackDependency,
  report?: AppPackPluginReport
): report is AppPackPluginReport {
  return Boolean(
    report &&
    (!owner || (isAppPackOwner(owner) && report.profile === owner.profile)) &&
    report.name === item.name &&
    report.required === item.required &&
    // A recalled, unlisted or unsupported plugin has no commit to report. An unverified row stays unknown.
    (item.ref ? COMMIT_SHA_RE.test(item.ref) : ['recalled', 'not_found', 'incompatible'].includes(report.status)) &&
    report.ref === item.ref
  )
}

/** A declared dependency alone is never an install instruction. Match the reviewed row to
 * the copy, name and pin. Unrecognized, conflicting or recalled rows offer no writes. */
export function appPackPlugin(
  owner: AppPackOwner | null,
  declaration: Pick<AppPackDependency, 'name' | 'required' | 'ref' | 'description' | 'cost' | 'scope'>,
  report?: AppPackPluginReport
): AppPackDependency {
  const item: AppPackDependency = {
    kind: 'plugin',
    name: declaration.name,
    ref: declaration.ref,
    required: declaration.required !== false,
    description: declaration.description,
    scope: declaration.scope,
    cost: declaration.cost,
    status: 'unknown'
  }
  if (!reportMatches(owner, item, report)) {
    return item
  }
  if (report.status === 'recalled') {
    return {
      ...item,
      title: report.title || item.name,
      description: report.description || item.description,
      status: 'recalled',
      removedReason: report.removed_reason || undefined
    }
  }
  // An empty catalog_ref means the plugin was not found or could not be read. A
  // different one comes from an older backend, where an agent kept its own ref.
  if (!COMMIT_SHA_RE.test(report.catalog_ref)) {
    return { ...item, status: 'blocked' }
  }
  const metadata: AppPackDependency = {
    ...item,
    catalogRef: report.catalog_ref,
    title: report.title || item.name,
    description: report.description || item.description,
    requiresEnv: report.requires_env,
    knownIssues: report.known_issues
  }
  if (!owner) {
    // Catalog-only results are for explanation, never the browsing profile's credentials or readiness.
    return report.status === 'preview' ? metadata : { ...metadata, status: 'blocked' }
  }
  const base: AppPackDependency = {
    ...metadata,
    scope: report.has_desktop == null ? item.scope : report.has_desktop ? 'both' : 'agent',
    identifier: report.identifier,
    pluginKey: report.plugin_key,
    installedRef: report.installed_ref,
    acceptedInstall: report.installed && ACCEPTED_INSTALLS.has(report.status),
    pendingCapabilities: report.pending_capabilities,
    pendingCapabilityDescriptions: report.pending_capability_descriptions
  }
  return pluginStatus(base, report)
}

function pluginStatus(base: AppPackDependency, report: AppPackPluginReport): AppPackDependency {
  if (report.attempt === 'uncertain') {
    return { ...base, status: 'uncertain' }
  }
  if (report.attempt === 'restart_required') {
    return { ...base, status: 'restart' }
  }
  if (report.ready && report.status === 'ready' && report.installed && report.enabled) {
    return { ...base, status: 'ready' }
  }
  const attempt = report.attempt === 'failed' || report.attempt === 'declined' ? report.attempt : undefined
  if (
    report.status === 'missing' &&
    report.action === 'review_install' &&
    report.installed === false &&
    report.identifier
  ) {
    return { ...base, status: attempt ?? 'missing', action: 'install' }
  }
  return setupStatus(base, report, attempt)
}

function setupStatus(
  base: AppPackDependency,
  report: AppPackPluginReport,
  attempt: 'failed' | 'declined' | undefined
): AppPackDependency {
  if (report.installed && report.status === 'needs_setup' && report.action === 'configure') {
    return { ...base, status: attempt ?? 'needsCredentials', action: 'configure', missingEnv: report.missing_env }
  }
  if (report.installed && report.status === 'disabled' && report.action === 'review_enable') {
    return { ...base, status: attempt ?? 'disabled', action: 'configure' }
  }
  if (report.installed && report.status === 'needs_consent' && report.action === 'review_capabilities') {
    return { ...base, status: attempt ?? 'needsConsent', action: 'configure' }
  }
  return { ...base, status: attempt ?? (report.status === 'unverified' ? 'unknown' : 'blocked') }
}
