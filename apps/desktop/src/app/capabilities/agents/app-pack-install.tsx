import { PROFILE_ID_ARG_RE } from '@hermes/shared/profile-id'

import { PluginInstallCapabilities } from '@/app/settings/plugin-install-capabilities'
import { PluginInstallDetails } from '@/app/settings/plugin-install-details'
import {
  installComponents,
  type InstallDeps,
  type InstallModalCopy,
  type InstallOutcome,
  type ProbeResult,
  reviewedCapabilityConsent,
  runPluginInstall
} from '@/app/settings/plugin-install-run'
import { Button } from '@/components/ui/button'
import { $pluginRecords } from '@/contrib/plugins-store'
import { useI18n } from '@/i18n'
import { lookupPluginCatalogEntry } from '@/lib/plugin-catalog'
import { COMMIT_SHA_RE, type GatewayRequest, inspectAgentPlugin } from '@/store/agent-plugins'
import { requestGatewayForAgent } from '@/store/gateway'
import type { PluginInstallRequest } from '@/store/plugin-install-request'

import { useAppPackCopy } from './app-pack-copy'

/** The installed copy, not the profile browsing Market. Never use the ambient route here. */
export interface AppPackOwner {
  connectionId: string
  profile: string
  remote: boolean
}

export function isAppPackOwner(owner: AppPackOwner): boolean {
  return (
    typeof owner.connectionId === 'string' &&
    Boolean(owner.connectionId.trim()) &&
    typeof owner.remote === 'boolean' &&
    owner.connectionId === owner.connectionId.trim() &&
    typeof owner.profile === 'string' &&
    PROFILE_ID_ARG_RE.test(owner.profile) &&
    owner.profile !== 'default'
  )
}

export interface AppPackReview {
  owner: AppPackOwner
  request: PluginInstallRequest
  probe: ProbeResult
  /** Set when the plugin catalog has reviewed a newer commit than the one this agent names. */
  ref?: string
}

function requester({ connectionId, profile }: AppPackOwner): GatewayRequest {
  return Object.assign(
    <T,>(method: string, params?: Record<string, unknown>, timeout?: number) =>
      requestGatewayForAgent<T>(connectionId, profile, method, params, timeout),
    { ownerKey: JSON.stringify([connectionId, profile]) }
  )
}

// Never replace or turn on a previously installed app-wide component from an agent sheet.
function sharedHalf(name: string, ref: string, probe: ProbeResult) {
  if (!probe.desktop) {
    return 'absent'
  }
  const records = Object.values($pluginRecords.get()).filter(
    record => record.packageOrigin?.catalogName === name || (probe.agentName && record.packageName === probe.agentName)
  )
  if (!records.length) {
    return 'absent'
  }
  return records.length === 1 &&
    records.every(
      ({ packageOrigin }) => packageOrigin?.catalogName === name && [packageOrigin.pin, packageOrigin.sha].includes(ref)
    )
    ? 'present'
    : 'conflict'
}

/** The global dialog follows the foreground gateway and allows retargeting and re-pinning.
 * Reuse its review, consent and installer, but keep the reviewed owner and commit immutable. */
export async function inspectAppPackPlugin(
  owner: AppPackOwner,
  name: string,
  ref: string,
  expectedIdentifier: string,
  title?: string,
  catalogRef = ref
): Promise<AppPackReview> {
  if (!isAppPackOwner(owner) || !COMMIT_SHA_RE.test(ref)) {
    throw new Error('Invalid target')
  }
  const requestGateway = requester(owner)
  const lookup = await lookupPluginCatalogEntry(name, {
    request: (method, params) => requestGateway(method, { ...params, profile: owner.profile }, 20_000),
    // Old gateways cannot confirm catalog removals. Don’t fall back to a hosted listing.
    fetchImpl: async () => {
      throw new Error('Catalog lookup unsupported')
    }
  })
  if (!lookup.ok || lookup.entry.name !== name || lookup.entry.sha?.toLowerCase() !== catalogRef.toLowerCase()) {
    throw new Error('Catalog pin unavailable')
  }
  const { repo, subdir, tier, summary } = lookup.entry
  const pinned = ref.toLowerCase()
  // Like a plugin pack, the agent installs its own ref. Off the current pin the backend reads and
  // scans that exact commit as it does any `--ref` install.
  const current = catalogRef.toLowerCase() === pinned
  const identifier = subdir ? `${repo}#${subdir}` : repo
  if (identifier !== expectedIdentifier) {
    throw new Error('Catalog source changed')
  }
  const source = current ? { catalogName: name } : { ref: pinned }
  const probe = await inspectAgentPlugin(requestGateway, { identifier, ...source, profile: owner.profile })
  if (!probe.ok || !probe.agent || probe.sha !== pinned || (current && !probe.catalogPin)) {
    throw new Error('Inspection mismatch')
  }
  const shared = sharedHalf(name, probe.sha, probe)
  const request: PluginInstallRequest = {
    catalogName: name,
    repo: identifier,
    title,
    force: false,
    sha: pinned,
    summary,
    tier,
    profile: owner.profile,
    stayAfterInstall: true,
    legacyHint: shared === 'present' ? 'agent' : null
  }
  return { owner, request, probe, ...(current ? {} : { ref: pinned }) }
}

function sharedUnavailable({ probe, request }: AppPackReview) {
  const shared = sharedHalf(request.catalogName!, probe.sha!, probe)
  return (
    shared === 'conflict' ||
    (shared === 'present' && request.legacyHint !== 'agent') ||
    (shared === 'absent' && request.legacyHint === 'agent')
  )
}

export interface AppPackInstallOptions {
  copy: InstallModalCopy
  isCurrent: () => boolean
  configure: () => void
  onMissingEnv?: InstallDeps['onMissingEnv']
}

export async function installAppPackPlugin(
  review: AppPackReview,
  options: AppPackInstallOptions
): Promise<InstallOutcome> {
  const { owner, request, probe, ref } = review
  if (
    !options.isCurrent() ||
    !isAppPackOwner(owner) ||
    request.profile !== owner.profile ||
    !probe.ok ||
    !probe.agent ||
    !request.catalogName ||
    (!probe.catalogPin && !ref) ||
    !probe.sha ||
    probe.sha !== request.sha?.toLowerCase() ||
    sharedUnavailable(review)
  ) {
    throw new Error('Review expired')
  }
  return runPluginInstall(
    {
      request,
      probe,
      profile: owner.profile,
      remote: owner.remote,
      enable: true,
      force: false,
      ...(ref ? { ref } : {}),
      capabilityConsent: reviewedCapabilityConsent(probe)
    },
    {
      copy: options.copy,
      requestGateway: requester(owner),
      onMachine: options.isCurrent,
      onMissingEnv: options.onMissingEnv,
      // The standard missing-key notification must not take the user to the foreground profile.
      navigate: options.configure
    }
  )
}

interface ReviewProps {
  review: AppPackReview
  busy: boolean
  onCancel: () => void
  onInstall: () => void
}

export function AppPackPluginReview({ review, busy, onCancel, onInstall }: ReviewProps) {
  const { t } = useI18n()
  const copy = useAppPackCopy()
  const m = t.settings.plugins.installModal
  const { owner, request, probe } = review
  const components = installComponents(request, probe)
  const conflict = sharedUnavailable(review)
  const unavailable = !components.desktop && !components.agent
  const warnings = [...(probe.warnings ?? []), ...(probe.insecure ? [m.insecureWarning] : [])]
  return (
    <div className="app-pack-review">
      <PluginInstallDetails
        busy
        copy={m}
        force={false}
        onForceChange={() => {}}
        pin={{ value: '', invalid: false, onChange: () => {} }}
        probe={probe}
        profile={{ value: owner.profile, label: owner.profile, options: [{ name: owner.profile }], onChange: () => {} }}
        remote={owner.remote}
        request={request}
      />
      <PluginInstallCapabilities disclosure={probe.capabilities} />
      {warnings.length > 0 && <p role="alert">{warnings.join(' ')}</p>}
      {conflict || unavailable ? (
        <p role="alert">{conflict ? copy.sharedConflict : m.nothingToInstall}</p>
      ) : (
        <>
          {components.agent && <p>{m.installsAndEnables(owner.profile)}</p>}
          {components.desktop && <p>{copy.sharedEnable}</p>}
        </>
      )}
      <div className="app-pack-actions">
        <Button disabled={busy} onClick={onCancel} size="sm" variant="outline">
          {t.common.cancel}
        </Button>
        {!conflict && !unavailable && (
          <Button disabled={busy} onClick={onInstall} size="sm">
            {busy ? m.installing : m.install}
          </Button>
        )}
      </div>
    </div>
  )
}

interface CapabilityReviewProps {
  capabilities: readonly string[]
  descriptions?: Readonly<Record<string, string>>
  profile: string
  busy: boolean
  onCancel: () => void
  onApprove: () => void
}

/** Explicit in-app review for pending capabilities on an already-installed plugin, scoped to one copy. */
export function AppPackCapabilityReview({
  capabilities,
  descriptions,
  profile,
  busy,
  onCancel,
  onApprove
}: CapabilityReviewProps) {
  const { t } = useI18n()
  const copy = useAppPackCopy()
  const disclosure = {
    declared: [...capabilities],
    descriptions: Object.fromEntries(capabilities.map(cap => [cap, descriptions?.[cap] ?? ''])),
    hash: ''
  }
  return (
    <div className="app-pack-review">
      <PluginInstallCapabilities disclosure={disclosure} />
      <p>{copy.approveScope(profile)}</p>
      <div className="app-pack-actions">
        <Button disabled={busy} onClick={onCancel} size="sm" variant="outline">
          {t.common.cancel}
        </Button>
        <Button disabled={busy} onClick={onApprove} size="sm">
          {copy.approveEnable}
        </Button>
      </div>
    </div>
  )
}
