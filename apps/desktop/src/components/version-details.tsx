import { useStore } from '@nanostores/react'
import type { ReactElement, ReactNode } from 'react'

import type { DesktopVersionInfo, RuntimeSource } from '@/global'
import { useI18n } from '@/i18n'
import { distributionLabelKey } from '@/lib/distribution-label'
import { ExternalLink } from '@/lib/external-link'
import { buildStampLabel, shortVersion } from '@/lib/version-label'
import { $backendUpdateStatus, $updateStatus, type UpdateTarget } from '@/store/updates'
import { sourceUpdateTrack, type SourceUpdateTrack } from '@/store/updates-channel'
/**
 * Human label for an external build's runtime source: the resolution rung
 * plus the location it resolved from, when there is one.
 */
function runtimeSourceLabel(source: RuntimeSource): string {
  const where = 'root' in source && source.root ? source.root : 'command' in source ? source.command : null

  return where ? `${source.type} (${where})` : source.type
}

/** What this source install follows (stable, canary, main or a branch); packages render nothing. */
function ChannelRow({
  action,
  label: rowLabel,
  track
}: {
  action?: ReactNode
  label?: string
  track: SourceUpdateTrack | null
}) {
  const { t } = useI18n()
  const c = t.settings.about.channel

  if (!track) {
    return null
  }

  const label =
    track.kind === 'stable'
      ? c.stable
      : track.kind === 'canary'
        ? t.updates.channels.canary
        : track.kind === 'main'
          ? `${c.main} (main)`
          : c.branch(track.name)

  return (
    <div className="flex justify-between gap-4">
      <dt className="text-muted-foreground">{rowLabel ?? c.detailsLabel}</dt>
      <dd className="text-right">
        {label}
        {action && <> · {action}</>}
      </dd>
    </div>
  )
}

/** One side of a client/backend pair; a side that did not answer renders nothing. */
function SideVersionRow({ label, value }: { label: string; value?: string }) {
  if (!value) {
    return null
  }

  return (
    <div className="flex justify-between gap-4">
      <dt className="text-muted-foreground">{label}</dt>
      <dd>v{shortVersion(value)}</dd>
    </div>
  )
}

/** Whether the details view has anything to render. A caller that names the participant
 *  versions itself (`showVersions={false}`) uses this to skip an otherwise empty disclosure. */
export function hasVersionDetailRows(
  version: DesktopVersionInfo,
  { channel = false, showVersions = true }: { channel?: boolean; showVersions?: boolean } = {}
): boolean {
  return (
    showVersions ||
    Boolean(
      version.commit ||
        channel ||
        version.source ||
        version.distribution === 'nix' ||
        version.distribution === 'docker' ||
        distributionLabelKey(version) ||
        version.hermesRuntime?.type === 'embedded' ||
        version.hermesRuntime?.type === 'external' ||
        version.installId
    )
  )
}

/** The participant versions. The redesign's Version card already names each one, so it hides these. */
function VersionRows({ show, version }: { show: boolean; version: DesktopVersionInfo }): ReactElement | null {
  const { t } = useI18n()
  const u = t.updates

  if (!show) {
    return null
  }

  return (
    <>
      <div className="flex justify-between gap-4">
        <dt className="text-muted-foreground">{u.versionDetailsVersion}</dt>
        <dd>
          {version.appVersion ? `v${shortVersion(version.appVersion)}` : u.versionUnavailable}
          {buildStampLabel(version.builtAt) && <span className="text-muted-foreground"> · {buildStampLabel(version.builtAt)}</span>}
          {version.dirty && <span className="text-warning"> (!)</span>}
        </dd>
      </div>
      <SideVersionRow label={u.versionDetailsClient} value={version.clientVersion} />
      <SideVersionRow label={u.versionDetailsBackend} value={version.backendVersion} />
    </>
  )
}

interface VersionDetailsProps {
  version: DesktopVersionInfo
  channelAction?: ReactNode
  /** False when the caller already names each participant (the redesign's Version card). */
  showVersions?: boolean
  /** Whose source track drives the Channel row (defaults to the client). */
  target?: UpdateTarget
}

/**
 * Shared build-provenance display. Reads from `$desktopVersion`
 * (populated from the build stamp / `hermes:version` IPC), so every
 * surface — the About settings page, the updates overlay — shows the
 * same version, branch, commit, distribution, runtime, and install id
 * from one source of truth. Renders nothing when it has no rows.
 */
export function VersionDetails(props: VersionDetailsProps): ReactElement | null {
  const target = props.target ?? 'client'
  const status = useStore(target === 'backend' ? $backendUpdateStatus : $updateStatus)
  const track = sourceUpdateTrack(status, target)

  if (!hasVersionDetailRows(props.version, { channel: Boolean(track), showVersions: props.showVersions })) {
    return null
  }

  return <VersionDetailsList {...props} track={track} />
}

function formatDistributionLabel(
  version: DesktopVersionInfo,
  u: ReturnType<typeof useI18n>['t']['updates']
): string | null {
  // The Distribution row: one resolver owns the label policy — see
  // distribution-label.ts. Nix and Docker are product names, rendered
  // verbatim; every other shape comes from the stamp via i18n.
  if (version.distribution === 'nix') {
    return 'Nix'
  }
  if (version.distribution === 'docker') {
    return 'Docker'
  }
  const distributionKey = distributionLabelKey(version)

  return distributionKey ? u[distributionKey] : null
}

function formatRuntimeLabel(
  version: DesktopVersionInfo,
  u: ReturnType<typeof useI18n>['t']['updates']
): string | null {
  if (version.hermesRuntime?.type === 'embedded') {
    return u.versionDetailsRuntimeEmbedded
  }
  if (version.hermesRuntime?.type === 'external') {
    return version.hermesRuntime.source
      ? runtimeSourceLabel(version.hermesRuntime.source)
      : u.versionDetailsRuntimeExternal
  }

  return null
}

function VersionDetailsList({
  channelAction,
  showVersions = true,
  target = 'client',
  track,
  version
}: VersionDetailsProps & { track: SourceUpdateTrack | null }): ReactElement {
  const { t } = useI18n()
  const u = t.updates
  // A backend target always describes the connected machine's track — including in the
  // browser/Webapp on a relayed connection, where `$desktopVersion` can come from the
  // serving host rather than the selected remote machine. Label and group it beside the
  // version rows instead of under local build provenance.
  const backendChannel = target === 'backend'

  const source =
    version.source === 'ci' ? 'CI' : version.source ? version.source[0].toUpperCase() + version.source.slice(1) : null
  const distribution = formatDistributionLabel(version, u)
  const runtime = formatRuntimeLabel(version, u)

  return (
    <dl className="grid gap-2 rounded-lg border border-border/70 bg-muted/20 px-3 py-3 text-sm">
      <VersionRows show={showVersions} version={version} />
      {backendChannel && (
        <ChannelRow action={channelAction} label={t.settings.about.channel.backendTitle} track={track} />
      )}
      {version.commit && (
        <div className="flex justify-between gap-4">
          <dt className="text-muted-foreground">{u.versionDetailsCommit}</dt>
          <dd className="break-all text-right">
            <ExternalLink
              className="break-all font-mono text-xs"
              href={`https://github.com/NousResearch/hermes-agent/commit/${version.commit}`}
              native
            >
              {version.commit.slice(0, 14)}
            </ExternalLink>
            {version.dirty && <span className="text-warning"> {u.versionDetailsUncommittedChanges}</span>}
          </dd>
        </div>
      )}
      {!backendChannel && <ChannelRow action={channelAction} track={track} />}
      {source && (
        <div className="flex justify-between gap-4">
          <dt className="text-muted-foreground">{u.versionDetailsBuildOrigin}</dt>
          <dd>
            {source}
            {version.branch && version.branch !== 'main' ? ` (${version.branch})` : ''}
          </dd>
        </div>
      )}
      {distribution && (
        <div className="flex justify-between gap-4">
          <dt className="text-muted-foreground">{u.versionDetailsDistribution}</dt>
          <dd>{distribution}</dd>
        </div>
      )}
      {runtime && (
        <div className="flex justify-between gap-4">
          <dt className="text-muted-foreground">{u.versionDetailsRuntime}</dt>
          <dd className="break-all text-right">{runtime}</dd>
        </div>
      )}
      {version.installId && (
        <div className="flex justify-between gap-4">
          <dt className="text-muted-foreground">{u.versionDetailsInstallId}</dt>
          <dd className="break-all text-right font-mono text-xs">
            {version.installId} ({version.hermesRoot})
          </dd>
        </div>
      )}
    </dl>
  )
}
