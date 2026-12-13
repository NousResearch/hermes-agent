import { useStore } from '@nanostores/react'
import { type ReactElement, useState } from 'react'

import { resolveOwnerNow } from '@/api/client'
import { Button } from '@/components/ui/button'
import { SegmentedControl } from '@/components/ui/segmented-control'
import type { HermesConnection } from '@/global'
import { useI18n } from '@/i18n'
import { openExternalLink } from '@/lib/external-link'
import { triggerHaptic } from '@/lib/haptics'
import { ExternalLink } from '@/lib/icons'
import { confirm, confirmInScope } from '@/store/confirm'
import { notifyError } from '@/store/notifications'
import { $connection } from '@/store/session'
import { usePortalShell } from '@/store/shell-variant'
import {
  $backendUpdateChecking,
  $backendUpdateStatus,
  $desktopVersion,
  $updateChecking,
  $updateStatus,
  checkBackendUpdates,
  checkUpdates,
  setBackendUpdateChannel,
  setUpdateChannel,
  type UpdateTarget
} from '@/store/updates'
import {
  type PackagedUpdateChannel,
  packagedUpdateChannel,
  type SourceUpdateChannel,
  sourceUpdateChannel
} from '@/store/updates-channel'

import { ListRow, Pill } from './primitives'

export const CANARY_DOWNLOADS_URL = 'https://hermes-assets.nousresearch.com/releases/canary/index.html'
export const CANARY_DOCS_URL = 'https://hermesagent.com/docs/getting-started/updating#canary-nightly-builds'
export const STABLE_DOWNLOADS_URL = 'https://hermesagent.com/'

interface SourceUpdateChannelRowProps {
  saved: SourceUpdateChannel
  target: UpdateTarget
  title?: string
}

const connectionScope = (conn: HermesConnection | null): string =>
  `${conn?.mode ?? ''}|${conn?.baseUrl ?? ''}|${conn?.connectionId ?? ''}`

function SourceUpdateChannelRow({ saved, target, title }: SourceUpdateChannelRowProps): ReactElement {
  const { t } = useI18n()
  const a = t.settings.about.channel
  const checking = useStore(target === 'backend' ? $backendUpdateChecking : $updateChecking)
  const connection = useStore($connection)
  const scope = target === 'backend' ? connectionScope(connection) : 'client'
  // The confirmed choice paints at once; the check that follows the save can be slow.
  const [pending, setPending] = useState<{ channel: SourceUpdateChannel; scope: string } | null>(null)
  const activePending = pending?.scope === scope ? pending.channel : null
  const channel = activePending ?? saved

  const change = async (next: SourceUpdateChannel): Promise<void> => {
    if (next === channel) {
      return
    }

    const ownerAtAsk =
      target === 'backend' ? resolveOwnerNow({ connectionId: connection?.connectionId ?? undefined }) : undefined

    // Moving to stable releases can land on an older commit than the one running now.
    if (next === 'stable') {
      const ask = target === 'backend' ? confirmInScope : confirm
      const confirmed = await ask({
        title: a.stableConfirmTitle,
        description: a.stableConfirmBody,
        confirmLabel: a.stableConfirm
      })

      if (!confirmed || (target === 'backend' && connectionScope($connection.get()) !== scope)) {
        return
      }
    }

    triggerHaptic('crisp')
    setPending({ channel: next, scope })

    try {
      await (target === 'backend' ? setBackendUpdateChannel(next, ownerAtAsk) : setUpdateChannel(next))
    } catch (error) {
      // A throw may still follow a save, so re-read the install instead of guessing.
      notifyError(error, a.failed)
      if (target !== 'backend' || connectionScope($connection.get()) === scope) {
        void (target === 'backend' ? checkBackendUpdates({ force: true }) : checkUpdates())
      }
    } finally {
      setPending(current => (current?.scope === scope ? null : current))
    }
  }

  return (
    <ListRow
      action={
        <SegmentedControl
          disabled={checking || activePending !== null}
          onChange={id => void change(id)}
          options={[
            { id: 'stable', label: a.stable },
            { id: 'canary', label: t.updates.channels.canary },
            { id: 'main', label: a.main }
          ]}
          sizing="content"
          value={channel}
        />
      }
      description={a.description}
      title={title ?? a.title}
    />
  )
}

function PackagedUpdateChannelRow({ packaged }: { packaged: PackagedUpdateChannel }): ReactElement {
  const { t } = useI18n()
  const redesign = usePortalShell()
  const a = t.settings.about.channel
  const normalized = packaged.channel.toLowerCase()
  const isStable = normalized === 'stable'
  const isCanary = normalized === 'canary'
  const channelLabel = isStable ? t.updates.channels.stable : isCanary ? t.updates.channels.canary : packaged.channel

  const isStoreStable = packaged.storeManaged && isStable

  const description = isStoreStable
    ? a.packagedStoreDescription
    : isStable
      ? a.packagedStableDescription
      : isCanary
        ? a.packagedCanaryDescription
        : a.packagedChannelDescription(packaged.channel)

  const actionUrl = isStoreStable ? CANARY_DOCS_URL : isStable ? CANARY_DOWNLOADS_URL : STABLE_DOWNLOADS_URL
  const actionLabel = isStoreStable ? a.aboutCanary : isStable ? a.downloadCanary : a.downloadStable

  return (
    <ListRow
      action={
        <Button
          asChild
          className={redesign ? 'text-[length:var(--portal-type-ui-size)]' : undefined}
          size="sm"
          variant="outline"
        >
          <a
            href={actionUrl}
            onClick={event => {
              event.preventDefault()
              openExternalLink(actionUrl)
            }}
            rel="noopener noreferrer"
            target="_blank"
          >
            {actionLabel}
            <ExternalLink className="size-3" />
          </a>
        </Button>
      }
      description={description}
      title={
        <span className="inline-flex flex-wrap items-center gap-2">
          <span>{a.title}</span>
          <Pill tone={isCanary ? 'warn' : 'muted'}>{channelLabel}</Pill>
        </span>
      }
    />
  )
}

interface UpdateChannelRowProps {
  target?: UpdateTarget
  title?: string
}

/**
 * Interactive channel selector for source checkouts (local client or remote/Webapp
 * source backend); read-only baked channel badge plus side-by-side installer or
 * docs link for packaged client builds.
 */
export function UpdateChannelRow({ target = 'client', title }: UpdateChannelRowProps = {}): ReactElement | null {
  const clientStatus = useStore($updateStatus)
  const backendStatus = useStore($backendUpdateStatus)
  const version = useStore($desktopVersion)

  if (target === 'backend') {
    const saved = sourceUpdateChannel(backendStatus, 'backend')

    return saved !== null ? <SourceUpdateChannelRow saved={saved} target="backend" title={title} /> : null
  }

  const saved = sourceUpdateChannel(clientStatus, 'client')

  if (saved !== null) {
    return <SourceUpdateChannelRow saved={saved} target="client" title={title} />
  }

  const packaged = packagedUpdateChannel(clientStatus, version)

  return packaged ? <PackagedUpdateChannelRow packaged={packaged} /> : null
}
