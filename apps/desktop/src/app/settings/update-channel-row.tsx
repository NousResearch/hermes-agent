import { useStore } from '@nanostores/react'
import { type ReactElement, useState } from 'react'

import { Button } from '@/components/ui/button'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { useI18n } from '@/i18n'
import { openExternalLink } from '@/lib/external-link'
import { triggerHaptic } from '@/lib/haptics'
import { ExternalLink } from '@/lib/icons'
import { confirm } from '@/store/confirm'
import { notifyError } from '@/store/notifications'
import { usePortalShell } from '@/store/shell-variant'
import {
  $desktopVersion,
  $updateChecking,
  $updateStatus,
  checkUpdates,
  setUpdateChannel,
  type SourceUpdateChannel,
  sourceUpdateChannel
} from '@/store/updates'
import { type PackagedUpdateChannel, packagedUpdateChannel } from '@/store/updates-channel'

import { ListRow, Pill } from './primitives'

export const CANARY_DOWNLOADS_URL = 'https://hermes-assets.nousresearch.com/releases/canary/index.html'
export const CANARY_DOCS_URL = 'https://hermesagent.com/docs/getting-started/updating#canary-nightly-builds'
export const STABLE_DOWNLOADS_URL = 'https://hermesagent.com/'

function SourceUpdateChannelRow({ saved }: { saved: SourceUpdateChannel }): ReactElement {
  const { t } = useI18n()
  const a = t.settings.about.channel
  const checking = useStore($updateChecking)
  // The confirmed choice paints at once; the check that follows the save can be slow.
  const [pending, setPending] = useState<SourceUpdateChannel | null>(null)
  const channel = pending ?? saved

  const change = async (next: SourceUpdateChannel): Promise<void> => {
    if (next === channel) {
      return
    }

    // Main → stable can land on an older commit than the one running now.
    if (
      next === 'stable' &&
      !(await confirm({
        title: a.stableConfirmTitle,
        description: a.stableConfirmBody,
        confirmLabel: a.stableConfirm
      }))
    ) {
      return
    }

    triggerHaptic('crisp')
    setPending(next)

    try {
      await setUpdateChannel(next)
    } catch (error) {
      // A throw may still follow a save, so re-read the install instead of guessing.
      notifyError(error, a.failed)
      void checkUpdates()
    } finally {
      setPending(null)
    }
  }

  return (
    <ListRow
      action={
        <SegmentedControl
          disabled={checking || pending !== null}
          onChange={id => void change(id)}
          options={[
            { id: 'stable', label: a.stable },
            { id: 'main', label: a.main }
          ]}
          value={channel}
        />
      }
      description={a.description}
      title={a.title}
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

/**
 * Interactive channel selector for source checkouts; read-only baked channel
 * badge plus side-by-side installer or docs link for packaged builds.
 */
export function UpdateChannelRow(): ReactElement | null {
  const status = useStore($updateStatus)
  const version = useStore($desktopVersion)
  const saved = sourceUpdateChannel(status)

  if (saved !== null) {
    return <SourceUpdateChannelRow saved={saved} />
  }

  const packaged = packagedUpdateChannel(status, version)

  return packaged ? <PackagedUpdateChannelRow packaged={packaged} /> : null
}
