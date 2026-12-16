import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useCallback, useMemo, useState } from 'react'

import { sessionFileOwnerScope } from '@/api/client'
import { Button } from '@/components/ui/button'
import { desktopFsGatewayApi, isDesktopFsRemoteMode, isReadFileErrorResult } from '@/lib/desktop-fs'
import { hostHas } from '@/lib/host-capabilities'
import { FileText } from '@/lib/icons'
import { downloadGatewayMediaFile, isArtifactFilePath } from '@/lib/media'
import { fmtDayTime } from '@/lib/time'
import { notifyError } from '@/store/notifications'

import type { ArtifactRecord } from './artifact-utils'
import { briefingLastOpened, type BriefingSeries, recordBriefingOpened, resolveBriefingSeries } from './briefings'
import { useBriefingsCopy } from './briefings-copy'

/** The machine and profile that own an edition: the chat it came from, never the window in front.
 *  An untagged record falls back to the session's known owner, then to the window's own route. */
export function briefingOwner(record: ArtifactRecord): { connectionId?: string; profile: string } {
  const profile = record.profile || 'default'
  const connectionId = record.connectionId?.trim() || sessionFileOwnerScope(record.sessionId)?.connectionId

  return connectionId ? { connectionId, profile } : { profile }
}

/** Whether the owner's files are on this computer's own disk (Electron only; a Webapp's `local` is its server). */
function onThisMachine(owner: { connectionId?: string }): boolean {
  if (owner.connectionId === LOCAL_CONNECTION_ID) {
    return hostHas('nativeHostFiles') && Boolean(window.hermesDesktop?.readFileText)
  }

  return !owner.connectionId && !isDesktopFsRemoteMode()
}

/** Whether an edition is still there, asked of the machine that owns it. A gateway that cannot
 *  confirm the file (missing, unreachable, no stat route) counts as gone, never as present. */
export async function briefingEditionAvailable(record: ArtifactRecord): Promise<boolean> {
  if (!isArtifactFilePath(record.value)) {
    return true
  }

  const owner = briefingOwner(record)

  try {
    if (onThisMachine(owner)) {
      const result = await window.hermesDesktop!.readFileText(record.value)

      return !(
        isReadFileErrorResult(result) ||
        (result && typeof result === 'object' && 'error' in result && result.error)
      )
    }

    await desktopFsGatewayApi('stat', record.value, { owner, sessionId: record.sessionId })

    return true
  } catch {
    return false
  }
}

/** Open an edition through the machine that owns it. Resolves true only when it actually opened
 *  (a gateway file saved, a local file or link handed to the system); failures are reported here. */
export async function openBriefingEdition(record: ArtifactRecord, failedLabel: string): Promise<boolean> {
  const owner = briefingOwner(record)

  try {
    if (isArtifactFilePath(record.value) && !onThisMachine(owner)) {
      const result = await downloadGatewayMediaFile(record.value, {
        owner,
        profile: owner.profile,
        sessionId: record.sessionId
      })

      return result.saved
    }

    if (window.hermesDesktop?.openExternal) {
      await window.hermesDesktop.openExternal(record.href)
    } else {
      window.open(record.href, '_blank', 'noopener,noreferrer')
    }

    return true
  } catch (error) {
    notifyError(error, failedLabel)

    return false
  }
}

interface BriefingsStripProps {
  artifacts: readonly ArtifactRecord[]
  /** Resolves false (or throws) when the edition did not open; only a real open marks it read. */
  onOpen: (record: ArtifactRecord) => Promise<boolean> | boolean
  available?: (record: ArtifactRecord) => Promise<boolean>
  className?: string
  /** The machine a series lives on, named on its card when several machines are listed. */
  machine?: (record: ArtifactRecord) => string | undefined
}

/** Each declared briefing series with its current edition and the editions it replaced. */
export function BriefingsStrip({
  artifacts,
  className,
  onOpen,
  available = briefingEditionAvailable,
  machine
}: BriefingsStripProps) {
  const series = useMemo(() => resolveBriefingSeries(artifacts), [artifacts])
  const copy = useBriefingsCopy()

  if (series.length === 0) {
    return null
  }

  return (
    <section
      aria-label={copy.title}
      className={className ? `flex flex-col gap-1.5 ${className}` : 'flex flex-col gap-1.5'}
      data-testid="briefings-strip"
    >
      <div className="text-[0.625rem] uppercase tracking-[0.08em] text-(--ui-text-tertiary)">{copy.title}</div>
      <div className="grid grid-cols-[repeat(auto-fill,minmax(16rem,1fr))] gap-2">
        {series.map(entry => (
          <BriefingCard
            available={available}
            entry={entry}
            key={entry.key}
            machine={machine?.(entry.current)}
            onOpen={onOpen}
          />
        ))}
      </div>
    </section>
  )
}

function BriefingCard({
  available,
  entry,
  machine,
  onOpen
}: {
  available: (record: ArtifactRecord) => Promise<boolean>
  entry: BriefingSeries
  machine?: string
  onOpen: (record: ArtifactRecord) => Promise<boolean> | boolean
}) {
  const copy = useBriefingsCopy()
  const [opened, setOpened] = useState(() =>
    briefingLastOpened(entry.profile, entry.series, entry.current.connectionId)
  )
  const [gone, setGone] = useState<null | string>(null)
  const [fallback, setFallback] = useState<ArtifactRecord | null>(null)

  const open = useCallback(
    async (record: ArtifactRecord) => {
      if (!(await available(record))) {
        // The picked edition is gone: offer the nearest predecessor still on disk, never a newer stranger.
        const index = [entry.current, ...entry.previous].findIndex(edition => edition.id === record.id)
        let next: ArtifactRecord | null = null

        for (const edition of entry.previous.slice(Math.max(0, index))) {
          if (edition.id !== record.id && (await available(edition))) {
            next = edition

            break
          }
        }

        setGone(record.id)
        setFallback(next)

        return
      }

      setGone(null)
      setFallback(null)

      // Read only once it really opened: a failed or cancelled open leaves the edition unread.
      const didOpen = await Promise.resolve()
        .then(() => onOpen(record))
        .then(
          result => result !== false,
          () => false
        )

      if (didOpen) {
        recordBriefingOpened(entry.profile, entry.series, record)
        setOpened(briefingLastOpened(entry.profile, entry.series, entry.current.connectionId))
      }
    },
    [available, entry, onOpen]
  )

  const unread = !opened || opened.at < (entry.current.report?.declaredAt ?? entry.current.timestamp)

  return (
    <article
      aria-label={machine ? `${entry.series} · ${machine}` : entry.series}
      className="rounded-lg border border-(--ui-stroke-tertiary) bg-(--ui-chat-bubble-background) p-2"
      data-series={entry.series}
    >
      <div className="flex items-center gap-1.5">
        <FileText className="size-3.5 shrink-0 text-(--ui-text-tertiary)" />
        <span className="min-w-0 flex-1 truncate text-[length:var(--conversation-caption-font-size)] font-medium">
          {entry.series}
        </span>
        {machine && (
          <span className="max-w-[45%] shrink-0 truncate text-[0.625rem] text-(--ui-text-secondary)" data-slot="machine">
            {machine}
          </span>
        )}
        {unread && <span className="text-[0.625rem] font-medium text-(--ui-text-accent)">{copy.unread}</span>}
      </div>
      <div className="mt-1 text-[0.625rem] text-(--ui-text-tertiary)">{copy.current}</div>
      <Button
        className="max-w-full justify-start truncate"
        data-edition="current"
        onClick={() => void open(entry.current)}
        size="xs"
        type="button"
        variant="textStrong"
      >
        {entry.current.label} · {fmtDayTime.format(new Date(entry.current.timestamp))}
      </Button>
      <div className="text-[0.625rem] text-(--ui-text-tertiary)">
        {opened ? copy.opened(fmtDayTime.format(new Date(opened.at))) : copy.neverOpened}
      </div>
      {gone && (
        <div className="mt-1 text-[0.625rem] text-(--ui-text-secondary)" role="status">
          {fallback ? copy.gone : copy.noneAvailable}
          {fallback && (
            <Button className="ml-1" onClick={() => void open(fallback)} size="xs" type="button" variant="textStrong">
              {copy.openPrevious}
            </Button>
          )}
        </div>
      )}
      {entry.previous.length > 0 && (
        <details className="mt-1">
          <summary className="cursor-pointer text-[0.625rem] text-(--ui-text-tertiary)">
            {copy.previous} ({entry.previous.length})
          </summary>
          <ul className="mt-0.5 flex flex-col">
            {entry.previous.map(edition => (
              <li key={edition.id}>
                <Button
                  className="max-w-full justify-start truncate"
                  data-edition="previous"
                  onClick={() => void open(edition)}
                  size="xs"
                  type="button"
                  variant="ghost"
                >
                  {edition.label} · {fmtDayTime.format(new Date(edition.timestamp))}
                </Button>
              </li>
            ))}
          </ul>
        </details>
      )}
    </article>
  )
}
