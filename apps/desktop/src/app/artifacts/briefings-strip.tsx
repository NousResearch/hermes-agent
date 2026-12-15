import { useCallback, useMemo, useState } from 'react'

import { Button } from '@/components/ui/button'
import { FileText } from '@/lib/icons'
import { isArtifactFilePath, isRemoteGateway } from '@/lib/media'
import { fmtDayTime } from '@/lib/time'

import type { ArtifactRecord } from './artifact-utils'
import { briefingLastOpened, type BriefingSeries, recordBriefingOpened, resolveBriefingSeries } from './briefings'
import { useBriefingsCopy } from './briefings-copy'

/** Whether a local edition is still on disk. Remote files are left to the open itself. */
export async function briefingEditionAvailable(record: ArtifactRecord): Promise<boolean> {
  const read = window.hermesDesktop?.readFileText

  if (!read || isRemoteGateway() || !isArtifactFilePath(record.value)) {
    return true
  }

  try {
    const result = await read(record.value)

    return !(result && typeof result === 'object' && 'error' in result && result.error)
  } catch {
    return false
  }
}

interface BriefingsStripProps {
  artifacts: readonly ArtifactRecord[]
  onOpen: (record: ArtifactRecord) => Promise<void> | void
  available?: (record: ArtifactRecord) => Promise<boolean>
  className?: string
}

/** Each declared briefing series with its current edition and the editions it replaced. */
export function BriefingsStrip({
  artifacts,
  className,
  onOpen,
  available = briefingEditionAvailable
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
          <BriefingCard available={available} entry={entry} key={entry.key} onOpen={onOpen} />
        ))}
      </div>
    </section>
  )
}

function BriefingCard({
  available,
  entry,
  onOpen
}: {
  available: (record: ArtifactRecord) => Promise<boolean>
  entry: BriefingSeries
  onOpen: (record: ArtifactRecord) => Promise<void> | void
}) {
  const copy = useBriefingsCopy()
  const [opened, setOpened] = useState(() => briefingLastOpened(entry.profile, entry.series))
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
      recordBriefingOpened(entry.profile, entry.series, record)
      setOpened(briefingLastOpened(entry.profile, entry.series))
      await onOpen(record)
    },
    [available, entry, onOpen]
  )

  const unread = !opened || opened.at < entry.current.timestamp

  return (
    <article
      className="rounded-lg border border-(--ui-stroke-tertiary) bg-(--ui-chat-bubble-background) p-2"
      data-series={entry.series}
    >
      <div className="flex items-center gap-1.5">
        <FileText className="size-3.5 shrink-0 text-(--ui-text-tertiary)" />
        <span className="min-w-0 flex-1 truncate text-[length:var(--conversation-caption-font-size)] font-medium">
          {entry.series}
        </span>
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
