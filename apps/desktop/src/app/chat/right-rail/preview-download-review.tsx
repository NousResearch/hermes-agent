import { useStore } from '@nanostores/react'
import { type RefObject, useEffect } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import {
  $mountedPreviewGuests,
  $previewDownloads,
  decidePreviewDownload,
  dismissPreviewDownload,
  mountPreviewGuest,
  revealPreviewDownload,
  watchPreviewDownloads
} from '@/store/preview-downloads'

import type { PreviewDownloadView } from '../../../../electron/preview-download-types'

const SIZE_UNITS = ['byte', 'kilobyte', 'megabyte', 'gigabyte'] as const

function formatSize(bytes: number): string {
  let value = bytes
  let unit = 0

  while (value >= 1024 && unit < SIZE_UNITS.length - 1) {
    value /= 1024
    unit += 1
  }

  return new Intl.NumberFormat(undefined, {
    maximumFractionDigits: unit === 0 ? 0 : 1,
    style: 'unit',
    unit: SIZE_UNITS[unit],
    unitDisplay: 'narrow'
  }).format(value)
}

function guestIdOf(content: HTMLElement | null): null | number {
  const webview = content?.querySelector('webview') as ({ getWebContentsId?: () => number } & Element) | null | undefined

  try {
    return webview?.getWebContentsId?.() ?? null
  } catch {
    // Electron throws until the guest attaches.
    return null
  }
}

function DownloadCard({ view }: { view: PreviewDownloadView }) {
  const { t } = useI18n()
  const copy = t.preview.web
  const kind = view.mimeType.split(';')[0].trim()
  const facts = [kind || null, view.totalBytes > 0 ? formatSize(view.totalBytes) : copy.downloadUnknownSize]

  return (
    <div
      aria-label={copy.downloadTitle}
      className={cn(
        'pointer-events-auto flex w-full flex-col gap-1.5 rounded-md border bg-(--panel-bg,var(--background)) p-3 text-xs shadow-nous',
        view.active && view.state === 'review' ? 'border-destructive/60' : 'border-border'
      )}
      data-active={view.active ? 'true' : 'false'}
      data-slot="preview-download"
      data-state={view.state}
      role="group"
    >
      <div className="flex items-center gap-2">
        <Codicon className="text-muted-foreground" name={view.active ? 'warning' : 'cloud-download'} />
        <span className="min-w-0 flex-1 truncate font-medium" title={view.filename}>
          {view.filename}
        </span>
        {view.state !== 'review' && view.state !== 'saving' ? (
          <Button
            aria-label={copy.downloadDismiss}
            onClick={() => dismissPreviewDownload(view.id)}
            size="icon-xs"
            variant="ghost"
          >
            <Codicon name="close" />
          </Button>
        ) : null}
      </div>
      <div className="text-muted-foreground" data-slot="preview-download-facts">
        {facts.filter(Boolean).join(' · ')}
      </div>
      <div className="text-muted-foreground" data-slot="preview-download-source">
        {copy.downloadFrom(view.sourceHost)}
        {view.redirectedFrom ? ` · ${copy.downloadRedirected(view.redirectedFrom)}` : ''}
      </div>
      {view.state === 'review' ? (
        <>
          {view.active ? (
            <div className="text-destructive" data-slot="preview-download-warning">
              {copy.downloadActiveWarning}
            </div>
          ) : (
            <div className="text-muted-foreground">{copy.downloadHeld}</div>
          )}
          <div className="flex justify-end gap-1.5 pt-1">
            <Button
              onClick={() => void decidePreviewDownload(view.id, 'discard')}
              size="xs"
              variant={view.active ? 'default' : 'ghost'}
            >
              {copy.downloadDiscard}
            </Button>
            <Button
              onClick={() => void decidePreviewDownload(view.id, 'save')}
              size="xs"
              variant={view.active ? 'ghost' : 'default'}
            >
              {view.active ? copy.downloadKeepAnyway : copy.downloadSave}
            </Button>
          </div>
        </>
      ) : null}
      {view.state === 'saving' ? <div className="text-muted-foreground">{copy.downloadSaving}</div> : null}
      {view.state === 'saved' ? (
        <div className="flex items-center justify-between gap-2">
          <span className="min-w-0 truncate">{copy.downloadSaved(view.savedName ?? view.filename)}</span>
          <Button onClick={() => void revealPreviewDownload(view.id)} size="xs" variant="ghost">
            {copy.downloadShow}
          </Button>
        </div>
      ) : null}
      {view.state === 'discarded' ? <div className="text-muted-foreground">{copy.downloadDiscarded}</div> : null}
      {view.state === 'failed' ? <div className="text-destructive">{copy.downloadFailed}</div> : null}
    </div>
  )
}

function DownloadList({ views }: { views: PreviewDownloadView[] }) {
  // Bounded and scrollable: older cards (and their buttons) stay reachable under newer ones.
  return (
    <div className="pointer-events-auto flex max-h-full min-h-0 flex-col gap-2 overflow-y-auto" data-slot="preview-downloads-list">
      {views.map(view => (
        <DownloadCard key={view.id} view={view} />
      ))}
    </div>
  )
}

/** Review cards for the downloads this pane's in-app browser page started. `contentRef` is the
 *  pane body holding that page's `<webview>`. */
export function PreviewDownloadReview({ contentRef }: { contentRef: RefObject<HTMLElement | null> }) {
  const downloads = useStore($previewDownloads)

  useEffect(() => watchPreviewDownloads(), [])

  const guestId = guestIdOf(contentRef.current)

  useEffect(() => (guestId === null ? undefined : mountPreviewGuest(guestId)), [guestId])

  const mine = Object.values(downloads).filter(view => view.guestId === guestId)

  if (!mine.length) {
    return null
  }

  return (
    <div
      className="pointer-events-none absolute inset-3 z-20 flex flex-col justify-end"
      data-slot="preview-downloads"
    >
      <DownloadList views={mine} />
    </div>
  )
}

/** The window's own queue for downloads whose page is no longer in a pane here (its tab popped
 *  out to another window, was closed, or docked back as a new page). Electron reports a download
 *  only to the window that received it and accepts its decision only from there, so the card stays
 *  in that window rather than following the page. Each window shell mounts this once. */
export function PreviewDownloadQueue() {
  const downloads = useStore($previewDownloads)
  const mounted = useStore($mountedPreviewGuests)

  useEffect(() => watchPreviewDownloads(), [])

  const orphaned = Object.values(downloads).filter(view => !mounted.has(view.guestId))

  if (!orphaned.length) {
    return null
  }

  return (
    <div
      className="pointer-events-none fixed right-4 bottom-12 z-40 flex max-h-[min(32rem,calc(100vh-8rem))] w-80 flex-col justify-end"
      data-slot="preview-downloads-window"
    >
      <DownloadList views={orphaned} />
    </div>
  )
}
