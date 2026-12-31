import { useStore } from '@nanostores/react'
import { type RefObject, useLayoutEffect, useRef, useState } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { ImageLightbox } from '@/components/chat/zoomable-image'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useImageDownload } from '@/hooks/use-image-download'
import { useI18n } from '@/i18n'
import { readDesktopFileDataUrlLocalFirst } from '@/lib/desktop-fs'
import { AlertCircle, AudioLines, FileText, FolderOpen, ImageIcon, Link, Loader2, Play, Terminal } from '@/lib/icons'
import { normalizeOrLocalPreviewTarget } from '@/lib/local-preview'
import { cn } from '@/lib/utils'
import type { ComposerAttachment } from '@/store/composer'
import { notifyError } from '@/store/notifications'
import { openPreview } from '@/store/preview'

import { chatSurfaceRoot } from '../surface-vars'

/** One row of attachments with its margins: the least the tray ever shows. */
const TRAY_MIN_PX = 56
/** The part of the chat's height the tray may take before it scrolls. */
const TRAY_SHARE = 0.4

/**
 * Keeps every attachment reachable: the dock grows upward, so a tray without a limit pushed its first
 * rows out of the window. The limit comes from the chat's own height (a tile is lower than the window)
 * less what else the dock holds, and is only worked out when one of those boxes changes size.
 */
function useTrayLimit(tray: RefObject<HTMLDivElement | null>, count: number) {
  const shown = useRef(0)

  useLayoutEffect(() => {
    const el = tray.current
    const dock = el?.closest<HTMLElement>('[data-slot="composer-dock"]')
    const surface = chatSurfaceRoot(el)

    if (!el || !dock || !surface || typeof ResizeObserver === 'undefined') {
      return
    }

    const fit = () => {
      const height = surface.clientHeight

      // A hidden pane has no height to share out.
      if (height > 0) {
        const room = height - (dock.offsetHeight - el.offsetHeight) - 8

        el.style.maxHeight = `${Math.round(Math.max(TRAY_MIN_PX, Math.min(room, height * TRAY_SHARE)))}px`
      }
    }

    const observer = new ResizeObserver(fit)

    fit()
    observer.observe(surface)
    observer.observe(dock)

    return () => observer.disconnect()
  }, [tray])

  // The newest attachment is the last one: bring it into view when it arrives.
  useLayoutEffect(() => {
    if (tray.current && count > shown.current) {
      tray.current.scrollTop = tray.current.scrollHeight
    }

    shown.current = count
  }, [count, tray])
}

export function AttachmentList({
  attachments,
  onRemove,
  portal = false
}: {
  attachments: ComposerAttachment[]
  onRemove?: (id: string) => void
  /** The redesign's chip: filename + extension only; size/type only when the upload failed. */
  portal?: boolean
}) {
  const tray = useRef<HTMLDivElement>(null)

  useTrayLimit(tray, attachments.length)

  return (
    <div
      className="flex max-h-[40dvh] max-w-full flex-shrink-0 scroll-p-1 flex-wrap gap-1.5 overflow-x-hidden overflow-y-auto overscroll-contain p-1 [scrollbar-width:thin]"
      data-slot="composer-attachments"
      ref={tray}
    >
      {attachments.filter(Boolean).map(attachment => (
        <AttachmentPill
          attachment={attachment}
          key={attachment.occurrenceId ? `occ:${attachment.occurrenceId}` : attachment.id}
          onRemove={onRemove}
          portal={portal}
        />
      ))}
    </div>
  )
}

/** Redesign chips name the file and its extension; classic keeps the label as authored. */
function attachmentDisplayLabel(label: string, portal: boolean): string {
  return portal ? (label.split(/[\\/]/).pop() ?? label) : label
}

/** Size/type is diagnostic on the redesign: only an upload error earns the second line. */
function attachmentDisplayDetail(
  detail: string | undefined,
  portal: boolean,
  hasUploadError: boolean
): string | undefined {
  return portal && !hasUploadError ? undefined : detail
}

const KIND_ICONS = {
  audio: AudioLines,
  file: FileText,
  folder: FolderOpen,
  image: ImageIcon,
  terminal: Terminal,
  url: Link,
  video: Play
} as const

/** The pill's square: the image itself when one is cached, else the kind's icon, under the upload state. */
function AttachmentThumb({ attachment }: { attachment: ComposerAttachment }) {
  const Icon = KIND_ICONS[attachment.kind]
  const image = attachment.kind === 'image' ? attachment.thumbnailUrl || attachment.previewUrl : undefined

  return (
    <span className="relative grid size-8 shrink-0 place-items-center overflow-hidden rounded-lg border border-border/55 bg-muted/35 text-muted-foreground">
      {image ? (
        <img alt={attachment.label} className="size-full object-cover" draggable={false} src={image} />
      ) : (
        <Icon className="size-3.5" />
      )}
      {attachment.uploadState === 'uploading' && (
        <span className="absolute inset-0 grid place-items-center bg-background/60 backdrop-blur-[1px]">
          <Loader2 className="size-3.5 animate-spin text-foreground/75" />
        </span>
      )}
      {attachment.uploadState === 'error' && (
        <span className="absolute inset-0 grid place-items-center bg-destructive/15">
          <AlertCircle className="size-3.5 text-destructive" />
        </span>
      )}
    </span>
  )
}

function AttachmentPill({
  attachment,
  onRemove,
  portal = false
}: {
  attachment: ComposerAttachment
  onRemove?: (id: string) => void
  portal?: boolean
}) {
  const { t } = useI18n()
  const c = t.composer

  // The tile's cwd when this pill lives in a tile composer, not the primary's:
  // a relative attachment path has to resolve against its own session's root.
  const cwd = useStore(useSessionView().$cwd)
  const isUploading = attachment.uploadState === 'uploading'
  const hasUploadError = attachment.uploadState === 'error'

  const canPreview = attachment.kind !== 'folder' && attachment.kind !== 'terminal' && !isUploading

  const detail = attachment.detail && attachment.detail !== attachment.label ? attachment.detail : undefined
  const shownLabel = attachmentDisplayLabel(attachment.label, portal)
  const shownDetail = attachmentDisplayDetail(detail, portal, hasUploadError)

  // Keep full image bytes out of composer state. New chips read their path only
  // when clicked; previewUrl remains a compatibility fallback for older drafts.
  const [loadedImageSrc, setLoadedImageSrc] = useState<string>()
  const lightboxSrc = attachment.kind === 'image' && !isUploading ? attachment.previewUrl || loadedImageSrc : undefined
  const [lightboxOpen, setLightboxOpen] = useState(false)
  const { download, saving } = useImageDownload(lightboxSrc)

  async function openAttachment() {
    if (!canPreview) {
      return
    }

    if (attachment.kind === 'image') {
      try {
        let source = lightboxSrc || ''

        // Upload may replace `path` with a gateway-side staged path while
        // `detail` still carries the original host path. If submit then fails,
        // keep the surviving chip previewable across split-filesystem setups.
        if (!source) {
          const paths = [attachment.path, attachment.detail].filter(
            (path, index, candidates): path is string => Boolean(path) && candidates.indexOf(path) === index
          )

          let lastError: unknown

          for (const path of paths) {
            try {
              source = await readDesktopFileDataUrlLocalFirst(path)

              if (source) {
                break
              }
            } catch (error) {
              lastError = error
            }
          }

          if (!source && lastError) {
            throw lastError
          }
        }

        if (!source) {
          throw new Error(c.couldNotPreview(attachment.label))
        }

        setLoadedImageSrc(source)
        setLightboxOpen(true)
      } catch (error) {
        notifyError(error, c.previewUnavailable)
      }

      return
    }

    const rawTarget =
      attachment.path ||
      attachment.detail ||
      attachment.refText?.replace(/^@(file|image|url):/, '') ||
      attachment.label ||
      ''

    const target = rawTarget.replace(/^`|`$/g, '')

    if (!target) {
      return
    }

    try {
      const preview = await normalizeOrLocalPreviewTarget(target, cwd || undefined)

      if (!preview) {
        throw new Error(c.couldNotPreview(attachment.label))
      }

      openPreview(preview)
    } catch (error) {
      notifyError(error, c.previewUnavailable)
    }
  }

  return (
    <>
      <Tip label={attachment.path || attachment.detail || attachment.label}>
        <div className="flex min-w-0 max-w-full items-center gap-1">
          <button
            aria-busy={isUploading || undefined}
            aria-label={canPreview ? c.previewLabel(attachment.label) : attachment.label}
            className={cn(
              'flex min-w-0 max-w-56 items-center gap-2 rounded-2xl border bg-background/50 px-2 py-1.5 text-left shadow-[inset_0_1px_0_rgba(255,255,255,0.18)] transition-colors disabled:cursor-default',
              hasUploadError
                ? 'border-destructive/45 hover:border-destructive/60'
                : 'border-border/60 hover:border-primary/35 hover:bg-accent/45'
            )}
            data-kind={attachment.kind}
            data-slot="composer-attachment"
            data-upload-error={hasUploadError ? '' : undefined}
            disabled={!canPreview}
            onClick={() => void openAttachment()}
            type="button"
          >
            <AttachmentThumb attachment={attachment} />
            <span className="min-w-0">
              <span className="block truncate text-[0.72rem] font-medium leading-4 text-foreground/90">
                {shownLabel}
              </span>
              {shownDetail && (
                <span
                  className={cn(
                    'block truncate text-[0.62rem] leading-3.5',
                    hasUploadError ? 'text-destructive/80' : 'text-muted-foreground/65'
                  )}
                >
                  {shownDetail}
                </span>
              )}
            </span>
          </button>
          {onRemove && (
            <Button
              aria-label={c.removeAttachment(attachment.label)}
              // A finger gets the free space around the button too, without reaching into the name.
              className="relative pointer-coarse:before:absolute pointer-coarse:before:-inset-x-1 pointer-coarse:before:-inset-y-1.5"
              data-slot="composer-attachment-remove"
              onClick={() => onRemove(attachment.id)}
              size="icon-compact"
              type="button"
              variant="secondary"
            >
              <Codicon name="close" size="1rem" />
            </Button>
          )}
        </div>
      </Tip>
      {lightboxSrc && (
        <ImageLightbox
          alt={attachment.label}
          copy={t.desktop}
          onClick={download}
          onOpenChange={open => {
            setLightboxOpen(open)

            if (!open && !attachment.previewUrl) {
              setLoadedImageSrc(undefined)
            }
          }}
          open={lightboxOpen}
          saving={saving}
          src={lightboxSrc}
        />
      )}
    </>
  )
}
