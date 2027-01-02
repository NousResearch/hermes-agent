'use client'

import { useStore } from '@nanostores/react'
import {
  type ComponentProps,
  createContext,
  type CSSProperties,
  type ReactNode,
  useCallback,
  useContext,
  useEffect,
  useId,
  useRef,
  useState
} from 'react'

import { ShowInFolder } from '@/components/chat/show-in-folder'
import { ErrorBoundary } from '@/components/error-boundary'
import { Dialog, DialogContent } from '@/components/ui/dialog'
import { useZoomPan } from '@/components/ui/use-zoom-pan'
import { useImageDownload } from '@/hooks/use-image-download'
import { useI18n } from '@/i18n'
import { ChevronLeft, ChevronRight, Download, ZoomIn, ZoomOut } from '@/lib/icons'
import {
  LIGHTBOX_OWNER_ATTR,
  LIGHTBOX_SRC_ATTR,
  lightboxNeighbors,
  type LightboxNeighbors,
  lightboxOccurrence,
  lightboxThumbnailButton,
  NO_LIGHTBOX_NEIGHBORS,
  revealLightboxThumbnail
} from '@/lib/lightbox-gallery'
import { cn } from '@/lib/utils'
import {
  $transcriptLightbox,
  adoptTranscriptLightbox,
  closeHostedLightbox,
  closeTranscriptLightbox,
  openTranscriptLightbox,
  type TranscriptLightbox
} from '@/store/transcript-lightbox'

export interface ZoomableImageProps extends ComponentProps<'img'> {
  /** Classes for the click target around the image, e.g. a definite height inside a reserved frame. */
  buttonClassName?: string
  containerClassName?: string
  /** The image's file as the transcript names it: offers "Show in Explorer" when it is on this computer. */
  filePath?: string
  slot?: string
  /** Full-resolution source for the lightbox and download. When set, the inline
   * `<img>` keeps its bounded `src` (avoiding heavy inline paints) while the
   * zoom view and Save action use the original — so a click-to-zoom shows real
   * detail instead of an upscaled thumbnail. Defaults to `src`. */
  zoomSrc?: string
}

export interface ImageActionCopy {
  downloadImage: string
  savingImage: string
  zoomIn: string
  zoomOut: string
  resetZoom: string
  previousImage?: string
  nextImage?: string
}

/** Lightbox step targets: the neighbouring sources, and the callback that opens one. */
export interface LightboxGallery extends LightboxNeighbors {
  onStep: (src: string) => void
}

// Unique across React roots: `useId` restarts per root, and a chat pane can
// mount its own. Only the instance holding the stored id draws a viewer.
let lightboxOwnerSequence = 0

/** Open the viewer owned by the thumbnail element `anchor`. */
function openThumbnail(src: string, anchor: HTMLElement | null | undefined) {
  const owner = anchor?.getAttribute(LIGHTBOX_OWNER_ATTR)

  if (anchor && owner) {
    openTranscriptLightbox(src, owner, lightboxOccurrence(anchor, src))
  }
}

const LightboxHostContext = createContext<string | null>(null)

/**
 * Shows the open image of the chat it wraps. A thumbnail in a tool drawer
 * unmounts when the agent moves to its next step, so a viewer mounted beside it
 * would close under the reader (#177595); mounted here it keeps its zoom and pan
 * until it is dismissed or the chat changes. Hosted images have no gallery:
 * those exist only outside chats (a plugin's screenshots).
 */
export function TranscriptLightboxHost({ children, sessionId }: { children: ReactNode; sessionId: string | null }) {
  const { t } = useI18n()
  const host = useId()
  const openLightbox = useStore($transcriptLightbox)
  const current = openLightbox?.hosted?.host === host ? openLightbox : null
  // The last image stays rendered while the dialog animates out.
  const shownRef = useRef<TranscriptLightbox | null>(null)
  shownRef.current = current ?? shownRef.current
  const src = shownRef.current?.src ?? ''
  const image = shownRef.current?.hosted
  const { download, saving } = useImageDownload(src)

  useEffect(() => () => closeHostedLightbox(host), [host, sessionId])

  const closeLightbox = useCallback(() => closeHostedLightbox(host), [host])

  return (
    <LightboxHostContext.Provider value={host}>
      {children}
      {src && (
        // A viewer failure must not escape to the surface hosting the chat;
        // close the viewer and keep the rest of the host standing.
        <ErrorBoundary
          fallback={({ reset }) => (
            <LightboxErrorRecovery close={closeLightbox} open={current !== null} reset={reset} />
          )}
          label="image-lightbox"
        >
          <ImageLightbox
            alt={image?.alt}
            copy={t.desktop}
            filePath={image?.filePath}
            onClick={download}
            onOpenChange={open => !open && closeHostedLightbox(host)}
            open={current !== null}
            // A remounted row has a new thumbnail; a retracted drawer has none.
            returnFocus={() =>
              image?.opener?.isConnected ? image.opener : lightboxThumbnailButton(image?.chat ?? null, src)
            }
            saving={saving}
            src={src}
          />
        </ErrorBoundary>
      )}
    </LightboxHostContext.Provider>
  )
}

export function ZoomableImage({
  buttonClassName,
  className,
  containerClassName,
  filePath,
  src,
  zoomSrc,
  alt,
  slot,
  ...props
}: ZoomableImageProps) {
  const { t } = useI18n()
  const copy = t.desktop
  // The lightbox and Save action prefer the full-resolution source; the inline
  // thumbnail (`src`) stays the cheap paint.
  const fullSrc = zoomSrc || src || ''
  const { download, saving } = useImageDownload(fullSrc)
  // The open entry lives in a store, not local state: transcript rows (and the
  // markdown leaves inside them) remount while a turn streams — the render-
  // budget slice can drop the row, and the streaming re-parse re-mounts AST
  // leaves — which used to close a user-opened lightbox with no gesture
  // (#123018). It names this instance as the owner, though, so the other copy
  // of an image with the same source does not draw a second viewer (#175935).
  const [owner] = useState(() => `lightbox-${++lightboxOwnerSequence}`)
  const lightbox = useStore($transcriptLightbox)
  const lightboxOpen =
    lightbox !== null && !lightbox.hosted && lightbox.src === fullSrc && lightbox.owner === owner
  const host = useContext(LightboxHostContext)
  const canOpen = Boolean(src)
  const anchorRef = useRef<HTMLSpanElement>(null)
  const thumbnailRef = useRef<HTMLButtonElement>(null)
  // Neighbours are read from the DOM when this image's lightbox opens: an
  // image inside a gallery container (a plugin's screenshots) steps through
  // its siblings; any other image has none.
  const [neighbors, setNeighbors] = useState<LightboxNeighbors>(NO_LIGHTBOX_NEIGHBORS)

  // A remounted copy inherits the open viewer from its occurrence; one whose
  // owner is still mounted leaves it alone.
  useEffect(() => {
    const anchor = anchorRef.current

    if (anchor) {
      adoptTranscriptLightbox(fullSrc, owner, anchor)
    }
  }, [fullSrc, owner])

  useEffect(() => {
    setNeighbors(lightboxOpen ? lightboxNeighbors(anchorRef.current, fullSrc) : NO_LIGHTBOX_NEIGHBORS)
  }, [lightboxOpen, fullSrc])

  const gallery: LightboxGallery = {
    ...neighbors,
    onStep: target => openThumbnail(target, revealLightboxThumbnail(anchorRef.current, target))
  }

  const closeLightbox = useCallback(() => closeTranscriptLightbox(fullSrc, owner), [fullSrc, owner])

  const openImage = () => {
    if (!host) {
      return openThumbnail(fullSrc, anchorRef.current)
    }

    const opener = thumbnailRef.current
    const chat = opener?.closest('[data-slot="thread"]') ?? null

    openTranscriptLightbox(fullSrc, owner, null, { alt, chat, filePath, host, opener })
  }

  return (
    <>
      <span
        className={cn('group/image relative inline-block max-w-full align-top', containerClassName)}
        data-slot={slot ?? 'aui_zoomable-image'}
        ref={anchorRef}
        {...(src ? { [LIGHTBOX_OWNER_ATTR]: owner, [LIGHTBOX_SRC_ATTR]: fullSrc } : {})}
      >
        <button
          aria-label={canOpen ? copy.openImage : undefined}
          className={cn(
            'block max-w-full focus-visible:outline-2 focus-visible:outline-ring focus-visible:-outline-offset-2',
            buttonClassName
          )}
          disabled={!canOpen}
          onClick={() => canOpen && openImage()}
          ref={thumbnailRef}
          type="button"
        >
          <img alt={alt ?? ''} className={className} src={src} {...props} />
        </button>
        {src && (
          <ImageActionButton className="group-hover/image:opacity-100" copy={copy} onClick={download} saving={saving} />
        )}
        {src && filePath && <ShowImageInFolder className="group-hover/image:opacity-100" path={filePath} />}
      </span>
      {src && !host && (
        // A viewer failure must not escape to the markdown boundary, which
        // would swap the whole message for the plain-text fallback and drop
        // every image in it. Close the lightbox and let the message stand.
        <ErrorBoundary
          fallback={({ reset }) => (
            <LightboxErrorRecovery close={closeLightbox} open={lightboxOpen} reset={reset} />
          )}
          label="image-lightbox"
        >
          <ImageLightbox
            alt={alt}
            copy={copy}
            filePath={filePath}
            gallery={gallery}
            onClick={download}
            onOpenChange={open => (open ? openImage() : closeTranscriptLightbox(fullSrc, owner))}
            open={lightboxOpen}
            // Closing returns to this image's own thumbnail, also when the
            // viewer was opened on another one and stepped here. A step away
            // hands the open viewer to the next image, which keeps focus.
            returnFocus={() => ($transcriptLightbox.get() === null ? thumbnailRef.current : null)}
            saving={saving}
            src={fullSrc}
          />
        </ErrorBoundary>
      )}
    </>
  )
}

/**
 * Clears the latched boundary error once the failed lightbox has closed.
 * Two-phase so a viewer that throws even while closed stays latched instead
 * of resetting into the same throw forever: close first, reset only after
 * the open flag has actually flipped to false.
 */
function LightboxErrorRecovery({
  close,
  open,
  reset
}: {
  close: () => void
  open: boolean
  reset: () => void
}) {
  // A local two-phase latch for this recovery pass, not a mirrored value.
  const closedAfterOpen = useRef(false)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref
  useEffect(() => {
    if (open && !closedAfterOpen.current) {
      closedAfterOpen.current = true
      close()
    } else if (!open && closedAfterOpen.current) {
      closedAfterOpen.current = false
      reset()
    }
  }, [close, open, reset])

  return null
}

export function ImageLightbox({
  alt,
  copy,
  filePath,
  gallery,
  onClick,
  onOpenChange,
  open,
  returnFocus,
  saving,
  src
}: {
  alt?: string
  copy: ImageActionCopy
  /** The image's file, for "Show in Explorer". */
  filePath?: string
  /** Step to the previous/next image with ←/→, the toolbar arrows or a sideways swipe. */
  gallery?: LightboxGallery
  onClick: () => void
  onOpenChange: (open: boolean) => void
  open: boolean
  /** Where focus goes on close (null: leave it to the viewer that replaced this one); defaults to the opener. */
  returnFocus?: () => HTMLElement | null
  saving: boolean
  src: string
}) {
  const openerRef = useRef<HTMLElement | null>(null)
  const hasGallery = Boolean(gallery && (gallery.previous || gallery.next))

  const step = (target: null | string | undefined) => {
    if (target && gallery) {
      gallery.onStep(target)
    }
  }

  // Shared pan/zoom mechanics (wheel zoom, drag pan, pinch, swipe) come from
  // useZoomPan — the same hook the diagram/artifact viewer uses. The stage is
  // the image's untransformed box, so wheel and pinch measure from the fixed
  // layout centre instead of the moving, scaled image (which drifted every
  // zoom). `moved` lets a clean click close while pans/pinches leave it open.
  const { moved, panning, ref, reset, scale, stageProps, style, zoomIn, zoomOut } = useZoomPan<HTMLDivElement>({
    enabled: open,
    onSwipe: direction => step(direction > 0 ? gallery?.next : gallery?.previous)
  })

  // Reset zoom whenever the lightbox opens.
  useEffect(() => {
    if (open) {
      reset()
    }
  }, [open, reset])

  // A clean click anywhere on the stage closes: on the image, or on the empty
  // part of its box a zoomed-out image no longer covers.
  const onStageClick = () => {
    if (!moved) {
      onOpenChange(false)
    }
  }

  const cursor = scale > 1 ? (panning ? 'grabbing' : 'grab') : 'zoom-out'

  return (
    <Dialog onOpenChange={onOpenChange} open={open}>
      <DialogContent
        bodyClassName="flex flex-col items-center gap-4 overflow-visible p-0"
        className="w-auto max-h-[calc(100vh-4rem)] max-w-[calc(100vw-2rem)] border-0 bg-transparent! shadow-none! sm:max-h-[calc(100vh-8rem)] sm:max-w-[calc(100vw-12rem)]"
        // The media-lightbox shell variant. styles.css paints every
        // [data-slot='dialog-content'] with the themed elevated background +
        // --shadow-md — fine for opaque dialogs, but this shell is meant to be
        // an invisible frame around the image: when a zoomed/panned image moves
        // inside it, that paint shows as a stray box of shell area the image
        // no longer covers. tailwind-merge cannot drop the base `shadow-nous`
        // (unknown class group, so it survives next to `shadow-none`), and the
        // attribute selector out-specifies the plain utilities — hence the
        // important utilities and the data-variant opt-out in styles.css.
        data-variant="media-lightbox"
        // These viewers open through state rather than DialogTrigger. Preserve
        // the real opener instead of letting Radix's missing trigger lose focus.
        onCloseAutoFocus={event => {
          event.preventDefault()
          const opener = returnFocus ? returnFocus() : openerRef.current

          if (opener?.isConnected) {
            opener.focus({ preventScroll: true })
          }
        }}
        onKeyDown={event => {
          if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') {
            return
          }

          // The viewer is modal and owns the sideways arrows, used or not (a
          // gallery's end, a lone image): React bubbles portal events to the
          // thumbnail's ancestors, and the plugin catalog dialog pages on them.
          event.stopPropagation()

          if (hasGallery) {
            event.preventDefault()
            step(event.key === 'ArrowLeft' ? gallery?.previous : gallery?.next)
          }
        }}
        onOpenAutoFocus={() => {
          const opener = globalThis.document.activeElement
          openerRef.current = opener instanceof HTMLElement ? opener : null
        }}
        overlayClassName="media-lightbox-overlay bg-black/60"
        showCloseButton={false}
      >
        <div
          className="group/lightbox relative inline-block"
          onClick={onStageClick}
          ref={ref}
          style={{ cursor, touchAction: 'none' }}
          {...stageProps}
        >
          <img
            alt={alt ?? ''}
            className={cn(
              'block max-h-[calc(100vh-9rem)] max-w-[calc(100vw-2rem)] select-none rounded-lg object-contain shadow-2xl sm:max-h-[calc(100vh-14rem)] sm:max-w-[calc(100vw-12rem)]',
              panning && 'cursor-grabbing'
            )}
            src={src}
            style={style}
          />
          {/* A box carrying the image's own transform, so the Save button rides
              the visible image's top-right corner at any zoom or pan; the
              button undoes the scale to keep its size. */}
          <div className="pointer-events-none absolute inset-0" style={style}>
            <ImageActionButton
              className="pointer-events-auto origin-top-right group-hover/lightbox:opacity-100"
              copy={copy}
              onClick={onClick}
              saving={saving}
              style={{ transform: `scale(${1 / scale})` }}
            />
          </div>
        </div>
        {/* Rendered in normal flow below the stage (HADESK-482) rather than `fixed` inside the
            transformed DialogContent, so small images at 100% zoom are never covered by controls. */}
        <div
          className="relative z-50 flex items-center gap-1 rounded-full border border-border/70 bg-background/85 p-1 shadow-lg backdrop-blur"
          data-slot="media-lightbox-toolbar"
          onClick={event => event.stopPropagation()}
          onPointerDown={event => event.stopPropagation()}
        >
          {hasGallery && (
            <ToolbarButton
              disabled={!gallery?.previous}
              label={copy.previousImage}
              onClick={() => step(gallery?.previous)}
            >
              <ChevronLeft className="size-4" />
            </ToolbarButton>
          )}
          <ToolbarButton disabled={scale <= 0.25} label={copy.zoomOut} onClick={() => zoomOut()}>
            <ZoomOut className="size-4" />
          </ToolbarButton>
          <button
            aria-label={copy.resetZoom}
            className="min-w-14 rounded-full px-2 text-center text-xs font-medium tabular-nums text-muted-foreground transition-colors hover:bg-accent hover:text-foreground"
            onClick={() => reset()}
            type="button"
          >
            {Math.round(scale * 100)}%
          </button>
          <ToolbarButton disabled={scale >= 8} label={copy.zoomIn} onClick={() => zoomIn()}>
            <ZoomIn className="size-4" />
          </ToolbarButton>
          {filePath && <ShowInFolder className="size-8 rounded-full hover:bg-accent" path={filePath} />}
          {hasGallery && (
            <ToolbarButton disabled={!gallery?.next} label={copy.nextImage} onClick={() => step(gallery?.next)}>
              <ChevronRight className="size-4" />
            </ToolbarButton>
          )}
        </div>
      </DialogContent>
    </Dialog>
  )
}

function ToolbarButton({
  children,
  disabled,
  label,
  onClick
}: {
  children: ReactNode
  disabled: boolean
  label?: string
  onClick: () => void
}) {
  return (
    <button
      aria-label={label}
      className="grid size-8 place-items-center rounded-full text-muted-foreground transition-colors hover:bg-accent hover:text-foreground disabled:opacity-50"
      disabled={disabled}
      onClick={onClick}
      type="button"
    >
      {children}
    </button>
  )
}

/** The folder button beside an image's Save button, shown on hover like it. */
export function ShowImageInFolder({ className, path }: { className?: string; path: string }) {
  return (
    <ShowInFolder
      className={cn(
        'pointer-events-auto absolute right-12 top-2 size-8 rounded-full border border-border/70 bg-background/80 opacity-0 shadow-sm backdrop-blur transition-opacity hover:bg-accent focus-visible:opacity-100',
        className
      )}
      path={path}
    />
  )
}

export function ImageActionButton({
  className,
  copy,
  onClick,
  saving,
  style
}: {
  className?: string
  copy: ImageActionCopy
  onClick: () => void
  saving: boolean
  style?: CSSProperties
}) {
  return (
    <button
      aria-label={saving ? copy.savingImage : copy.downloadImage}
      className={cn(
        'pointer-events-auto absolute right-2 top-2 grid size-8 place-items-center rounded-full border border-border/70 bg-background/80 text-muted-foreground opacity-0 shadow-sm backdrop-blur transition-opacity hover:bg-accent hover:text-foreground focus-visible:opacity-100 disabled:opacity-50',
        className
      )}
      disabled={saving}
      onClick={event => {
        event.stopPropagation()
        void onClick()
      }}
      // The stage pans on pointerdown; pressing Save must not start a pan.
      onPointerDown={event => event.stopPropagation()}
      style={style}
      type="button"
    >
      <Download className={cn('size-4', saving && 'animate-pulse')} />
    </button>
  )
}
