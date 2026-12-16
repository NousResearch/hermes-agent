'use client'

import { useStore } from '@nanostores/react'
import { type ComponentProps, type CSSProperties, type ReactNode, useEffect, useRef, useState } from 'react'

import { Dialog, DialogContent } from '@/components/ui/dialog'
import { useZoomPan } from '@/components/ui/use-zoom-pan'
import { useImageDownload } from '@/hooks/use-image-download'
import { useI18n } from '@/i18n'
import { ChevronLeft, ChevronRight, Download, Pin, ZoomIn, ZoomOut } from '@/lib/icons'
import type { ImagePinSourceRef } from '@/lib/image-pins/adapter'
import {
  LIGHTBOX_SRC_ATTR,
  lightboxNeighbors,
  type LightboxNeighbors,
  NO_LIGHTBOX_NEIGHBORS,
  revealLightboxThumbnail
} from '@/lib/lightbox-gallery'
import { cn } from '@/lib/utils'
import { $transcriptLightbox, closeTranscriptLightbox, openTranscriptLightbox } from '@/store/transcript-lightbox'

import { ImagePinMarkers, ImagePinPanel, useImagePinEditor } from './image-pin-editor'
import {
  ImageEditToolSwitch,
  ImageRemovalBrushOverlay,
  ImageRemovalPanel,
  useImageRemovalBrush
} from './image-removal-brush'

export interface ZoomableImageProps extends ComponentProps<'img'> {
  /** Classes for the click target around the image, e.g. a definite height inside a reserved frame. */
  buttonClassName?: string
  containerClassName?: string
  slot?: string
  /** Full-resolution source for the lightbox and download. When set, the inline
   * `<img>` keeps its bounded `src` (avoiding heavy inline paints) while the
   * zoom view and Save action use the original — so a click-to-zoom shows real
   * detail instead of an upscaled thumbnail. Defaults to `src`. */
  zoomSrc?: string
  /** The file this image was read from and its chat, for pinned corrections (WORK-030). */
  pinSource?: ImagePinSourceRef | null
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

export function ZoomableImage({
  buttonClassName,
  className,
  containerClassName,
  src,
  zoomSrc,
  alt,
  pinSource,
  slot,
  ...props
}: ZoomableImageProps) {
  const { t } = useI18n()
  const copy = t.desktop
  // The lightbox and Save action prefer the full-resolution source; the inline
  // thumbnail (`src`) stays the cheap paint.
  const fullSrc = zoomSrc || src || ''
  const { download, saving } = useImageDownload(fullSrc)
  // The open flag lives in a store keyed by source identity, not local state:
  // transcript rows (and the markdown leaves inside them) remount routinely
  // while a turn streams — the render-budget slice can drop the row, and the
  // streaming re-parse re-mounts AST leaves — which used to close a
  // user-opened lightbox with no gesture (#123018). A remounted row reads the
  // same store and re-presents its own open dialog.
  const openSrc = useStore($transcriptLightbox)
  const lightboxOpen = openSrc !== null && openSrc === fullSrc
  const canOpen = Boolean(src)
  const anchorRef = useRef<HTMLSpanElement>(null)
  const thumbnailRef = useRef<HTMLButtonElement>(null)
  // Neighbours are read from the DOM when this image's lightbox opens: an
  // image inside a gallery container (a plugin's screenshots) steps through
  // its siblings; any other image has none.
  const [neighbors, setNeighbors] = useState<LightboxNeighbors>(NO_LIGHTBOX_NEIGHBORS)

  useEffect(() => {
    setNeighbors(lightboxOpen ? lightboxNeighbors(anchorRef.current, fullSrc) : NO_LIGHTBOX_NEIGHBORS)
  }, [lightboxOpen, fullSrc])

  const gallery: LightboxGallery = {
    ...neighbors,
    onStep: target => {
      revealLightboxThumbnail(anchorRef.current, target)
      openTranscriptLightbox(target)
    }
  }

  return (
    <>
      <span
        className={cn('group/image relative inline-block max-w-full align-top', containerClassName)}
        data-slot={slot ?? 'aui_zoomable-image'}
        ref={anchorRef}
        {...(src ? { [LIGHTBOX_SRC_ATTR]: fullSrc } : {})}
      >
        <button
          aria-label={canOpen ? copy.openImage : undefined}
          className={cn(
            'block max-w-full focus-visible:outline-2 focus-visible:outline-ring focus-visible:-outline-offset-2',
            buttonClassName
          )}
          disabled={!canOpen}
          onClick={() => canOpen && openTranscriptLightbox(fullSrc)}
          ref={thumbnailRef}
          type="button"
        >
          <img alt={alt ?? ''} className={className} src={src} {...props} />
        </button>
        {src && (
          <ImageActionButton className="group-hover/image:opacity-100" copy={copy} onClick={download} saving={saving} />
        )}
      </span>
      {src && (
        <ImageLightbox
          alt={alt}
          copy={copy}
          gallery={gallery}
          onClick={download}
          onOpenChange={open => (open ? openTranscriptLightbox(fullSrc) : closeTranscriptLightbox(fullSrc))}
          open={lightboxOpen}
          pinEditing
          pinSource={pinSource}
          // Closing returns to this image's own thumbnail, also when the
          // viewer was opened on another one and stepped here. A step away
          // hands the open viewer to the next image, which keeps focus.
          returnFocus={() => ($transcriptLightbox.get() === null ? thumbnailRef.current : null)}
          saving={saving}
          src={fullSrc}
        />
      )}
    </>
  )
}

function lightboxLayout(editing: boolean, panning: boolean, scale: number) {
  return {
    body: editing
      ? 'grid h-[calc(100dvh-3rem)] grid-rows-[minmax(0,1fr)_auto_auto] items-center justify-items-center gap-2 overflow-hidden p-0 lg:grid-cols-[minmax(0,1fr)_22rem] lg:grid-rows-[minmax(0,1fr)_auto] lg:gap-4'
      : 'flex flex-col items-center gap-4 overflow-visible p-0',
    shell: cn(
      'border-0 bg-transparent! shadow-none!',
      editing
        ? 'w-[calc(100vw-2rem)] max-h-[calc(100dvh-3rem)] max-w-none'
        : 'w-auto max-h-[calc(100vh-4rem)] max-w-[calc(100vw-2rem)] sm:max-h-[calc(100vh-8rem)] sm:max-w-[calc(100vw-12rem)]'
    ),
    stage: editing
      ? 'grid size-full min-h-0 min-w-0 place-items-center overflow-hidden [container-type:size]'
      : 'contents',
    cursor: panning ? 'grabbing' : editing ? 'crosshair' : scale > 1 ? 'grab' : 'zoom-out'
  }
}

// After an owner re-read, Save must use the displayed bytes, not the cached transcript image.
function useDisplayedImageDownload(src: string, displaySrc: string, download: () => void, saving: boolean) {
  const reread = displaySrc !== src
  const current = useImageDownload(reread ? displaySrc : undefined)
  return reread ? current : { download, saving }
}

export function ImageLightbox({
  alt,
  copy,
  gallery,
  onClick,
  onOpenChange,
  open,
  pinEditing = false,
  pinSource,
  returnFocus,
  saving,
  src
}: {
  alt?: string
  copy: ImageActionCopy
  /** Step to the previous/next image with ←/→, the toolbar arrows or a sideways swipe. */
  gallery?: LightboxGallery
  onClick: () => void
  onOpenChange: (open: boolean) => void
  open: boolean
  /** Offer the explicit "Mark corrections" mode (pins bound to the image bytes). Off for viewers of user-picked files. */
  pinEditing?: boolean
  /** The file the image came from and its chat; pinned edits are routed to that chat's owner. */
  pinSource?: ImagePinSourceRef | null
  /** Where focus goes on close (null: leave it to the viewer that replaced this one); defaults to the opener. */
  returnFocus?: () => HTMLElement | null
  saving: boolean
  src: string
}) {
  const { t } = useI18n()
  const openerRef = useRef<HTMLElement | null>(null)
  const imgRef = useRef<HTMLImageElement | null>(null)
  // Marking mode is entered explicitly from the toolbar and never survives a close.
  const [marking, setMarking] = useState(false)
  const editing = pinEditing && open && marking
  const pins = useImagePinEditor({ editing, pinSource, src })
  // Offered only when the image's backend declared `removal_mask`; never a fallback edit.
  const brush = useImageRemovalBrush({
    adapter: pins.adapter,
    capability: pins.capability,
    draftKey: pins.draftKey,
    editing,
    imgRef,
    ownerIsCurrent: pins.ownerIsCurrent,
    src
  })
  const { download: save, saving: busy } = useDisplayedImageDownload(src, brush.displaySrc, onClick, saving)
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
    // A swipe while marking would leave the image under the pins.
    onSwipe: direction => !editing && step(direction > 0 ? gallery?.next : gallery?.previous)
  })

  // Reset zoom whenever the lightbox opens.
  useEffect(() => {
    if (open) {
      reset()
    } else {
      setMarking(false)
    }
  }, [open, reset])

  // A clean click anywhere on the stage closes: on the image, or on the empty
  // part of its box a zoomed-out image no longer covers.
  // While marking, a clean click places a pin at that spot instead.
  const onStageClick = (event: { clientX: number; clientY: number }) => {
    if (moved) {
      return
    }

    if (editing) {
      if (!brush.active) {
        pins.place(event.clientX, event.clientY, imgRef.current)
      }

      return
    }

    onOpenChange(false)
  }

  const layout = lightboxLayout(editing, panning, scale)

  return (
    <Dialog onOpenChange={onOpenChange} open={open}>
      <DialogContent
        bodyClassName={layout.body}
        className={layout.shell}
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

          if (hasGallery && !editing) {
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
        <div className={layout.stage}>
          <div
            className="group/lightbox relative inline-block"
            onClick={onStageClick}
            ref={ref}
            style={{ cursor: layout.cursor, touchAction: 'none' }}
            {...stageProps}
          >
            <img
              alt={alt ?? ''}
              className={cn(
                'block max-h-[calc(100vh-9rem)] max-w-[calc(100vw-2rem)] select-none rounded-lg object-contain shadow-2xl sm:max-h-[calc(100vh-14rem)] sm:max-w-[calc(100vw-12rem)]',
                editing && 'max-h-[100cqh] max-w-[100cqw] sm:max-h-[100cqh] sm:max-w-[100cqw]',
                panning && 'cursor-grabbing'
              )}
              onError={brush.onImageSettled}
              onLoad={() => {
                brush.onImageSettled()
                pins.rehash()
              }}
              ref={imgRef}
              // After a `source_changed` refusal, the owner's re-read file replaces a stale cached source.
              src={brush.displaySrc}
              style={style}
            />
            {/* A box carrying the image's own transform, so the Save button rides
              the visible image's top-right corner at any zoom or pan; the
              button undoes the scale to keep its size. */}
            <div className="pointer-events-none absolute inset-0" style={style}>
              <ImageActionButton
                className="pointer-events-auto origin-top-right group-hover/lightbox:opacity-100"
                copy={copy}
                onClick={save}
                saving={busy}
                style={{ transform: `scale(${1 / scale})` }}
              />
              {editing &&
                (brush.active ? (
                  <ImageRemovalBrushOverlay brush={brush} />
                ) : (
                  <ImagePinMarkers editor={pins} scale={scale} />
                ))}
            </div>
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
              disabled={!gallery?.previous || editing}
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
          {pinEditing && (
            <button
              aria-label={marking ? t.imagePins.stopMarking : t.imagePins.markCorrections}
              aria-pressed={marking}
              className={cn(
                'grid size-8 place-items-center rounded-full text-muted-foreground transition-colors hover:bg-accent hover:text-foreground',
                marking && 'bg-accent text-foreground'
              )}
              onClick={() => setMarking(value => !value)}
              type="button"
            >
              <Pin className="size-4" />
            </button>
          )}
          {hasGallery && (
            <ToolbarButton
              disabled={!gallery?.next || editing}
              label={copy.nextImage}
              onClick={() => step(gallery?.next)}
            >
              <ChevronRight className="size-4" />
            </ToolbarButton>
          )}
        </div>
        {editing && (
          <ImagePinPanel
            editor={pins}
            override={
              brush.active ? (
                <ImageRemovalPanel adapter={pins.adapter} brush={brush} onRecheck={pins.recheck} />
              ) : undefined
            }
            tools={<ImageEditToolSwitch brush={brush} />}
          />
        )}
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
        'absolute right-2 top-2 grid size-8 place-items-center rounded-full border border-border/70 bg-background/80 text-muted-foreground opacity-0 shadow-sm backdrop-blur transition-opacity hover:bg-accent hover:text-foreground focus-visible:opacity-100 disabled:opacity-50',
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
