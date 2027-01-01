import { Dialog as DialogPrimitive } from 'radix-ui'
import { type RefObject, useEffect, useRef } from 'react'

import { Button } from '@/components/ui/button'
import { PixelIcon } from '@/components/ui/pixel-icon'
import { keepOpenForToast } from '@/components/ui/toast-outside'
import { Tip } from '@/components/ui/tooltip'

import type { ArtifactRecord } from '../artifacts/artifact-utils'
import type { IndexedChat } from '../artifacts/item-index-snapshot'

import { chatOfItem } from './library-actions'
import { formatItemTime, ItemThumb, itemTypeTag, useItemImageSrc } from './library-collections'
import { useLibraryCopy } from './library-copy'
import { ImageCompare, useComparedImage } from './library-image-compare'
import { useImageZoom, ZoomBar } from './library-image-zoom'
import { useLibraryPreviewCopy } from './library-preview-copy'
import { BesideToggle, PreviewMeta, type PreviewSteps, StepButtons, stepKeys } from './library-preview-parts'

/** Neighbours either side of the open image in the filmstrip. */
const FILMSTRIP_REACH = 5

export interface ImageViewProps extends PreviewSteps {
  chats: Record<string, IndexedChat>
  onOpenChat: (item: ArtifactRecord) => void
  onDownload: (item: ArtifactRecord) => void
}

interface ImagePreviewProps extends ImageViewProps {
  /** The image button, which the full-window view gives focus back to. */
  enlargeRef: RefObject<HTMLButtonElement | null>
  backLabel: string
  onBack: () => void
  onEnlarge: () => void
}

/** 1170:8636 "Image preview": the image on the stage with zoom, its chat / created / path, the
 *  actions, and a filmstrip of its neighbours. Escape goes back to the list. */
export function ImagePreview(props: ImagePreviewProps) {
  const { backLabel, chats, enlargeRef, index, items, onBack, onDownload, onEnlarge, onIndex, onOpenChat } = props
  const copy = useLibraryCopy()
  const previewCopy = useLibraryPreviewCopy()
  const item = items[index]!
  const chat = chatOfItem(chats, item)
  const source = useItemImageSrc(item, chat, 'open')
  const zoom = useImageZoom()
  const { compared, start, steps: comparedSteps, stop, swap } = useComparedImage(props)
  const comparing = compared !== undefined
  // While two are compared, the steps and the filmstrip choose the second one.
  const steps = comparing ? comparedSteps : { index, items, onIndex }
  const titleRef = useRef<HTMLHeadingElement>(null)

  const { fit } = zoom
  const single = comparing ? null : item.id

  useEffect(fit, [fit, single])
  useEffect(() => titleRef.current?.focus({ preventScroll: true }), [])

  const first = Math.max(0, steps.index - FILMSTRIP_REACH)
  const strip = steps.items.slice(first, steps.index + FILMSTRIP_REACH + 1)

  return (
    <div
      className="library-preview"
      onKeyDown={event => {
        if (event.key === 'Escape' && !event.defaultPrevented) {
          event.preventDefault()
          ;(comparing ? stop : onBack)()
        } else {
          stepKeys(event, steps)
        }
      }}
      tabIndex={-1}
    >
      <div className="library-preview-head">
        <Button className="library-back" onClick={onBack} size="sm" variant="secondary">
          <PixelIcon name="chevron-left" />
          {backLabel}
        </Button>
        <div className="library-preview-title">
          <h1 className="library-preview-name" ref={titleRef} tabIndex={-1}>
            {item.label}
          </h1>
          <p>{copy.position(steps.index + 1, steps.items.length)}</p>
        </div>
        <div className="library-preview-steps">
          {comparing && (
            <Tip label={previewCopy.swapImages}>
              <Button aria-label={previewCopy.swapImages} onClick={swap} size="icon" variant="secondary">
                <PixelIcon name="arrows-horizontal" />
              </Button>
            </Tip>
          )}
          {items.length > 1 && (
            <Button aria-pressed={comparing} onClick={comparing ? stop : start} size="sm" variant="secondary">
              {comparing ? previewCopy.stopComparing : previewCopy.compare}
            </Button>
          )}
          {!comparing && <BesideToggle />}
          <StepButtons
            {...steps}
            next={copy.nextImage}
            previous={copy.previousImage}
          />
        </div>
      </div>

      {compared ? (
        <ImageCompare chats={chats} compared={compared} open={item} openSource={source} zoom={zoom} />
      ) : (
        <>
          <div className="library-preview-stage">
            {source.failed ? (
              <p className="library-preview-missing">{copy.imageUnavailable}</p>
            ) : (
              <button
                aria-label={copy.enlarge}
                className="library-preview-image"
                onClick={onEnlarge}
                ref={enlargeRef}
                type="button"
              >
                {source.src && <img alt={item.label} src={source.src} style={zoom.style} />}
              </button>
            )}
            <ZoomBar {...zoom} />
          </div>

          <PreviewMeta chat={chat} item={item} onDownload={onDownload} onOpenChat={onOpenChat} />
        </>
      )}

      <div aria-label={copy.thumbnails} className="library-filmstrip" role="group">
        {strip.map((entry, offset) => (
          <button
            aria-current={first + offset === steps.index ? 'true' : undefined}
            aria-label={entry.label}
            key={entry.id}
            onClick={() => steps.onIndex(first + offset)}
            type="button"
          >
            <ItemThumb chat={chatOfItem(chats, entry)} className="library-filmstrip-thumb" item={entry} />
          </button>
        ))}
      </div>
    </div>
  )
}

interface ImageLightboxProps extends ImageViewProps {
  onClose: () => void
  /** Where focus goes when it closes (the control that opened it). */
  returnFocus: RefObject<HTMLElement | null>
}

/** 1192:8764 "Image open": the image over the whole window with its name and source, Open chat,
 *  Download, previous / next and "1 of 161". A modal dialog: focus stays inside, Escape closes, and
 *  focus returns to what opened it. */
export function ImageLightbox(props: ImageLightboxProps) {
  const { chats, index, items, onClose, onDownload, onOpenChat, returnFocus } = props
  const copy = useLibraryCopy()
  const item = items[index]!
  const chat = chatOfItem(chats, item)
  const { failed, src } = useItemImageSrc(item, chat, 'open')

  return (
    <DialogPrimitive.Root onOpenChange={open => !open && onClose()} open>
      <DialogPrimitive.Portal>
        <DialogPrimitive.Overlay className="library-lightbox-scrim" />
        <DialogPrimitive.Content
          aria-describedby={undefined}
          className="library-lightbox"
          onCloseAutoFocus={event => {
            event.preventDefault()
            returnFocus.current?.focus()
          }}
          onInteractOutside={keepOpenForToast()}
          onKeyDown={event => stepKeys(event, props)}
          onOpenAutoFocus={event => {
            // The window itself takes focus, not its first button, so arrows step at once.
            event.preventDefault()
            ;(event.currentTarget as HTMLElement).focus()
          }}
          tabIndex={-1}
        >
          <div className="library-lightbox-head">
            <div className="library-lightbox-title">
              <DialogPrimitive.Title>{item.label}</DialogPrimitive.Title>
              <p>
                {copy.imageSource(
                  itemTypeTag(item).toUpperCase(),
                  chat?.title ?? item.sessionTitle,
                  formatItemTime(item.timestamp)
                )}
              </p>
            </div>
            <Button onClick={() => onDownload(item)} size="sm" variant="secondary">
              <PixelIcon name="download" />
              {copy.download}
            </Button>
            <Button onClick={() => onOpenChat(item)} size="sm">
              <PixelIcon name="message" />
              {copy.openChat}
            </Button>
            <DialogPrimitive.Close asChild>
              <Button aria-label={copy.close} size="icon" variant="ghost">
                <PixelIcon name="close" />
              </Button>
            </DialogPrimitive.Close>
          </div>
          <div className="library-lightbox-body">
            <span className="library-lightbox-step">
              <Button
                aria-label={copy.previousImage}
                disabled={index <= 0}
                onClick={() => props.onIndex(index - 1)}
                size="icon"
                variant="secondary"
              >
                <PixelIcon name="chevron-left" />
              </Button>
            </span>
            {failed ? (
              <p className="library-preview-missing">{copy.imageUnavailable}</p>
            ) : (
              src && <img alt={item.label} src={src} />
            )}
            <span className="library-lightbox-step">
              <Button
                aria-label={copy.nextImage}
                disabled={index >= items.length - 1}
                onClick={() => props.onIndex(index + 1)}
                size="icon"
                variant="secondary"
              >
                <PixelIcon name="chevron-right" />
              </Button>
            </span>
          </div>
          <p aria-live="polite" className="library-lightbox-position">
            {copy.position(index + 1, items.length)}
          </p>
        </DialogPrimitive.Content>
      </DialogPrimitive.Portal>
    </DialogPrimitive.Root>
  )
}
