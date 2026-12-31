/** Every `ZoomableImage` stamps the source it opens and the instance that owns it. */
export const LIGHTBOX_SRC_ATTR = 'data-lightbox-src'
export const LIGHTBOX_OWNER_ATTR = 'data-lightbox-owner'
/** The image's file as the transcript names it, for "Show in Explorer" in a viewer the thumbnail does not draw. */
export const LIGHTBOX_FILE_ATTR = 'data-lightbox-file'

/** Marks a container whose images form one lightbox gallery (a plugin's screenshots). */
export const LIGHTBOX_GALLERY_ATTR = 'data-lightbox-gallery'

export interface LightboxNeighbors {
  next: string | null
  previous: string | null
}

export const NO_LIGHTBOX_NEIGHBORS: LightboxNeighbors = { next: null, previous: null }

/**
 * The container whose copies of one source share a position number: the
 * owning message when there is one, else its pane. Counting across the whole
 * document made a copy in another pane shift this one's index when that pane
 * was trimmed, so a streaming remount could no longer recognise its own
 * viewer.
 */
function lightboxCopyScope(anchor: HTMLElement): Element {
  const message = anchor.closest<HTMLElement>('[data-message-id]')

  if (message?.dataset.messageId) {
    return message
  }

  return anchor.closest<HTMLElement>('[data-chat-surface]') ?? anchor.ownerDocument.body
}

/**
 * A stable name for one thumbnail, so its own instance can be recognised
 * after a transcript remount. The source alone cannot do that: the same
 * picture can legitimately be shown in two panes, or in two messages, and a
 * store keyed by source opened a viewer at every copy (#175935). The pane, the
 * owning message and the copy's position among that source inside it survive
 * React replacing the DOM nodes while a turn streams; a newly mounted copy
 * refreshes the position if it shifted the still-mounted owner.
 */
export function lightboxOccurrence(anchor: HTMLElement, src: string): string | null {
  const surface = anchor.closest<HTMLElement>('[data-chat-surface]')?.dataset.composerSurfaceId ?? ''
  const scope = lightboxCopyScope(anchor)
  // Two messages each restart at position 0, so the message id is part of the
  // name: without it the second message's copy would masquerade as the first.
  const messageId = scope.getAttribute('data-message-id') ?? ''
  const copies = [...scope.querySelectorAll(`[${LIGHTBOX_SRC_ATTR}]`)].filter(
    thumb => thumb.getAttribute(LIGHTBOX_SRC_ATTR) === src
  )
  const position = copies.indexOf(anchor)

  return position < 0 ? null : JSON.stringify([surface, messageId, position])
}

/** The gallery container `anchor` (an image's thumbnail) sits in; a chat is its own gallery. */
export const lightboxGallery = (anchor: Element | null): Element | null =>
  anchor?.closest(`[${LIGHTBOX_GALLERY_ATTR}]`) ?? null

function galleryThumbnails(gallery: Element | null): HTMLElement[] {
  return [...(gallery?.querySelectorAll<HTMLElement>(`[${LIGHTBOX_SRC_ATTR}]`) ?? [])]
}

/**
 * The lightbox sources before and after `currentSrc` among the images in
 * `gallery`, in reading order. The DOM is the list, so there is no second copy
 * to keep in sync. An image outside any gallery has no neighbours; a source
 * shown twice counts once, so stepping never bounces between two copies of one
 * image.
 */
export function lightboxNeighbors(gallery: Element | null, currentSrc: string): LightboxNeighbors {
  const sources = [...new Set(galleryThumbnails(gallery).map(el => el.getAttribute(LIGHTBOX_SRC_ATTR) ?? ''))].filter(
    Boolean
  )

  const index = sources.indexOf(currentSrc)

  if (index === -1) {
    return NO_LIGHTBOX_NEIGHBORS
  }

  return { next: sources[index + 1] ?? null, previous: sources[index - 1] ?? null }
}

/** The button of the thumbnail showing `src` inside `scope`, if one is mounted. */
export function lightboxThumbnailButton(scope: Element | null, src: string): HTMLElement | null {
  return galleryThumbnails(scope).find(el => el.getAttribute(LIGHTBOX_SRC_ATTR) === src)?.querySelector('button') ?? null
}

/** Scroll the thumbnail for `src` into view, so closing the lightbox lands where the user stepped to. */
export function revealLightboxThumbnail(gallery: Element | null, src: string): HTMLElement | undefined {
  const thumb = galleryThumbnails(gallery).find(el => el.getAttribute(LIGHTBOX_SRC_ATTR) === src)

  if (typeof thumb?.scrollIntoView === 'function') {
    thumb.scrollIntoView({ block: 'nearest', inline: 'nearest' })
  }

  return thumb
}
