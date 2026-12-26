/** Attribute every `ZoomableImage` stamps with the source its lightbox opens. */
export const LIGHTBOX_SRC_ATTR = 'data-lightbox-src'
export const LIGHTBOX_OWNER_ATTR = 'data-lightbox-owner'
export const LIGHTBOX_ROW_ATTR = 'data-lightbox-row-key'

export function lightboxOccurrence(anchor: HTMLElement, src: string): string | null {
  const surfaceId = anchor.closest<HTMLElement>('[data-chat-surface]')?.dataset.composerSurfaceId
  const row = anchor.closest(`[${LIGHTBOX_ROW_ATTR}]`)
  const rowKey = row?.getAttribute(LIGHTBOX_ROW_ATTR)
  if (!surfaceId || !row || !rowKey) {
    return null
  }

  const copies = [...row.querySelectorAll(`[${LIGHTBOX_SRC_ATTR}]`)].filter(
    thumb => thumb.getAttribute(LIGHTBOX_SRC_ATTR) === src
  )
  const position = copies.indexOf(anchor)
  return position < 0 ? null : JSON.stringify([surfaceId, rowKey, position])
}

/** Marks a container whose images form one lightbox gallery (a plugin's screenshots). */
export const LIGHTBOX_GALLERY_ATTR = 'data-lightbox-gallery'

export interface LightboxNeighbors {
  next: string | null
  previous: string | null
}

export const NO_LIGHTBOX_NEIGHBORS: LightboxNeighbors = { next: null, previous: null }

function galleryThumbnails(anchor: Element | null): HTMLElement[] {
  const scope = anchor?.closest(`[${LIGHTBOX_GALLERY_ATTR}]`)

  return scope ? [...scope.querySelectorAll<HTMLElement>(`[${LIGHTBOX_SRC_ATTR}]`)] : []
}

/**
 * The lightbox sources before and after `currentSrc` among the images in the
 * same gallery container as `anchor` (the open image's thumbnail), in reading
 * order. The DOM is the list, so there is no second copy to keep in sync. An
 * image outside any gallery has no neighbours; a source shown twice counts
 * once, so stepping never bounces between two copies of one image.
 */
export function lightboxNeighbors(anchor: Element | null, currentSrc: string): LightboxNeighbors {
  const sources = [...new Set(galleryThumbnails(anchor).map(el => el.getAttribute(LIGHTBOX_SRC_ATTR) ?? ''))].filter(
    Boolean
  )

  const index = sources.indexOf(currentSrc)

  if (index === -1) {
    return NO_LIGHTBOX_NEIGHBORS
  }

  return { next: sources[index + 1] ?? null, previous: sources[index - 1] ?? null }
}

/** Scroll the thumbnail for `src` into view, so closing the lightbox lands where the user stepped to. */
export function revealLightboxThumbnail(anchor: Element | null, src: string): HTMLElement | undefined {
  const thumb = galleryThumbnails(anchor).find(el => el.getAttribute(LIGHTBOX_SRC_ATTR) === src)

  if (typeof thumb?.scrollIntoView === 'function') {
    thumb.scrollIntoView({ block: 'nearest', inline: 'nearest' })
  }
  return thumb
}
