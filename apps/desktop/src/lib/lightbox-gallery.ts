/** Attribute every `ZoomableImage` stamps with the source its lightbox opens. */
export const LIGHTBOX_SRC_ATTR = 'data-lightbox-src'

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

/** The button of the thumbnail showing `src` inside `scope`, if one is mounted. */
export function lightboxThumbnailButton(scope: Element | null, src: string): HTMLElement | null {
  const thumbs = [...(scope?.querySelectorAll<HTMLElement>(`[${LIGHTBOX_SRC_ATTR}]`) ?? [])]

  return thumbs.find(el => el.getAttribute(LIGHTBOX_SRC_ATTR) === src)?.querySelector('button') ?? null
}

/** Scroll the thumbnail for `src` into view, so closing the lightbox lands where the user stepped to. */
export function revealLightboxThumbnail(anchor: Element | null, src: string): void {
  const thumb = galleryThumbnails(anchor).find(el => el.getAttribute(LIGHTBOX_SRC_ATTR) === src)

  if (typeof thumb?.scrollIntoView === 'function') {
    thumb.scrollIntoView({ block: 'nearest', inline: 'nearest' })
  }
}
