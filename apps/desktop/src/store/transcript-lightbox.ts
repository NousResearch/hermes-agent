import { atom } from 'nanostores'

import { LIGHTBOX_OWNER_ATTR, LIGHTBOX_SRC_ATTR, lightboxOccurrence } from '@/lib/lightbox-gallery'
import { $activeSessionId } from '@/store/session'

/** An image shown by its chat's `TranscriptLightboxHost` instead of by its own thumbnail. */
export interface HostedLightboxImage {
  alt?: string
  /** The chat's element, to find the thumbnail again when its row has remounted. */
  chat: Element | null
  filePath?: string
  /** The host that shows it: every mounted chat has one. */
  host: string
  opener: HTMLElement | null
}

export interface TranscriptLightbox {
  /** The full-resolution source the viewer shows. */
  src: string
  /** The instance that opened (or inherited) the viewer; only it renders one. */
  owner: string
  /** Where that instance sits among the copies of its source, so a remount can recognize it. */
  occurrence: string | null
  /** Set inside a chat: the chat draws the viewer, and no thumbnail does. */
  hosted?: HostedLightboxImage
}

/**
 * The transcript lightbox's open thumbnail, hoisted out of `ZoomableImage`.
 *
 * Two problems meet here. Transcript rows and markdown re-render/remount while
 * a turn streams, so the dialog's open flag cannot be component-local state
 * (#123018). But keying it by source alone made every copy of the same picture
 * draw a viewer (#175935). The entry therefore names the clicked instance and
 * its stable transcript occurrence: exactly that copy presents the dialog, and
 * when a remount replaces its nodes, the copy that inherits the occurrence
 * takes over. A thumbnail can also unmount for good: the tool drawer retracts
 * when the agent moves on (#177595). Inside a chat the entry therefore carries
 * what the viewer needs (`hosted`), and the chat shows it. One preview at a
 * time, process-memory only, cleared by an explicit close (Escape, backdrop, or
 * click) — never by a remount — and on a session switch, so a new transcript
 * never inherits the previous preview.
 */
export const $transcriptLightbox = atom<TranscriptLightbox | null>(null)

// A stale open entry must not follow the user into another chat: the same
// media path can legitimately appear in two sessions, and a lightbox opening
// with no gesture there would be the bug again, inverted. A hosted one is closed by its chat, which
// can tell a switch from a reconnect (that only changes the runtime id).
$activeSessionId.subscribe(() => {
  if (!$transcriptLightbox.get()?.hosted) {
    resetTranscriptLightbox()
  }
})

export function openTranscriptLightbox(
  src: string,
  owner: string,
  occurrence: string | null,
  hosted?: HostedLightboxImage
): void {
  if (src && owner) {
    $transcriptLightbox.set({ src, owner, occurrence, hosted })
  }
}

/** Identity-guarded: only the row owning the currently-open viewer clears it. */
export function closeTranscriptLightbox(src: string, owner: string): void {
  const open = $transcriptLightbox.get()

  if (open?.src === src && open.owner === owner) {
    $transcriptLightbox.set(null)
  }
}

/** The chat behind `host` closed, switched sessions, or its viewer was dismissed. */
export function closeHostedLightbox(host: string): void {
  if ($transcriptLightbox.get()?.hosted?.host === host) {
    $transcriptLightbox.set(null)
  }
}

/**
 * Hand an open viewer to a freshly mounted copy of its thumbnail. A remount
 * gives the original instance a new id, but not a new occurrence; if the owner
 * element is still in the document the old instance simply stays authoritative,
 * with its occurrence refreshed in case a same-source copy moved it.
 */
export function adoptTranscriptLightbox(src: string, owner: string, anchor: HTMLElement): void {
  const open = $transcriptLightbox.get()

  if (!open || open.hosted || open.src !== src || open.owner === owner) {
    return
  }

  const previous = [...anchor.ownerDocument.querySelectorAll<HTMLElement>(`[${LIGHTBOX_OWNER_ATTR}]`)].find(
    element => element.getAttribute(LIGHTBOX_OWNER_ATTR) === open.owner
  )

  if (previous?.getAttribute(LIGHTBOX_SRC_ATTR) === src) {
    const occurrence = lightboxOccurrence(previous, src)

    if (occurrence !== open.occurrence) {
      $transcriptLightbox.set({ ...open, occurrence })
    }

    return
  }

  // The old instance is gone. Only the copy whose occurrence matches may
  // inherit the viewer, so a transcript full of copies cannot reopen all at once.
  if (lightboxOccurrence(anchor, src) === open.occurrence) {
    $transcriptLightbox.set({ ...open, owner })
  }
}

/** Mount/test isolation: drop any open entry without a gesture. */
export function resetTranscriptLightbox(): void {
  $transcriptLightbox.set(null)
}
