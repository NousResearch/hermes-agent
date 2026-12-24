import { atom } from 'nanostores'

import { LIGHTBOX_OWNER_ATTR, LIGHTBOX_SRC_ATTR, lightboxOccurrence } from '@/lib/lightbox-gallery'
import { $activeSessionId } from '@/store/session'

interface TranscriptLightbox {
  src: string
  owner: string
  occurrence: string | null
}

// The open thumbnail owns one dialog. Its transcript occurrence also lets the
// same thumbnail restore the dialog after virtualization or a markdown remount.
export const $transcriptLightbox = atom<TranscriptLightbox | null>(null)

$activeSessionId.subscribe(() => resetTranscriptLightbox())

export function openTranscriptLightbox(src: string, owner: string, occurrence: string | null): void {
  if (src) {
    $transcriptLightbox.set({ src, owner, occurrence })
  }
}

export function restoreTranscriptLightbox(src: string, owner: string, anchor: HTMLElement): void {
  const open = $transcriptLightbox.get()
  if (open?.src !== src || open.owner === owner || open.occurrence === null) {
    return
  }

  const previous = anchor.ownerDocument.querySelector<HTMLElement>(
    `[${LIGHTBOX_OWNER_ATTR}="${CSS.escape(open.owner)}"]`
  )
  if (previous?.getAttribute(LIGHTBOX_SRC_ATTR) === src) {
    // A newly loaded copy can shift the still-mounted owner's position.
    const occurrence = lightboxOccurrence(previous, src)
    if (occurrence !== open.occurrence) {
      $transcriptLightbox.set({ ...open, occurrence })
    }
    return
  }

  if (lightboxOccurrence(anchor, src) === open.occurrence) {
    $transcriptLightbox.set({ ...open, owner })
  }
}

export function closeTranscriptLightbox(src: string, owner: string): void {
  const open = $transcriptLightbox.get()
  if (open?.src === src && open.owner === owner) {
    $transcriptLightbox.set(null)
  }
}

export function resetTranscriptLightbox(): void {
  $transcriptLightbox.set(null)
}
