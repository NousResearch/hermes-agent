import { map } from 'nanostores'

import { emptyImagePinSession, type ImagePinSession } from '@/lib/image-pins/pins'

/**
 * Pin sessions keyed by lightbox source. Kept outside the component for the
 * same reason the open flag is (`transcript-lightbox`): streaming turns remount
 * transcript rows, and a remount must not lose half-written corrections.
 */
export const $imagePinSessions = map<Record<string, ImagePinSession>>({})

export function imagePinSession(src: string): ImagePinSession {
  return $imagePinSessions.get()[src] ?? emptyImagePinSession()
}

export function updateImagePinSession(src: string, update: (session: ImagePinSession) => ImagePinSession): void {
  $imagePinSessions.setKey(src, update(imagePinSession(src)))
}

export function resetImagePinSessions(): void {
  $imagePinSessions.set({})
}
