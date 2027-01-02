import { Codecs, persistentAtom } from '@/lib/persisted'

/** Stop following a streaming reply once its first line reaches the top of the chat, so a long reply is
 *  read from its beginning. Off by default (the chat follows the newest text). A reading preference of
 *  this app, like the prompt pin: stored in this renderer, not per profile or machine. */
export const $keepReplyStart = persistentAtom('hermes.desktop.keepReplyStart', false, Codecs.bool)

export function setKeepReplyStart(keep: boolean): void {
  $keepReplyStart.set(keep)
}
