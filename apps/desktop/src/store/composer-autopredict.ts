/**
 * Whether the composer predicts what you are about to type.
 *
 * On by default: typing the start of a prompt sent before shows the rest as
 * dim ghost text (Tab / right arrow / End takes it), and an empty composer shows the
 * gateway's next-message suggestion as its placeholder. Off paints neither,
 * leaving those keys to the editor and skipping the history fetch, so the
 * composer stays quiet while the user types.
 */

import { Codecs, persistentAtom } from '@/lib/persisted'

const KEY = 'hermes.desktop.composerAutopredict.v1'

export const $composerAutopredict = persistentAtom(KEY, true, Codecs.bool)

export function setComposerAutopredict(enabled: boolean): void {
  $composerAutopredict.set(enabled)
}
