import { Codecs, persistentAtom } from '@/lib/persisted'

/** Wrap long lines in every diff view. One preference for all of them, off until the user turns it on. */
export const $diffWrapLines = persistentAtom('hermes.desktop.diffWrapLines', false, Codecs.bool)

export function toggleDiffWrapLines(): void {
  $diffWrapLines.set(!$diffWrapLines.get())
}
