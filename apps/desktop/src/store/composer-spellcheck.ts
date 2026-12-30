/**
 * Whether the message box marks misspelled words.
 *
 * Off by default (#44415): prompts carry code, paths and commands, which a
 * spell checker underlines. On only marks words and feeds the right-click
 * suggestions; it never rewrites what the user typed.
 */

import { Codecs, persistentAtom } from '@/lib/persisted'

const KEY = 'hermes.desktop.composerSpellcheck.v1'

export const $composerSpellcheck = persistentAtom(KEY, false, Codecs.bool)

export function setComposerSpellcheck(enabled: boolean): void {
  $composerSpellcheck.set(enabled)
}
