/**
 * Prompt history suggestions in the composer — ON, with a switch to stop them.
 *
 * The suggestions come from every chat of the profile: the prompt history the
 * CLI, the TUI and Desktop share. Any earlier prompt can therefore appear on
 * screen beside the caret, in whichever chat is open, which is not wanted on a
 * shared, projected or recorded screen.
 *
 * Off is the whole feature: nothing is painted or taken, the shared history is
 * not read, and prompts sent from this app are not added to it.
 *
 * A machine-level preference (`lib/ui-preferences/keys.ts`): turned off once,
 * it is off in the native app and in every browser on this machine's Webapp.
 */

import { Codecs, persistentAtom } from '@/lib/persisted'

export const COMPOSER_HISTORY_SUGGESTIONS_KEY = 'hermes.desktop.composerHistorySuggestions.v1'

export const $composerHistorySuggestions = persistentAtom(COMPOSER_HISTORY_SUGGESTIONS_KEY, true, Codecs.bool)

export function setComposerHistorySuggestions(enabled: boolean): void {
  $composerHistorySuggestions.set(enabled)
}
