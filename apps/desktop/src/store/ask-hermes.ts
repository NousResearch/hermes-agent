import { atom } from 'nanostores'

import { $focusedAgentOwner, type FocusedAgentOwner } from './focused-agent'

/** A question handed to Hermes from a search box (⌘K, Settings), not yet sent. */
export interface HermesQuestion {
  /** The agent of the chat on screen when the row was chosen; null leaves it to the new chat. */
  owner: FocusedAgentOwner | null
  text: string
}

/** Questions waiting for the connection, in the order they were asked. In memory on purpose: one left
 *  over from an earlier run of the app must not be sent on its own later. */
export const $hermesQuestions = atom<readonly HermesQuestion[]>([])

/** Send `text` as the first message of a new chat (use-ask-hermes-run.ts). Call it only for a row the
 *  person chose: it costs a model call. */
export function askHermes(text: string, owner = $focusedAgentOwner.get()): void {
  const trimmed = text.trim()

  if (trimmed) {
    $hermesQuestions.set([...$hermesQuestions.get(), { owner, text: trimmed }])
  }
}
