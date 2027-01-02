import { atom } from 'nanostores'

/** The agent a question goes to, and its machine (null: the window's own). */
export interface AskOwner {
  connectionId: null | string
  profile: string
  targetProfile?: string
}

/** A question handed to Hermes from a search box (⌘K, Settings), not yet sent. */
export interface HermesQuestion {
  /** The agent the row named when it was chosen. */
  owner: AskOwner
  text: string
  /** Leave the text unsent in the new chat's message box: the person reads it first. */
  unsent?: true
}

/** The one agent this app reaches, so anything that fails is its own. Null with several, while that is not known
 *  yet, and in a window without chats. Kept by app/contrib/error-toasts.tsx. */
export const $onlyAgent = atom<AskOwner | null>(null)

/** Questions waiting for the connection, in the order they were asked. In memory on purpose: one left
 *  over from an earlier run of the app must not be sent on its own later. */
export const $hermesQuestions = atom<readonly HermesQuestion[]>([])

/** Send `text` to `owner` as the first message of a new chat (use-ask-hermes-run.ts). Call it only for
 *  a row the person chose: it costs a model call. */
export function askHermes(text: string, owner: AskOwner): void {
  const trimmed = text.trim()

  if (trimmed) {
    $hermesQuestions.set([...$hermesQuestions.get(), { owner, text: trimmed }])
  }
}

/** Open a new chat with `owner` that holds `text` in its message box. Nothing is sent. */
export function draftForHermes(text: string, owner: AskOwner): void {
  $hermesQuestions.set([...$hermesQuestions.get(), { owner, text, unsent: true }])
}
