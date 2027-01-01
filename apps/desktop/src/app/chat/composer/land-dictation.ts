import { type RefObject, useRef } from 'react'

import { draftKey, isFreshDraftScope, stashSessionDraft, takeSessionDraft } from '@/store/composer'

import type { QueueEditState } from './composer-utils'
import { requestComposerGetDraft, requestComposerSetDraft } from './focus'

/** The dictated words each chat's draft received since it was last cleared (a send clears it), and
 *  the take they came from: the only proof that words standing in a draft are that take's own. */
const landed = new Map<string, { take: object; text: string }[]>()

const noteLanded = (scope: null | string, text: string, take: object) => {
  const key = draftKey(scope)
  landed.set(key, [...(landed.get(key) ?? []), { take, text: text.trim() }])
}

export const forgetLandedWords = (scope: null | string) => void landed.delete(draftKey(scope))

/** Words another part of the app (a plugin, a card) put in the draft. */
export const noteInsertedWords = (scope: null | string, text: string) =>
  text.trim() ? noteLanded(scope, text, {}) : undefined

/** Whether `text` is, holds or is cut from words that were dictated into this draft or put there by
 *  another part of the app, so the person did not type it. */
export const holdsLandedWords = (scope: null | string, text: string): boolean =>
  (landed.get(draftKey(scope)) ?? []).some(entry => entry.text.includes(text) || text.includes(entry.text))

/** Where `take`'s earlier words stand in the draft, or -1 unless they are certainly its own: put
 *  there once, by this take alone, with nothing sent since, on lines of their own. */
function ownWordsAt(scope: null | string, draft: string, preview: string, take: object): number {
  const same = (landed.get(draftKey(scope)) ?? []).filter(entry => entry.text === preview)
  const at = `\n${draft}\n`.indexOf(`\n${preview}\n`)

  return same.length === 1 && same[0].take === take && draft.indexOf(preview) === draft.lastIndexOf(preview) ? at : -1
}

/**
 * Put dictated words in the draft of the chat they were spoken in, when that chat may have left the
 * screen meanwhile: through its composer when one shows it (never into a queued message being edited
 * there), else into its saved draft, which the composer loads when the chat is opened again. Added
 * after what the draft holds, or, with `preview`, in place of those earlier words of this take:
 * false when it is not certain that they still stand there.
 */
export async function landDictation(
  scope: null | string,
  words: string,
  take: object,
  preview = ''
): Promise<boolean> {
  const text = words.trim()

  if (!text) {
    return true
  }

  const placed = (draft: string): null | string => {
    if (!preview) {
      return draft.trim() ? `${draft.trimEnd()}\n${text}` : text
    }

    const at = ownWordsAt(scope, draft, preview, take)

    return at < 0 ? null : draft.slice(0, at) + text + draft.slice(at + preview.length)
  }

  const shown = scope ? await requestComposerGetDraft([scope], { held: true }) : null
  const saved = shown ? null : takeSessionDraft(scope)
  const next = placed(shown?.text ?? saved?.text ?? '')

  if (next === null) {
    return false
  }

  noteLanded(scope, text, take)

  if (scope && shown && (await requestComposerSetDraft([scope], next, { held: true }))) {
    return true
  }

  stashSessionDraft(scope, next, saved?.attachments ?? takeSessionDraft(scope).attachments)

  return true
}

/** How a take of the chat on screen reaches its composer: typed in, unless the user has begun
 *  editing another queued message since the take started; then the words wait in the chat's draft. */
export function useShownLanding({
  chat,
  insertText,
  onTranscriptAndSend,
  queueEditRef
}: {
  chat: { key: null | string }
  insertText: (text: string) => void
  onTranscriptAndSend?: (text: string) => void
  queueEditRef?: RefObject<null | QueueEditState>
}) {
  const startedIn = useRef<string | undefined>(undefined)
  const editing = () => queueEditRef?.current?.entryId

  const shownOr = (show?: (text: string) => void) => (text: string, take: object) => {
    if (editing() && editing() !== startedIn.current) {
      void landDictation(chat.key, text, take)
    } else {
      noteLanded(chat.key, text, take)
      show?.(text)
    }
  }

  return {
    onTakeStart: () => void (startedIn.current = editing()),
    onTranscript: shownOr(insertText),
    onTranscriptAndSend: shownOr(onTranscriptAndSend)
  }
}

/** The chat a take belongs to, kept by its Retry: a new chat's key changes once, on its first send. */
export function useTakeChat(sessionKey: null | string, sessionHandoff = false): { key: null | string } {
  const chatRef = useRef({ key: sessionKey })

  if (chatRef.current.key !== sessionKey) {
    if (sessionHandoff && isFreshDraftScope(chatRef.current.key)) {
      chatRef.current.key = sessionKey
    } else {
      chatRef.current = { key: sessionKey }
    }
  }

  return chatRef.current
}
