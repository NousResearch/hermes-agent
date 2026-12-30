/** What a person typed into a gateway group chat and has not sent. Kept per room for this window's
 *  lifetime, outside the room view, which unmounts whenever another chat is opened. */

import { atom } from '@hermes/plugin-sdk'
import { type SetStateAction, useMemo, useSyncExternalStore } from 'react'

import type { CanonicalGroupAttachment } from './canonical-group-attachments'
import type { CanonicalRoomMember } from './canonical-groups'

export interface CanonicalGroupReply {
  member?: CanonicalRoomMember
  name: string
  quote: string
  thread?: string
}
export interface CanonicalGroupWords {
  text: string
  attachments: CanonicalGroupAttachment[]
}
interface Unsent extends CanonicalGroupWords {
  reply: CanonicalGroupReply | null
}

/** The journaled Send whose words the composer shows. Once the journal no longer holds `eventId`, some
 *  window finished with it, so those words must not come back as a new message. */
interface DraftSend extends Unsent {
  eventId: string
  /** Nothing of it was posted and its words are back for editing. */
  returned: boolean
}

export interface CanonicalGroupDraft extends Unsent {
  send?: DraftSend
  /** This window's own unsent words, waiting while the composer shows a Send another window prepared. */
  held?: Unsent
}

const EMPTY: CanonicalGroupDraft = { text: '', attachments: [], reply: null }
const $drafts = atom<Record<string, CanonicalGroupDraft>>({})

const read = (key: string) => $drafts.get()[key] ?? EMPTY
const isBlank = (draft: Unsent) => !draft.text.trim() && !draft.attachments.length && !draft.reply

function write(key: string, next: CanonicalGroupDraft) {
  const { [key]: _, ...rest } = $drafts.get()
  $drafts.set(next.text || !isBlank(next) || next.send || next.held ? { ...rest, [key]: next } : rest)
}

export const clearCanonicalGroupDraft = (key: string) => write(key, EMPTY)

/** Words already held (from an earlier converged Send) are never replaced: newer words join them. */
function join(held: Unsent | undefined, { text, attachments, reply }: Unsent): Unsent {
  if (!held) {
    return { text, attachments, reply }
  }
  const ids = new Set(held.attachments.map(attachment => attachment.attachment_id))

  return {
    text: [held.text, text].filter(part => part.trim()).join('\n\n'),
    attachments: [
      ...held.attachments,
      ...attachments.filter(attachment => !attachment.attachment_id || !ids.has(attachment.attachment_id))
    ],
    reply: reply ?? held.reply
  }
}

/** Words of a returned Send were changed here since: the change is this person's own. */
export const editedReturnedSend = ({ send, text, attachments }: CanonicalGroupDraft) =>
  !!send?.returned && (text !== send.text || JSON.stringify(attachments) !== JSON.stringify(send.attachments))

/** Show the words of a journaled Send. `hold` keeps what the composer had for when that Send is finished with. */
function showSend(key: string, eventId: string, words: CanonicalGroupWords, { hold = false, returned = false } = {}) {
  const current = read(key)
  const reply = hold ? null : current.reply
  const sentReply = current.send?.eventId === eventId ? current.send.reply : reply
  write(key, {
    ...words,
    reply,
    held: hold ? join(current.held, current) : current.held,
    send: { ...words, eventId, reply: sentReply, returned }
  })
}

/** A Send is finished with: its own words go, whatever was added since and any held words stay.
 *  Does nothing when the composer has moved on from that Send, so it is safe after the view closed. */
function settleSend(key: string, eventId: string) {
  const { send, held, ...current } = read(key)

  if (send?.eventId !== eventId) {
    return
  }
  const sentFiles = new Set(send.attachments.map(attachment => JSON.stringify(attachment)))

  const added: Unsent = {
    // Reply puts its @mention before the sent words.
    text: current.text.endsWith(send.text)
      ? current.text.slice(0, current.text.length - send.text.length)
      : current.text,
    attachments: current.attachments.filter(attachment => !sentFiles.has(JSON.stringify(attachment))),
    reply: current.reply === send.reply ? null : current.reply
  }

  write(key, isBlank(added) ? (held ?? EMPTY) : join(held, added))
}

export function useCanonicalGroupDraft(key: string) {
  const { text, attachments, reply, send } = useSyncExternalStore($drafts.listen, () => read(key))

  // These also work after the view closed: a Send or an upload that ends then still settles the draft.
  const actions = useMemo(() => {
    const setter =
      <K extends keyof Unsent>(field: K) =>
      (next: SetStateAction<Unsent[K]>) => {
        const current = read(key)
        write(key, { ...current, [field]: typeof next === 'function' ? next(current[field]) : next })
      }

    return {
      setDraft: setter('text'),
      setAttachments: setter('attachments'),
      setReply: setter('reply'),
      showSend: (eventId: string, words: CanonicalGroupWords, options?: { hold?: boolean; returned?: boolean }) =>
        showSend(key, eventId, words, options),
      settleSend: (eventId: string) => settleSend(key, eventId),
      storedDraft: () => read(key)
    }
  }, [key])

  return { draft: text, attachments, reply, shownSend: send?.eventId, ...actions }
}
