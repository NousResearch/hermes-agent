/** What a person typed into a gateway group chat and has not sent. Kept per room for this window's
 *  lifetime, outside the room view, which unmounts whenever another chat is opened. */

import { atom } from '@hermes/plugin-sdk'
import { type SetStateAction, useMemo, useSyncExternalStore } from 'react'

import type { CanonicalGroupAttachment } from './canonical-group-attachments'
import type { CanonicalRoomMember } from './canonical-groups'

export interface CanonicalGroupReply { member?: CanonicalRoomMember; name: string; quote: string; thread?: string }
export interface CanonicalGroupDraft { text: string; attachments: CanonicalGroupAttachment[]; reply: CanonicalGroupReply | null }

const EMPTY: CanonicalGroupDraft = { text: '', attachments: [], reply: null }
const $drafts = atom<Record<string, CanonicalGroupDraft>>({})

const read = (key: string) => $drafts.get()[key] ?? EMPTY

function write(key: string, next: CanonicalGroupDraft) {
  const { [key]: _, ...rest } = $drafts.get()
  $drafts.set(next.text || next.attachments.length || next.reply ? { ...rest, [key]: next } : rest)
}

export const clearCanonicalGroupDraft = (key: string) => write(key, EMPTY)

export function useCanonicalGroupDraft(key: string) {
  const { text, attachments, reply } = useSyncExternalStore($drafts.listen, () => read(key))

  // These also work after the view closed: a Send or an upload that ends then still settles the draft.
  const actions = useMemo(() => {
    const setter = <K extends keyof CanonicalGroupDraft>(field: K) => (next: SetStateAction<CanonicalGroupDraft[K]>) => {
      const current = read(key)
      write(key, { ...current, [field]: typeof next === 'function' ? next(current[field]) : next })
    }

    return {
      setDraft: setter('text'),
      setAttachments: setter('attachments'),
      setReply: setter('reply'),
      replaceDraft: (next: CanonicalGroupDraft | null) => write(key, next ?? EMPTY),
      storedDraft: () => read(key)
    }
  }, [key])

  return { draft: text, attachments, reply, ...actions }
}
