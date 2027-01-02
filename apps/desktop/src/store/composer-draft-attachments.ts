import { hostHas } from '@/lib/host-capabilities'

import type { ComposerAttachment } from './composer'

/** What a saved draft keeps of an attachment: where it is and how to draw its chip. Never its bytes,
 *  previews or upload state, so a restored file is read, checked and uploaded again. */
export type StoredAttachment = Pick<
  ComposerAttachment,
  'detail' | 'id' | 'kind' | 'label' | 'libraryRevision' | 'occurrenceId' | 'path' | 'refText'
>

/** The attachments a later page can attach again. A browser tab has no local paths: none there. */
export function storedAttachments(attachments: readonly ComposerAttachment[]): StoredAttachment[] {
  return hostHas('nativeHostFiles') ? attachments.flatMap(attachment => storedAttachment(attachment) ?? []) : []
}

function storedAttachment(attachment: ComposerAttachment): null | StoredAttachment {
  const { attachedSessionId, detail, id, kind, libraryRevision, occurrenceId, path, refText } = attachment

  if (kind === 'terminal' || !(path || refText)) {
    return null
  }

  // Staging an image or clip points `path` (and an image's label) at the gateway's copy; `detail` is still the user's file.
  const staged = Boolean(attachedSessionId && detail && (kind === 'audio' || kind === 'image' || kind === 'video'))

  return {
    detail,
    id,
    kind,
    label: staged && kind === 'image' ? detail!.split(/[\\/]/).pop()! : attachment.label,
    libraryRevision,
    occurrenceId,
    path: staged ? detail : path,
    refText
  }
}

/** This window's attachments after another window saved the draft with `theirs`: that window saw every
 *  storable one, so one it no longer lists was sent or removed there. */
export function withStoredAttachments(
  mine: readonly ComposerAttachment[],
  theirs: readonly StoredAttachment[] = []
): ComposerAttachment[] {
  const storable = new Set(storedAttachments(mine).map(({ id }) => id))

  return [
    ...theirs.map(stored => mine.find(({ id }) => id === stored.id) ?? stored),
    ...mine.filter(({ id }) => !storable.has(id))
  ]
}
