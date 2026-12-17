import type { Translations } from '@/i18n'
import {
  type ComposerAttachment,
  type ComposerAttachmentScope,
  stashSessionDraft,
  takeSessionDraft
} from '@/store/composer'
import { notify } from '@/store/notifications'

/** An output-only command already ran. Return just its files to the originating draft, keeping
 *  anything typed or attached while the command was running (including a newer same-path chip). */
export function returnSlashFiles(
  scope: ComposerAttachmentScope,
  origin: () => string | null,
  current: () => string | null,
  copy: Translations['desktop']
) {
  return (files: ComposerAttachment[], { prefill }: { prefill: boolean }) => {
    const key = origin()
    const merge = (existing: ComposerAttachment[]) => [
      ...existing,
      ...files.filter(file => !existing.some(item => item.id === file.id))
    ]

    if (key === current()) {
      scope.$attachments.set(merge(scope.$attachments.get()))
    } else {
      const draft = takeSessionDraft(key)
      stashSessionDraft(key, draft.text, merge(draft.attachments))
    }

    if (!prefill) {
      notify({ kind: 'warning', title: copy.slashCommandIgnoredTitle, message: copy.slashCommandIgnoredBody })
    }
  }
}
