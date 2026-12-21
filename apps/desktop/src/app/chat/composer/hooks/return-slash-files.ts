import type { Translations } from '@/i18n'
import {
  type ComposerAttachment,
  type ComposerAttachmentScope,
  stashSessionDraft,
  takeSessionDraft
} from '@/store/composer'
import { notify } from '@/store/notifications'

/** The visible composer's text, when the caller can read and replace it. */
export interface ReturnSlashText {
  get: () => string
  set: (text: string) => void
}

const joinText = (existing: string, returned: string) =>
  existing.trim() ? (existing.includes(returned) ? existing : `${existing.replace(/\s+$/, '')}\n${returned}`) : returned

/** An output-only command already ran. Return just its files to the originating draft, keeping
 *  anything typed or attached while the command was running (including a newer same-path chip).
 *  `origin`/`current` are exact draft keys: a fresh chat's own `__new__:<id>` key, never null, so
 *  files from one new chat never land in another new chat opened meanwhile. A side send whose
 *  delivery is unknown also returns its command `text`, appended to what was typed since. */
export function returnSlashFiles(
  scope: ComposerAttachmentScope,
  origin: () => string | null,
  current: () => string | null,
  copy: Translations['desktop'],
  composerText?: ReturnSlashText
) {
  return (files: ComposerAttachment[], { prefill, text }: { prefill: boolean; text?: string }) => {
    if (!files.length && !text) {
      return
    }

    const key = origin()
    const merge = (existing: ComposerAttachment[]) => [
      ...existing,
      ...files.filter(file => !existing.some(item => item.id === file.id))
    ]

    if (key === current() && (!text || composerText)) {
      scope.$attachments.set(merge(scope.$attachments.get()))

      if (text && composerText) {
        composerText.set(joinText(composerText.get(), text))
      }
    } else {
      const draft = takeSessionDraft(key)
      stashSessionDraft(key, text ? joinText(draft.text, text) : draft.text, merge(draft.attachments))
    }

    if (!prefill && files.length) {
      notify({ kind: 'warning', title: copy.slashCommandIgnoredTitle, message: copy.slashCommandIgnoredBody })
    }
  }
}
