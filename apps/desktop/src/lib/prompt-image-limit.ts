import { translateNow } from '@/i18n'
import type { ComposerAttachment } from '@/store/composer'
import { notify } from '@/store/notifications'

// Mirror the prompt.submit admission cap in gateway/session_ingress_media.py.
const PROMPT_IMAGE_LIMIT = 10

export function warnIfTooManyPromptImages(attachments: readonly ComposerAttachment[], canonical: boolean): boolean {
  if (!canonical) {
    return false
  }

  const imageCount = attachments.filter(
    attachment => attachment?.kind === 'image' && (attachment.path || attachment.mime)
  ).length

  if (imageCount <= PROMPT_IMAGE_LIMIT) {
    return false
  }

  notify({
    id: 'prompt-image-limit',
    kind: 'warning',
    message: translateNow('composer.imageAttachmentLimit', PROMPT_IMAGE_LIMIT)
  })

  return true
}
