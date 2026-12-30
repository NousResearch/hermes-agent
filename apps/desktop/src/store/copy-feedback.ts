import { translateNow } from '@/i18n'
import { writeClipboardText } from '@/lib/clipboard'

import { notify, notifyError } from './notifications'

/** Copy text and say when the write was refused, for a control with no failure state of its own.
 *  Resolves to whether the text was copied, so the caller confirms only a copy that happened;
 *  `success` is a toast to confirm it with. Setup and onboarding cover the toasts: show the outcome
 *  on the control there (`CopyButton`). */
export async function copyTextWithFeedback(text: string, success?: Parameters<typeof notify>[0]): Promise<boolean> {
  try {
    await writeClipboardText(text)
  } catch (error) {
    notifyError(error, translateNow('common.copyFailed'))

    return false
  }

  if (success) {
    notify(success)
  }

  return true
}
