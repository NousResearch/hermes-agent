import { cloudMachinesCopy } from '@/app/settings/cloud-machines-copy'
import { getRuntimeI18nLocale } from '@/i18n/runtime'
import { dismissNotification, notify } from '@/store/notifications'

/** The longest an open waits for a scale-to-zero machine's cold start. */
export const CLOUD_WAKE_TIMEOUT_MS = 120_000
/** An answer slower than this is a cold start: the user is told the machine is waking. */
const WAKING_NOTICE_AFTER_MS = 1_500

/** *work* (the user's own open of the Hermes Cloud machine *connectionId*), saying "Waking <label>…"
 *  once it outlasts a warm answer, for Desktop and the Webapp alike: one notice per machine. */
export async function wakingWhile<T>(connectionId: string, label: string, work: Promise<T>): Promise<T> {
  const noticeId = `cloud-waking:${connectionId}`
  const message = cloudMachinesCopy(getRuntimeI18nLocale()).waking(label)
  const notice = setTimeout(
    () => notify({ durationMs: CLOUD_WAKE_TIMEOUT_MS, id: noticeId, kind: 'info', message }),
    WAKING_NOTICE_AFTER_MS
  )

  try {
    return await work
  } finally {
    clearTimeout(notice)
    dismissNotification(noticeId)
  }
}
