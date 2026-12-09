import { cloudMachinesCopy } from '@/app/settings/cloud-machines-copy'
import { getRuntimeI18nLocale } from '@/i18n/runtime'
import { CLOUD_WAKE_TIMEOUT_MS } from '@/lib/with-timeout'
import { type AppNotification, dismissNotification, notify } from '@/store/notifications'

const WAKING_NOTICE_PREFIX = 'cloud-waking:'

/** The "Waking <name>…" line among *notices*, if a machine is waking: a window still behind its
 *  connecting screen (a pop-out opened onto that machine) says it there, where its toasts cannot show. */
export function wakingMessage(notices: readonly AppNotification[]): string | undefined {
  return notices.find(notice => notice.id.startsWith(WAKING_NOTICE_PREFIX))?.message
}

/** An answer slower than this is a cold start: the user is told the machine is waking. */
const WAKING_NOTICE_AFTER_MS = 1_500

/** *work* (the user's own open of the Hermes Cloud machine *connectionId*), saying "Waking <label>…"
 *  once it outlasts a warm answer, for Desktop and the Webapp alike: one notice per machine. */
export async function wakingWhile<T>(connectionId: string, label: string, work: Promise<T>): Promise<T> {
  const noticeId = `${WAKING_NOTICE_PREFIX}${connectionId}`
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
