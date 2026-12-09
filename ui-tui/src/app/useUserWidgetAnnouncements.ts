import { useEffect } from 'react'

import { t } from '../i18n/runtime.js'
import { onUserWidgets } from '../sdk/userWidgets.js'

/**
 * Hot-loaded user widgets announce themselves — a silently-registered widget is indistinguishable
 * from a failed one. Errors surface too.
 */
export function useUserWidgetAnnouncements(sys: (text: string) => void): void {
  useEffect(
    () =>
      onUserWidgets(({ added, errors, removed }) => {
        for (const id of added) {
          sys(t('session.main.widgetLive', id))
        }

        for (const id of removed) {
          sys(t('session.main.widgetRemoved', id))
        }

        for (const err of errors) {
          sys(t('session.main.widgetFailedToLoad', err.file, err.message))
        }
      }),
    [sys]
  )
}
