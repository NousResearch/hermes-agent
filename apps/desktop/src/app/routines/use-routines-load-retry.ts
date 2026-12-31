import { useEffect, useRef, useState } from 'react'

import { recoverCronAuth } from '@/app/cron/cron-actions'
import { useI18n } from '@/i18n'
import { notifyError } from '@/store/notifications'

export type RoutinesRetryMode = 'auth' | 'generic'

/**
 * Retry (or, after a 401/403, Reconnect then retry) a failed routines list for one owner
 * (`<connection>\0<profile>`). An attempt whose owner changed while it waited stops before reloading
 * and never reports its error, so a switch to another machine or agent cannot inherit it.
 */
export function useRoutinesLoadRetry(ownerKey: string, reload: () => Promise<void>) {
  const { t } = useI18n()
  const ownerKeyRef = useRef(ownerKey)
  ownerKeyRef.current = ownerKey
  const [retrying, setRetrying] = useState<{ mode: RoutinesRetryMode; ownerKey: string } | null>(null)
  const retryingHere = retrying?.ownerKey === ownerKey ? retrying.mode : null

  useEffect(
    () => () => {
      ownerKeyRef.current = ''
    },
    []
  )

  const retry = async (authFailed: boolean) => {
    if (retryingHere !== null) {
      return
    }

    const attemptOwner = ownerKey
    setRetrying({ mode: authFailed ? 'auth' : 'generic', ownerKey: attemptOwner })

    try {
      if (authFailed && !(await recoverCronAuth())) {
        return
      }

      if (ownerKeyRef.current === attemptOwner) {
        await reload()
      }
    } catch (error) {
      if (ownerKeyRef.current === attemptOwner) {
        notifyError(error, t.cron.failedLoad)
      }
    } finally {
      setRetrying(current => (current?.ownerKey === attemptOwner ? null : current))
    }
  }

  return { retry, retrying: retryingHere }
}
