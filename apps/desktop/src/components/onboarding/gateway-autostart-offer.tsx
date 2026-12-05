import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useId, useRef, useState } from 'react'

import { Checkbox } from '@/components/ui/checkbox'
import type { GatewayServiceStatus, HermesConnection } from '@/global'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import { notifyError } from '@/store/notifications'
import { $connection } from '@/store/session'

/** True only when the window is attached to this computer's own gateway (never remote, SSH or cloud).
 *  An unresolved connection, or one resolving to another registry entry, is not local. */
export function isLocalGatewayTarget(
  connection: Pick<HermesConnection, 'connectionId' | 'mode'> | null | undefined,
  connectionId?: null | string
): boolean {
  if (connection?.mode !== 'local') {
    return false
  }

  return !connectionId || !connection.connectionId || connection.connectionId === connectionId
}

/** Offer the login service only on a first decision: an install or a recorded choice is never re-asked. */
export const shouldOfferGatewayAutostart = (status: GatewayServiceStatus | null | undefined): boolean =>
  Boolean(status?.available && !status.installed && status.choice === null)

/** Onboarding's pre-checked "keep running" choice. `apply` is best-effort and never throws, so
 *  finishing onboarding can never be held up or blocked by the login service. */
export function useGatewayAutostartOffer(connectionId?: null | string) {
  const { t } = useI18n()
  const connection = useStore($connection)
  const local = isLocalGatewayTarget(connection, connectionId)
  const [offered, setOffered] = useState(false)
  const [keepRunning, setKeepRunning] = useState(true)
  const applied = useRef(false)
  const failedCopy = t.gatewayAutostart.applyFailed

  useEffect(() => {
    const bridge = window.hermesDesktop?.gatewayService

    if (!local || !bridge) {
      setOffered(false)

      return
    }

    let cancelled = false

    const unsubscribe = bridge.onChanged(next => {
      if (!cancelled) {
        setOffered(shouldOfferGatewayAutostart(next))
      }
    })

    void bridge
      .get()
      .then(status => {
        if (!cancelled) {
          setOffered(shouldOfferGatewayAutostart(status))
        }
      })
      .catch(() => {
        if (!cancelled) {
          setOffered(false)
        }
      })

    return () => {
      cancelled = true
      unsubscribe()
    }
  }, [local])

  const apply = useCallback(async () => {
    const bridge = window.hermesDesktop?.gatewayService

    if (!offered || !local || !bridge || applied.current) {
      return
    }

    applied.current = true

    try {
      await bridge.set(keepRunning)
    } catch (error) {
      notifyError(error, failedCopy)
    }
  }, [failedCopy, keepRunning, local, offered])

  return { apply, keepRunning, offered, setKeepRunning }
}

export function GatewayAutostartCheckbox({
  checked,
  className,
  disabled,
  onChange
}: {
  checked: boolean
  className?: string
  disabled?: boolean
  onChange: (checked: boolean) => void
}) {
  const { t } = useI18n()
  const copy = t.gatewayAutostart
  const id = useId()

  return (
    <div className={cn('flex items-start gap-3 text-left', className)}>
      <Checkbox
        aria-describedby={`${id}-description`}
        checked={checked}
        className="mt-0.5"
        disabled={disabled}
        id={id}
        onCheckedChange={next => onChange(next === true)}
      />
      <div className="grid gap-0.5">
        <label className="text-sm font-medium" htmlFor={id}>
          {copy.title}
        </label>
        <p className="text-xs text-muted-foreground" id={`${id}-description`}>
          {copy.description}
        </p>
      </div>
    </div>
  )
}
