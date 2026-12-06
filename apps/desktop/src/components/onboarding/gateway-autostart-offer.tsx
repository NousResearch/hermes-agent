import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useId, useRef, useState } from 'react'

import { StatusDot } from '@/components/status-dot'
import { Switch } from '@/components/ui/switch'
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
  onChange,
  variant = 'card'
}: {
  checked: boolean
  className?: string
  disabled?: boolean
  onChange: (checked: boolean) => void
  /** `card` fits structured modal forms (SetupGuide); `inline` blends quietly into bare splash screens. */
  variant?: 'card' | 'inline'
}) {
  const { t } = useI18n()
  const copy = t.gatewayAutostart
  const id = useId()
  const caption = checked ? copy.description : copy.descriptionOff

  if (variant === 'inline') {
    return (
      <div className={cn('grid justify-items-center gap-1.5', disabled && 'pointer-events-none opacity-60', className)}>
        <div aria-hidden className="mb-1 h-px w-10 bg-border/50" />
        <label className="inline-flex cursor-pointer select-none items-center gap-2.5" htmlFor={id}>
          <Switch
            aria-describedby={`${id}-description`}
            aria-labelledby={`${id}-title`}
            checked={checked}
            disabled={disabled}
            id={id}
            onCheckedChange={next => onChange(next === true)}
            size="xs"
          />
          <span className="text-xs font-medium text-foreground/85" id={`${id}-title`}>
            {copy.title}
          </span>
        </label>
        <p className="text-[11px] leading-snug text-muted-foreground/80" id={`${id}-description`}>
          {caption}
        </p>
      </div>
    )
  }

  return (
    <label
      className={cn(
        'flex w-full cursor-pointer select-none items-center justify-between gap-4 rounded-xl border border-(--ui-stroke-tertiary) bg-(--ui-bg-tertiary)/40 px-4 py-3 text-left transition-colors hover:border-(--ui-stroke-secondary)',
        disabled && 'pointer-events-none opacity-60',
        className
      )}
      htmlFor={id}
    >
      <span className="grid min-w-0 gap-0.5">
        <span className="flex items-center gap-2 text-sm font-medium leading-snug text-foreground" id={`${id}-title`}>
          <StatusDot tone={checked ? 'good' : 'muted'} />
          <span>{copy.title}</span>
        </span>
        <span className="text-xs leading-snug text-muted-foreground" id={`${id}-description`}>
          {caption}
        </span>
      </span>
      <Switch
        aria-describedby={`${id}-description`}
        aria-labelledby={`${id}-title`}
        checked={checked}
        className="shrink-0"
        disabled={disabled}
        id={id}
        onCheckedChange={next => onChange(next === true)}
      />
    </label>
  )
}
