import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { useCallback, useEffect, useId } from 'react'

import { Switch } from '@/components/ui/switch'
import type { GatewayServiceBridge, GatewayServiceStatus, HermesConnection } from '@/global'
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

/** Offer the login service only on a first decision: an enabled or installed service, or a recorded
 *  choice, is never re-asked. */
export const shouldOfferGatewayAutostart = (status: GatewayServiceStatus | null | undefined): boolean =>
  Boolean(status?.available && !status.enabled && !status.installed && status.choice === null)

/** Onboarding's one pending startup choice. It outlives any single panel, so switching provider flows
 *  (guide -> provider -> confirm, free tier -> other providers -> confirm) keeps what the user picked. */
export const $gatewayAutostartOffer = atom<{ keepRunning: boolean; status: GatewayServiceStatus | null }>({
  keepRunning: true,
  status: null
})

// Every status write takes a revision, so a slow get() never overwrites a newer onChanged result.
let revision = 0
let pendingRead: Promise<void> | null = null
let applying = false
let attached = 0
let detachBridge: (() => void) | null = null

// apply() is never awaited by navigation; this only bounds how long a finished onboarding waits on a read.
const PENDING_READ_LIMIT_MS = 30_000

function writeStatus(status: GatewayServiceStatus | null) {
  revision += 1
  $gatewayAutostartOffer.set({ ...$gatewayAutostartOffer.get(), status })
}

function readStatus(bridge: GatewayServiceBridge): Promise<void> {
  const version = ++revision

  const read = bridge
    .get()
    .then(
      status => status,
      () => null
    )
    .then(status => {
      if (revision === version) {
        writeStatus(status)
      }
    })
    .finally(() => {
      if (pendingRead === read) {
        pendingRead = null
      }
    })

  pendingRead = read

  return read
}

function attachBridge(bridge: GatewayServiceBridge) {
  attached += 1

  if (attached === 1) {
    detachBridge = bridge.onChanged(writeStatus)
  }

  void readStatus(bridge)

  return () => {
    attached -= 1

    if (attached === 0) {
      detachBridge?.()
      detachBridge = null
    }
  }
}

export function setGatewayAutostartKeepRunning(keepRunning: boolean) {
  $gatewayAutostartOffer.set({ ...$gatewayAutostartOffer.get(), keepRunning })
}

/** Back to a fresh, pre-checked offer (a new onboarding run, or tests). */
export function resetGatewayAutostartOffer() {
  revision += 1
  pendingRead = null
  applying = false
  $gatewayAutostartOffer.set({ keepRunning: true, status: null })
}

/** Applies the pending choice once. A completion that beats the first status read waits (bounded) for
 *  it, then applies only if the offer stands. Best-effort: it never throws. */
async function applyGatewayAutostart(bridge: GatewayServiceBridge, failedCopy: string) {
  if (applying) {
    return
  }

  applying = true

  try {
    if (pendingRead) {
      await Promise.race([pendingRead, new Promise(resolve => setTimeout(resolve, PENDING_READ_LIMIT_MS))])
    }

    const { keepRunning, status } = $gatewayAutostartOffer.get()

    if (!shouldOfferGatewayAutostart(status)) {
      return
    }

    writeStatus(await bridge.set(keepRunning))
    // The choice is settled; the next onboarding run starts from a fresh, pre-checked offer.
    setGatewayAutostartKeepRunning(true)
  } catch (error) {
    notifyError(error, failedCopy)
  } finally {
    applying = false
  }
}

/** Onboarding's pre-checked "keep running" choice. `apply` is best-effort and never throws, so
 *  finishing onboarding can never be held up or blocked by the login service. */
export function useGatewayAutostartOffer(connectionId?: null | string) {
  const { t } = useI18n()
  const connection = useStore($connection)
  const { keepRunning, status } = useStore($gatewayAutostartOffer)
  const local = isLocalGatewayTarget(connection, connectionId)
  const failedCopy = t.gatewayAutostart.applyFailed

  useEffect(() => {
    const bridge = window.hermesDesktop?.gatewayService

    if (!local || !bridge) {
      return
    }

    return attachBridge(bridge)
  }, [local])

  const apply = useCallback(async () => {
    const bridge = window.hermesDesktop?.gatewayService

    if (local && bridge) {
      await applyGatewayAutostart(bridge, failedCopy)
    }
  }, [failedCopy, local])

  return {
    apply,
    keepRunning,
    offered: local && shouldOfferGatewayAutostart(status),
    setKeepRunning: setGatewayAutostartKeepRunning
  }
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
        <span className="text-sm font-medium leading-snug text-foreground" id={`${id}-title`}>
          {copy.title}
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
