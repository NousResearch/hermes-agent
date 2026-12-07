import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { useCallback, useEffect, useId } from 'react'

import { Switch } from '@/components/ui/switch'
import { Tip } from '@/components/ui/tooltip'
import type { GatewayServiceBridge, GatewayServiceStatus, HermesConnection } from '@/global'
import { useI18n } from '@/i18n'
import { Info } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { notifyError } from '@/store/notifications'
import { $connection } from '@/store/session'
import { usePortalShell } from '@/store/shell-variant'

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

/** The full ⓘ explanation. Outside Settings it also says where the switch lives in this shell. */
export function useGatewayAutostartTooltip({ inSettings = false }: { inSettings?: boolean } = {}): string {
  const { t } = useI18n()
  const copy = t.gatewayAutostart
  const portal = usePortalShell()

  return inSettings ? copy.tooltip : `${copy.tooltip} ${portal ? copy.changeLater.portal : copy.changeLater.classic}`
}

/** ⓘ beside the label: the explanation is one hover or Tab away instead of a caption under every switch. */
export function GatewayAutostartInfo({ text }: { text: string }) {
  const { t } = useI18n()

  return (
    <Tip className="max-w-72 font-normal leading-snug whitespace-normal" label={text}>
      <button
        aria-label={t.gatewayAutostart.infoLabel}
        className="inline-flex size-4 shrink-0 cursor-help items-center justify-center rounded-full text-muted-foreground/70 transition-colors hover:text-foreground focus-visible:text-foreground focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring/50"
        onClick={event => event.preventDefault()}
        type="button"
      >
        <Info className="size-3.5" />
      </button>
    </Tip>
  )
}

/** Onboarding's startup switch: one quiet line (switch, label, ⓘ). `align="center"` sits under a splash
 *  CTA; `align="start"` is a form row (SetupGuide) with the switch trailing. */
export function GatewayAutostartCheckbox({
  align = 'center',
  checked,
  className,
  disabled,
  onChange
}: {
  align?: 'center' | 'start'
  checked: boolean
  className?: string
  disabled?: boolean
  onChange: (checked: boolean) => void
}) {
  const { t } = useI18n()
  const copy = t.gatewayAutostart
  const id = useId()
  const tooltip = useGatewayAutostartTooltip()

  const toggle = (
    <Switch
      aria-describedby={`${id}-tooltip`}
      aria-labelledby={`${id}-title`}
      checked={checked}
      className="shrink-0"
      disabled={disabled}
      id={id}
      onCheckedChange={next => onChange(next === true)}
      size={align === 'center' ? 'xs' : undefined}
    />
  )

  const label = (
    <span className="inline-flex min-w-0 items-center gap-1.5">
      <label
        className={cn(
          'cursor-pointer select-none',
          align === 'center' ? 'text-xs text-muted-foreground' : 'font-medium text-foreground'
        )}
        htmlFor={id}
        id={`${id}-title`}
      >
        {copy.title}
      </label>
      <GatewayAutostartInfo text={tooltip} />
      {/* The tooltip text, always in the accessibility tree, so the switch is described without a hover. */}
      <span className="sr-only" id={`${id}-tooltip`}>
        {tooltip}
      </span>
    </span>
  )

  return (
    <div
      className={cn(
        'flex items-center',
        align === 'center' ? 'justify-center gap-2.5' : 'w-full justify-between gap-4',
        disabled && 'pointer-events-none opacity-60',
        className
      )}
      data-slot="gateway-autostart"
    >
      {align === 'center' ? (
        <>
          {toggle}
          {label}
        </>
      ) : (
        <>
          {label}
          {toggle}
        </>
      )}
    </div>
  )
}
