import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useId } from 'react'

import { Switch } from '@/components/ui/switch'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { isLocalGatewayTarget, shouldOfferGatewayAutostart } from '@/lib/gateway-autostart'
import { Info } from '@/lib/icons'
import { cn } from '@/lib/utils'
import {
  $gatewayAutostartOffer,
  applyGatewayAutostart,
  attachGatewayAutostartBridge,
  setGatewayAutostartKeepRunning
} from '@/store/gateway-autostart'
import { $connection } from '@/store/session'

/** Onboarding's pre-checked "keep running" choice. `apply` is best-effort and never throws, so
 *  finishing onboarding can never be held up or blocked by the login service. */
export function useGatewayAutostartOffer(connectionId?: null | string) {
  const { t } = useI18n()
  const connection = useStore($connection)
  const { keepRunning, status } = useStore($gatewayAutostartOffer)
  const local = isLocalGatewayTarget(connection, connectionId)
  const failedCopy = t.gatewayAutostart.applyFailed
  const offered = local && shouldOfferGatewayAutostart(status)

  useEffect(() => {
    const bridge = window.hermesDesktop?.gatewayService

    if (!local || !bridge) {
      return
    }

    return attachGatewayAutostartBridge(bridge)
  }, [local])

  // Bound to this render: a click applies what that click saw, even when the panel runs it after an exit
  // animation. A click before the switch rendered carries offered=false and installs nothing.
  const apply = useCallback(async () => {
    const bridge = window.hermesDesktop?.gatewayService

    if (local && bridge) {
      await applyGatewayAutostart(bridge, failedCopy, { keepRunning, offered })
    }
  }, [failedCopy, keepRunning, local, offered])

  return {
    apply,
    keepRunning,
    offered,
    setKeepRunning: setGatewayAutostartKeepRunning
  }
}

/** The full ⓘ explanation. Outside Settings it also says where the switch lives; the shell overlay
 *  already words that path for the classic or redesigned Settings. */
export function useGatewayAutostartTooltip({ inSettings = false }: { inSettings?: boolean } = {}): string {
  const { t } = useI18n()
  const copy = t.gatewayAutostart

  return inSettings ? copy.tooltip : `${copy.tooltip} ${copy.changeLater}`
}

/** ⓘ beside the label: the explanation is one hover or Tab away instead of a caption under every switch.
 *  `aboveOnboarding` lifts the tip over the onboarding surface, whose layer sits above `--z-over-modal`. */
export function GatewayAutostartInfo({ aboveOnboarding = false, text }: { aboveOnboarding?: boolean; text: string }) {
  const { t } = useI18n()

  return (
    <Tip
      className={cn(
        'max-w-72 font-normal leading-snug whitespace-normal',
        aboveOnboarding && 'z-(--z-onboarding-popover)'
      )}
      label={text}
    >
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
      <GatewayAutostartInfo aboveOnboarding text={tooltip} />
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
