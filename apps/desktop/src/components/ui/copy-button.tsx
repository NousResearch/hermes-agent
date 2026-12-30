import * as React from 'react'

import { Button } from '@/components/ui/button'
import { ContextMenuItem } from '@/components/ui/context-menu'
import { DropdownMenuItem } from '@/components/ui/dropdown-menu'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { writeClipboardText } from '@/lib/clipboard'
import { triggerHaptic } from '@/lib/haptics'
import { Check, Copy, Loader2, X } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { usePortalShell } from '@/store/shell-variant'

type CopyPayload = string | (() => Promise<string> | string)
type CopyButtonAppearance = 'button' | 'icon' | 'inline' | 'menu-item' | 'context-menu-item' | 'tool-row'
type CopyStatus = 'copied' | 'copying' | 'error' | 'idle'
const COPIED_RESET_MS = 1_500

// Classic opens an icon button's tip below. The redesign leaves the side to Tip's control placement
// (above), as every icon button beside it does: a copy among a message's actions opened under the row
// while its neighbours opened over it (design review 2026-11-17).
const iconTipSide = (side: React.ComponentProps<typeof Tip>['side'], portal: boolean) =>
  side ?? (portal ? undefined : 'bottom')

async function copyPayload(text: CopyPayload): Promise<boolean> {
  // A browser may require user activation. Write synchronous payloads
  // during the click, before yielding to the event loop.
  const payload = typeof text === 'function' ? text() : text
  const value = typeof payload === 'string' ? payload : await payload

  if (!value) {
    return false
  }

  await writeClipboardText(value)

  return true
}

export interface CopyButtonProps {
  appearance?: CopyButtonAppearance
  buttonSize?: React.ComponentProps<typeof Button>['size']
  buttonVariant?: React.ComponentProps<typeof Button>['variant']
  children?: React.ReactNode
  className?: string
  disabled?: boolean
  errorMessage?: string
  haptic?: boolean
  iconClassName?: string
  label?: string
  onCopied?: () => void
  onCopyError?: (error: unknown) => void
  preventDefault?: boolean
  showLabel?: boolean
  side?: React.ComponentProps<typeof Tip>['side']
  stopPropagation?: boolean
  text: CopyPayload
  title?: string
}

export function CopyButton({
  appearance = 'button',
  buttonSize,
  buttonVariant = 'ghost',
  children,
  className,
  disabled = false,
  errorMessage,
  haptic = true,
  iconClassName,
  label,
  onCopied,
  onCopyError,
  preventDefault = false,
  showLabel,
  side,
  stopPropagation = false,
  text,
  title
}: CopyButtonProps) {
  const { t } = useI18n()
  const portal = usePortalShell()
  const resolvedErrorMessage = errorMessage ?? t.common.copyFailed
  const resolvedLabel = label ?? t.common.copy
  const [status, setStatus] = React.useState<CopyStatus>('idle')
  const copying = React.useRef(false)

  React.useEffect(() => {
    if (status !== 'copied' && status !== 'error') {
      return
    }

    const reset = window.setTimeout(() => setStatus('idle'), COPIED_RESET_MS)

    return () => window.clearTimeout(reset)
  }, [status])

  const copy = React.useCallback(
    async (event?: Event | React.MouseEvent<HTMLElement>) => {
      if (preventDefault) {
        event?.preventDefault()
      }

      if (stopPropagation) {
        event?.stopPropagation()
      }

      // Ignore repeated clicks without disabling the focused button. A slow
      // first write could otherwise overwrite the clipboard after a retry.
      if (copying.current) {
        return
      }

      copying.current = true
      setStatus('copying')

      try {
        if (!(await copyPayload(text))) {
          setStatus('idle')

          return
        }
      } catch (error) {
        setStatus('error')
        onCopyError?.(error)

        return
      } finally {
        copying.current = false
      }

      setStatus('copied')
      if (haptic) {
        triggerHaptic('selection')
      }

      onCopied?.()
    },
    [haptic, onCopied, onCopyError, preventDefault, stopPropagation, text]
  )

  const busy = status === 'copying' || undefined
  const Icon = { copied: Check, copying: Loader2, error: X, idle: Copy }[status]
  const icon = <Icon className={cn('size-3.5', busy && 'motion-safe:animate-spin', iconClassName)} />

  const showText = showLabel ?? (appearance !== 'icon' && appearance !== 'tool-row')
  const result = {
    copied: { text: t.common.copied, label: t.common.copied },
    copying: undefined,
    error: { text: t.common.failed, label: resolvedErrorMessage },
    idle: undefined
  }[status]

  const content = (
    <>
      {icon}
      {showText ? (result?.text ?? children ?? resolvedLabel) : null}
    </>
  )

  const feedbackLabel = result?.label ?? title ?? resolvedLabel
  const ariaLabel = result?.label ?? resolvedLabel

  if (appearance === 'menu-item' || appearance === 'context-menu-item') {
    const MenuItem = appearance === 'menu-item' ? DropdownMenuItem : ContextMenuItem

    return (
      <MenuItem
        aria-busy={busy}
        className={className}
        disabled={disabled}
        onSelect={event => {
          event.preventDefault()
          void copy(event)
        }}
      >
        {content}
      </MenuItem>
    )
  }

  if (appearance === 'inline') {
    return (
      <Tip label={feedbackLabel} side={side}>
        <button
          aria-busy={busy}
          aria-label={ariaLabel}
          className={cn(
            'inline-flex items-center gap-1 rounded-sm px-1.5 py-0.5 text-[0.75rem] text-muted-foreground transition-colors hover:bg-accent hover:text-foreground disabled:opacity-40',
            className
          )}
          data-copy-feedback={status === 'idle' ? undefined : status}
          disabled={disabled}
          onClick={event => void copy(event)}
          type="button"
        >
          {content}
        </button>
      </Tip>
    )
  }

  if (appearance === 'tool-row') {
    return (
      <Tip label={feedbackLabel}>
        <button
          aria-busy={busy}
          aria-label={ariaLabel}
          className={cn(
            'grid size-6 place-items-center rounded-md text-muted-foreground/70 opacity-0 transition-opacity hover:bg-accent/55 hover:text-foreground focus-visible:opacity-100 group-hover/tool-row:opacity-100 disabled:opacity-40',
            className
          )}
          disabled={disabled}
          onClick={event => void copy(event)}
          type="button"
        >
          {icon}
        </button>
      </Tip>
    )
  }

  const button = (
    <Button
      aria-busy={busy}
      aria-label={ariaLabel}
      className={className}
      disabled={disabled}
      onClick={event => void copy(event)}
      size={buttonSize ?? (appearance === 'icon' ? 'icon' : 'default')}
      type="button"
      variant={buttonVariant}
    >
      {content}
    </Button>
  )

  // Only icon-only buttons need a tooltip; the text variant already shows its label.
  return appearance === 'icon' ? (
    <Tip label={feedbackLabel} side={iconTipSide(side, portal)}>
      {button}
    </Tip>
  ) : (
    button
  )
}
