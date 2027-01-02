import * as React from 'react'

import { Button } from '@/components/ui/button'
import { ContextMenuItem } from '@/components/ui/context-menu'
import { DropdownMenuItem } from '@/components/ui/dropdown-menu'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { beginClipboardCopy, copyClipboardPayload } from '@/lib/clipboard'
import { triggerHaptic } from '@/lib/haptics'
import { Check, Copy, Loader2, X } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { usePortalShell } from '@/store/shell-variant'

type CopyPayload = Parameters<typeof copyClipboardPayload>[0]
type CopyButtonAppearance = 'button' | 'icon' | 'inline' | 'menu-item' | 'context-menu-item' | 'tool-row'
type CopyKey = React.Key | readonly unknown[]
interface CopyFeedback {
  key: CopyKey | undefined
  status: 'copied' | 'copying' | 'error'
}

const COPIED_RESET_MS = 1_500

// The console can reselect the same rows after an append, and polling can
// return the same log lines in a fresh array. Keep the payload lazy in both.
function sameCopyKey(a: CopyKey | undefined, b: CopyKey | undefined): boolean {
  return a === b || (Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((row, i) => row === b[i]))
}

// Classic opens an icon button's tip below. The redesign leaves the side to Tip's control placement
// (above), as every icon button beside it does: a copy among a message's actions opened under the row
// while its neighbours opened over it (design review 2026-11-17).
const iconTipSide = (side: React.ComponentProps<typeof Tip>['side'], portal: boolean) =>
  side ?? (portal ? undefined : 'bottom')

export interface CopyButtonProps {
  appearance?: CopyButtonAppearance
  buttonSize?: React.ComponentProps<typeof Button>['size']
  buttonVariant?: React.ComponentProps<typeof Button>['variant']
  children?: React.ReactNode
  className?: string
  /** Stable identity for a lazy payload, such as its tool call or selected rows. */
  copyKey?: CopyKey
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

function useCopyFeedback({
  copyKey,
  haptic = true,
  onCopied,
  onCopyError,
  preventDefault = false,
  stopPropagation = false,
  text
}: CopyButtonProps) {
  // An inline supplier can change identity on every render. Don't call it
  // until the click or remount the focused button when its content changes.
  const key = copyKey ?? (typeof text === 'string' ? text : undefined)
  const [feedback, setFeedback] = React.useState<CopyFeedback | null>(null)
  const pending = React.useRef<{
    key: CopyKey | undefined
    intent: ReturnType<typeof beginClipboardCopy>
    value?: string
  } | null>(null)
  const status = feedback && sameCopyKey(feedback.key, key) ? feedback.status : 'idle'

  React.useEffect(() => {
    if (!feedback || feedback.status === 'copying') {
      return
    }

    const reset = window.setTimeout(
      () => setFeedback(current => (current === feedback ? null : current)),
      COPIED_RESET_MS
    )

    return () => window.clearTimeout(reset)
  }, [feedback])

  const copy = React.useCallback(
    async (event?: Event | React.MouseEvent<HTMLElement>) => {
      if (preventDefault) {
        event?.preventDefault()
      }

      if (stopPropagation) {
        event?.stopPropagation()
      }

      const previous = pending.current
      const repeat = previous !== null && previous.intent.isCurrent() && sameCopyKey(previous.key, key)

      // An async fetch for this item is already running. Live text, on the
      // other hand, can grow without a render, so compare it at click time.
      if (repeat && previous.value === undefined) {
        return
      }

      const request: NonNullable<typeof pending.current> = { key, intent: beginClipboardCopy() }
      pending.current = request
      try {
        const payload = typeof text === 'function' ? text() : text
        if (repeat && previous.value === payload) {
          pending.current = previous

          return
        }
        if (typeof payload === 'string') {
          request.value = payload
        }

        setFeedback({ key, status: 'copying' })
        const copied = await copyClipboardPayload(() => payload, request.intent)

        if (pending.current !== request) {
          return
        }
        if (!copied) {
          setFeedback(null)

          return
        }
      } catch (error) {
        if (pending.current !== request) {
          return
        }
        setFeedback({ key, status: 'error' })
        onCopyError?.(error)

        return
      } finally {
        if (pending.current === request) {
          pending.current = null
        }
      }

      setFeedback({ key, status: 'copied' })
      if (haptic) {
        triggerHaptic('selection')
      }

      onCopied?.()
    },
    [haptic, key, onCopied, onCopyError, preventDefault, stopPropagation, text]
  )

  return { copy, status } as const
}

export function CopyButton(props: CopyButtonProps) {
  const {
    appearance = 'button',
    buttonSize,
    buttonVariant = 'ghost',
    children,
    className,
    disabled = false,
    errorMessage,
    iconClassName,
    label,
    showLabel,
    side,
    title
  } = props
  const { t } = useI18n()
  const portal = usePortalShell()
  const resolvedErrorMessage = errorMessage ?? t.common.copyFailed
  const resolvedLabel = label ?? t.common.copy
  const { copy, status } = useCopyFeedback(props)
  const busy = status === 'copying' || undefined
  const visibleFeedback = status === 'idle' ? undefined : status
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
        data-copy-feedback={visibleFeedback}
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
          data-copy-feedback={visibleFeedback}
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
            'grid size-6 place-items-center rounded-md text-muted-foreground/70 opacity-0 transition-opacity hover:bg-accent/55 hover:text-foreground focus-visible:opacity-100 group-hover/tool-row:opacity-100 data-copy-feedback:opacity-100 disabled:opacity-40',
            className
          )}
          data-copy-feedback={visibleFeedback}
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
      data-copy-feedback={visibleFeedback}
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
