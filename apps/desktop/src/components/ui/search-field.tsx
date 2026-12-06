import { type FocusEventHandler, type KeyboardEventHandler, type ReactNode, type RefObject, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { Loader2, Search } from '@/lib/icons'
import { cn } from '@/lib/utils'

interface SearchFieldProps {
  placeholder: string
  value: string
  onChange: (value: string) => void
  /**
   * Data-driven placeholder suggestions ("Try \u201ccreative\u201d") — one is picked at
   * random per mount, the nudge that search understands more than names.
   * Falls back to `placeholder` when absent/empty.
   */
  hints?: string[]
  containerClassName?: string
  inputClassName?: string
  loading?: boolean
  onClear?: () => void
  onFocus?: FocusEventHandler<HTMLInputElement>
  onKeyDown?: KeyboardEventHandler<HTMLInputElement>
  inputRef?: RefObject<HTMLInputElement | null>
  trailingAction?: ReactNode
  /** Optional scope badge between the search glyph and input. */
  leadingContent?: ReactNode
  /**
   * `underline` (default) recedes into chrome — sidebars, page headers.
   * `box` is a standalone pill — visible stroke + quinary fill, the recipe
   * the Appearance theme search uses — for when search IS the page's primary
   * affordance, e.g. above a catalog grid.
   */
  variant?: 'underline' | 'box'
  'aria-label'?: string
  /** Escape clears the text first, then a second press leaves the field (one press, one thing). */
  escapeClears?: boolean
}

/**
 * Shared search field used everywhere (sessions sidebar, pages, overlays,
 * command center, cron). No box — borderless until focus, then an underline.
 * Rests at low opacity until focused or filled. Width/placement come from
 * `containerClassName`.
 */
export function SearchField({
  placeholder,
  value,
  onChange,
  hints,
  containerClassName,
  inputClassName,
  loading = false,
  onClear,
  onKeyDown,
  onFocus,
  inputRef,
  trailingAction,
  leadingContent,
  variant = 'underline',
  'aria-label': ariaLabel,
  escapeClears = false
}: SearchFieldProps) {
  const { t } = useI18n()
  const clear = onClear ?? (() => onChange(''))
  const boxed = variant === 'box'

  // One hint per mount, picked at random — fresh nudge every visit, no
  // mid-page carousel.
  const [hintIndex] = useState(() => Math.floor(Math.random() * 4096))
  const hintCount = hints?.length ?? 0
  const effectivePlaceholder = hintCount > 0 ? hints![hintIndex % hintCount] : placeholder

  const handleKeyDown: KeyboardEventHandler<HTMLInputElement> = event => {
    onKeyDown?.(event)

    if (!escapeClears || event.defaultPrevented || event.key !== 'Escape') {
      return
    }

    event.preventDefault()
    event.stopPropagation()

    if (value) {
      clear()
    } else {
      event.currentTarget.blur()
    }
  }

  return (
    <div
      className={cn(
        // min-w-0 is load-bearing: without it the content-sized input sets the
        // container's flex min-width and the field bulldozes its siblings
        // instead of shrinking to fit its context.
        'inline-flex min-w-0 max-w-full items-center gap-1.5 transition-[color,border-color,opacity]',
        boxed
          ? 'w-full gap-2 rounded-full border border-(--ui-stroke-tertiary) bg-(--ui-bg-quinary) px-3.5 py-2 hover:border-(--ui-stroke-secondary) has-[>input:focus]:border-ring'
          : cn(
              'border-b border-transparent px-0.5 has-[>input:focus]:border-ring',
              // Recede until the user reaches for it.
              !value && 'opacity-30 focus-within:opacity-100'
            ),
        containerClassName
      )}
      data-slot="search-field"
      data-variant={variant}
    >
      <Search className={cn('pointer-events-none shrink-0 text-muted-foreground/70', boxed ? 'size-4' : 'size-3.5')} />
      {leadingContent}
      <input
        aria-label={ariaLabel ?? placeholder}
        // Keep Chrome's password manager from filling a saved login username
        // into filter boxes. Chrome ignores autocomplete="off" on its own, so
        // also use a non-credential name and the common password-manager
        // opt-out attributes (#152079).
        autoComplete="off"
        className={cn(
          // `field-sizing: content` sizes the input to its placeholder/typed
          // text, so a width-less caller's row stays compact; `flex-1` +
          // `min-w-0` make the input ABSORB the extra space when the caller
          // does stretch the row (w-full/flex-1 callers), pinning the clear
          // button to the row's right edge instead of trailing the typed
          // text (#119204). Long queries scroll inside the field.
          // text-xs matches the form controls (Input/Select via controlVariants).
          'h-7 min-w-0 max-w-full flex-1 bg-transparent text-xs text-foreground [field-sizing:content] placeholder:text-muted-foreground focus:outline-hidden',
          // Boxed: the wrapper owns the chrome, the input fills it (same as an
          // adorned Input).
          boxed && 'h-auto w-full flex-1 text-sm leading-5 [field-sizing:initial]',
          inputClassName
        )}
        data-1p-ignore=""
        data-bwignore="true"
        data-form-type="other"
        data-lpignore="true"
        name="hermes-search"
        onChange={event => onChange(event.target.value)}
        onFocus={onFocus}
        onKeyDown={escapeClears ? handleKeyDown : onKeyDown}
        placeholder={effectivePlaceholder}
        ref={inputRef}
        type="text"
        value={value}
      />
      {trailingAction}
      {loading ? (
        <Loader2 className="pointer-events-none size-3.5 shrink-0 animate-spin text-muted-foreground/70" />
      ) : value ? (
        <Tip label={t.ui.search.clear}>
          <Button
            aria-label={t.ui.search.clear}
            className="shrink-0 text-muted-foreground/85 hover:bg-accent/60 hover:text-foreground"
            onClick={clear}
            size="icon-xs"
            variant="ghost"
          >
            <Codicon name="close" size="0.875rem" />
          </Button>
        </Tip>
      ) : null}
    </div>
  )
}
