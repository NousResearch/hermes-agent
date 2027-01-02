import type { ReactNode } from 'react'

import { useFieldLabel } from '@/components/ui/field-label'
import type { IconComponent } from '@/lib/icons'
import { cn } from '@/lib/utils'

export interface SegmentedControlOption<T extends string> {
  id: T
  label: ReactNode
  icon?: IconComponent
}

interface SegmentedControlProps<T extends string> {
  options: readonly SegmentedControlOption<T>[]
  value: T
  onChange: (id: T) => void
  className?: string
  /** Dims the whole track and blocks selection (e.g. gated behind a prerequisite). */
  disabled?: boolean
  /** `equal` (default) gives every option the widest option's width; `content`
   *  sizes each option to its own label, for filters with uneven labels/counts. */
  sizing?: 'equal' | 'content'
  /** What this track is choosing, for a track outside a settings row (a row names it by its title). */
  'aria-label'?: string
}

/**
 * Grouped one-row toggle used for small mutually-exclusive choices
 * (color mode, tool-call display, usage period, etc.). Flat by design —
 * no per-option borders, just a tinted track with a raised active pill.
 */
export function SegmentedControl<T extends string>({
  'aria-label': ariaLabel,
  className,
  disabled = false,
  onChange,
  options,
  sizing = 'equal',
  value
}: SegmentedControlProps<T>) {
  const labelledBy = useFieldLabel({ 'aria-label': ariaLabel })

  return (
    <div
      // `group`, not `radiogroup`: these are toggle buttons each reached with Tab, and a radiogroup promises
      // arrow keys this does not have. Without a name the group says nothing, so it is not claimed.
      aria-label={ariaLabel}
      aria-labelledby={labelledBy}
      className={cn(
        'inline-grid w-fit grid-flow-col gap-0.5 rounded-[5px] bg-(--ui-bg-tertiary) p-0.5',
        sizing === 'equal' ? 'auto-cols-fr' : 'auto-cols-max',
        disabled && 'opacity-50',
        className
      )}
      data-slot="segmented-control"
      role={ariaLabel || labelledBy ? 'group' : undefined}
    >
      {options.map(({ id, label, icon: Icon }) => {
        const active = value === id

        return (
          <button
            aria-pressed={active}
            className={cn(
              'flex items-center justify-center gap-1 rounded-[3px] px-2.5 py-0.5 text-[0.6875rem] font-medium transition-colors hover:transition-none disabled:cursor-default',
              active ? 'bg-background text-foreground shadow-sm' : 'text-muted-foreground hover:text-foreground'
            )}
            disabled={disabled}
            key={id}
            onClick={() => onChange(id)}
            type="button"
          >
            {Icon && <Icon className="size-3" />}
            {label}
          </button>
        )
      })}
    </div>
  )
}
