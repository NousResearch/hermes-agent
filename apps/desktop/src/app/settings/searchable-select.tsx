import { useCallback, useRef, useState } from 'react'

import { Codicon } from '@/components/ui/codicon'
import {
  Command,
  CommandEmpty,
  CommandGroup,
  CommandInput,
  CommandItem,
  CommandItemCheck,
  CommandList
} from '@/components/ui/command'
import { controlVariants } from '@/components/ui/control'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { cn } from '@/lib/utils'

/**
 * cmdk filter score for one option. Case-insensitive substring match, with
 * the final path segment (after the last "/") ranked above matches anywhere
 * else so "york" ranks "America/New_York" over "America/New_York/Special".
 * Exported for tests.
 */
export function rankSearchOption(option: string, search: string): number {
  const lower = search.toLocaleLowerCase()
  const itemLower = option.toLocaleLowerCase()
  const slash = itemLower.lastIndexOf('/')

  if (slash !== -1 && itemLower.slice(slash + 1).includes(lower)) {
    return 2
  }

  if (itemLower.includes(lower)) {
    return 1
  }

  return 0
}

/**
 * Searchable select for large option lists (e.g. ~590 IANA timezones).
 * Built on Popover + cmdk Command — the same stack as Shadcn's Combobox.
 *
 * The trigger renders like the existing closed `<Select>` but opens into a
 * searchable Command palette. Closed-world only: the user must pick from the
 * list; arbitrary text entry is not supported.
 *
 * `ConfigField` routes here when `schema.searchable === true`.
 */
export function SearchableSelect({
  'aria-invalid': ariaInvalid,
  'aria-label': ariaLabel,
  className,
  customItemLabel,
  onCustomItem,
  value,
  onChange,
  options,
  placeholder = 'Search…',
  searchPlaceholder,
  emptyMessage = 'No results found.',
  clearLabel
}: {
  'aria-invalid'?: boolean
  'aria-label'?: string
  className?: string
  /** Footer row that hands off to a free-text editor instead of choosing. */
  customItemLabel?: string
  onCustomItem?: () => void
  value: string
  onChange: (value: string) => void
  options: string[]
  placeholder?: string
  searchPlaceholder?: string
  emptyMessage?: string
  /** When set, prepends a "clear" item that sets the value to ''.
   *  Matches the existing <Select> pattern of EMPTY_SELECT_VALUE + "(none)". */
  clearLabel?: string
}) {
  const [open, setOpen] = useState(false)
  const triggerRef = useRef<HTMLButtonElement>(null)

  const handleSelect = useCallback(
    (selected: string) => {
      onChange(selected)
      setOpen(false)
    },
    [onChange]
  )

  const displayValue = value !== '' && value !== undefined ? value : placeholder

  return (
    <Popover onOpenChange={setOpen} open={open}>
      <PopoverTrigger asChild>
        <button
          aria-expanded={open}
          aria-haspopup="listbox"
          aria-invalid={ariaInvalid}
          aria-label={ariaLabel}
          className={cn(
            controlVariants(),
            'flex items-center justify-between gap-2 whitespace-nowrap',
            'min-w-44',
            className,
            !value && 'text-muted-foreground'
          )}
          data-slot="searchable-select-trigger"
          ref={triggerRef}
          role="combobox"
          type="button"
        >
          <span className="truncate">{displayValue}</span>
          <Codicon className="shrink-0 opacity-60" name={open ? 'chevron-up' : 'chevron-down'} size="1rem" />
        </button>
      </PopoverTrigger>
      {/* min-w, not w: the trigger shrink-wraps to its current value inside the
          settings grid, so a width pinned to it clipped every IANA row after
          "Africa/A…". The popover keeps its own width and only grows to cover a
          trigger wider than that. */}
      <PopoverContent align="start" className="min-w-(--radix-popover-trigger-width)" variant="menu">
        <Command filter={rankSearchOption} variant="menu">
          <CommandInput autoFocus placeholder={searchPlaceholder ?? placeholder} />
          <CommandList>
            <CommandEmpty>{emptyMessage}</CommandEmpty>
            <CommandGroup>
              {clearLabel && (
                <CommandItem onSelect={() => handleSelect('')} value={clearLabel}>
                  <span className="truncate">{clearLabel}</span>
                  <CommandItemCheck checked={value === ''} />
                </CommandItem>
              )}
              {options.map(option => (
                <CommandItem key={option} onSelect={() => handleSelect(option)} value={option}>
                  <span className="truncate">{option}</span>
                  <CommandItemCheck checked={option === value} />
                </CommandItem>
              ))}
              {customItemLabel && (
                <CommandItem
                  onSelect={() => {
                    setOpen(false)
                    onCustomItem?.()
                  }}
                  value="__custom__"
                >
                  <span className="inline-flex items-center gap-1.5 text-muted-foreground">
                    <Codicon name="add" />
                    {customItemLabel}
                  </span>
                </CommandItem>
              )}
            </CommandGroup>
          </CommandList>
        </Command>
      </PopoverContent>
    </Popover>
  )
}
