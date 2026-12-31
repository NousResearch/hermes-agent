import { Command as CommandPrimitive, useCommandState } from 'cmdk'
import * as React from 'react'

import { Codicon } from '@/components/ui/codicon'
import { usePointerQuiet } from '@/components/ui/keyboard-first'
import { menuItemClass } from '@/components/ui/menu'
import { useI18n } from '@/i18n'
import { SearchIcon } from '@/lib/icons'
import { cn } from '@/lib/utils'

type CommandVariant = 'default' | 'menu'

// `default` is the palette look (command palette, model/session pickers).
// `menu` is a picker list inside `<PopoverContent variant="menu">`: the parts
// read the DropdownMenu/Select rows, so a combobox looks like every other menu.
const CommandVariantContext = React.createContext<CommandVariant>('default')

interface CommandIds {
  activeId?: string
  listId?: string
}

/** The ids of the list and of its highlighted row, read from the page after each change. cmdk makes both itself
 *  (an `id` passed to its parts is overwritten), and the active id it publishes on its own input moves only with
 *  the arrow keys: a list that just opened or was just filtered shows a row Enter takes that it never names. */
function useCommandIds(root: () => Element | null | undefined): CommandIds {
  const value = useCommandState(state => state.value)
  const search = useCommandState(state => state.search)
  const count = useCommandState(state => state.filtered.count)
  const [ids, setIds] = React.useState<CommandIds>({})
  const rootRef = React.useRef(root)

  React.useLayoutEffect(() => {
    rootRef.current = root
  })

  React.useLayoutEffect(() => {
    const command = rootRef.current()
    const activeId = command?.querySelector('[cmdk-item][aria-selected="true"]')?.id
    const listId = command?.querySelector('[cmdk-list]')?.id

    setIds(current => (current.activeId === activeId && current.listId === listId ? current : { activeId, listId }))
  }, [count, search, value])

  return ids
}

/** For a text field that drives a `<Command>` from outside it: reports the ids the field has to name. */
function CommandIdsReporter({
  onChange,
  root
}: {
  onChange: (ids: CommandIds) => void
  root: React.RefObject<HTMLElement | null>
}) {
  const ids = useCommandIds(() => root.current)

  React.useLayoutEffect(() => onChange(ids), [ids, onChange])

  return null
}

function Command({
  className,
  variant = 'default',
  ...props
}: React.ComponentProps<typeof CommandPrimitive> & { variant?: CommandVariant }) {
  return (
    <CommandVariantContext.Provider value={variant}>
      <CommandPrimitive
        className={cn(
          'flex h-full w-full flex-col overflow-hidden text-popover-foreground',
          variant === 'menu' ? 'bg-transparent' : 'rounded-md bg-popover',
          className
        )}
        data-slot="command"
        {...props}
      />
    </CommandVariantContext.Provider>
  )
}

interface CommandInputProps extends React.ComponentProps<typeof CommandPrimitive.Input> {
  /** Inline trailing slot, rendered on the right of the search row. */
  right?: React.ReactNode
}

function CommandInput({ className, right, ...props }: CommandInputProps) {
  const variant = React.useContext(CommandVariantContext)
  const wrapperRef = React.useRef<HTMLDivElement>(null)
  const { activeId } = useCommandIds(() => wrapperRef.current?.closest('[cmdk-root]'))

  // cmdk names its input after a label element that is empty unless `<Command label>` is given, which leaves the
  // field with no name at all. Rendering the input ourselves (`asChild`) keeps cmdk's wiring and lets the caller's
  // own label, else the placeholder, name it.
  const field = (inputClass: string) => (
    <CommandPrimitive.Input asChild className={cn(inputClass, className)} data-slot="command-input" {...props}>
      <input
        aria-activedescendant={activeId}
        aria-label={props['aria-label'] ?? props.placeholder}
        aria-labelledby={props['aria-labelledby']}
        spellCheck={props.spellCheck ?? false}
      />
    </CommandPrimitive.Input>
  )

  if (variant === 'menu') {
    // Same row as DropdownMenuSearch + its hairline: no icon, no box.
    return (
      <div
        className="mb-1 flex items-center gap-2 border-b border-(--ui-stroke-tertiary) px-2 py-1.5 has-[>input:focus]:border-ring"
        data-slot="command-input-wrapper"
        ref={wrapperRef}
      >
        {field(
          'h-4 w-full bg-transparent text-xs leading-none text-foreground focus:outline-hidden forced-colors:focus:-outline-offset-2 placeholder:text-(--ui-text-tertiary) disabled:cursor-not-allowed disabled:opacity-50'
        )}
        {right}
      </div>
    )
  }

  return (
    <div
      className="flex h-11 items-center gap-2 border-b border-border px-3 has-[>input:focus]:border-ring"
      data-slot="command-input-wrapper"
      ref={wrapperRef}
    >
      <SearchIcon className="size-4 shrink-0 text-muted-foreground" />
      {field(
        'flex h-10 w-full rounded-md bg-transparent py-3 text-sm focus:outline-hidden forced-colors:focus:-outline-offset-2 placeholder:text-muted-foreground disabled:cursor-not-allowed disabled:opacity-50'
      )}
      {right}
    </div>
  )
}

function CommandList({ className, label, ...props }: React.ComponentProps<typeof CommandPrimitive.List>) {
  const variant = React.useContext(CommandVariantContext)
  // cmdk names every list "Suggestions" unless told otherwise.
  const suggestions = useI18n().t.common.suggestions
  // cmdk selects on pointer-enter, so a list that opens under a parked cursor —
  // or re-flows under one as the query narrows — hands the selection to
  // whatever row slid beneath the mouse, and Enter commits THAT. Inert until
  // the pointer actually moves (see usePointerQuiet).
  const pointerQuiet = usePointerQuiet()

  return (
    <CommandPrimitive.List
      className={cn(
        'overflow-y-auto overflow-x-hidden',
        variant === 'menu' ? 'dt-portal-scrollbar max-h-72' : 'max-h-100',
        pointerQuiet && 'pointer-events-none',
        className
      )}
      data-slot="command-list"
      label={label ?? suggestions}
      {...props}
    />
  )
}

function CommandEmpty({ className, ...props }: React.ComponentProps<typeof CommandPrimitive.Empty>) {
  const variant = React.useContext(CommandVariantContext)

  return (
    <CommandPrimitive.Empty
      className={cn(
        variant === 'menu'
          ? 'px-2 py-3 text-center text-xs text-(--ui-text-tertiary)'
          : 'py-6 text-center text-sm text-muted-foreground',
        className
      )}
      data-slot="command-empty"
      {...props}
    />
  )
}

function CommandGroup({ className, ...props }: React.ComponentProps<typeof CommandPrimitive.Group>) {
  const variant = React.useContext(CommandVariantContext)

  return (
    <CommandPrimitive.Group
      className={cn(
        'overflow-hidden text-foreground **:[[cmdk-group-heading]]:sticky **:[[cmdk-group-heading]]:top-0 **:[[cmdk-group-heading]]:z-10',
        variant === 'menu'
          ? // menuLabelClass, spelled out so Tailwind can see it.
            'p-0 **:[[cmdk-group-heading]]:bg-(--ui-bg-elevated) **:[[cmdk-group-heading]]:px-2 **:[[cmdk-group-heading]]:py-1 **:[[cmdk-group-heading]]:text-xs **:[[cmdk-group-heading]]:font-medium **:[[cmdk-group-heading]]:text-(--ui-text-tertiary)'
          : 'p-1 **:[[cmdk-group-heading]]:bg-popover **:[[cmdk-group-heading]]:px-2 **:[[cmdk-group-heading]]:py-1.5 **:[[cmdk-group-heading]]:text-xs **:[[cmdk-group-heading]]:font-medium **:[[cmdk-group-heading]]:text-muted-foreground',
        className
      )}
      data-slot="command-group"
      {...props}
    />
  )
}

function CommandSeparator({ className, ...props }: React.ComponentProps<typeof CommandPrimitive.Separator>) {
  const variant = React.useContext(CommandVariantContext)

  return (
    <CommandPrimitive.Separator
      className={cn('-mx-1 h-px', variant === 'menu' ? 'my-1 bg-(--ui-stroke-tertiary)' : 'bg-border', className)}
      data-slot="command-separator"
      {...props}
    />
  )
}

interface CommandItemProps extends React.ComponentProps<typeof CommandPrimitive.Item> {
  /** The row is the field's current value (it wears `CommandItemCheck`). `aria-selected` is taken: cmdk uses it
   *  for the highlighted row. */
  checked?: boolean
}

function CommandItem({ checked, className, ...props }: CommandItemProps) {
  const variant = React.useContext(CommandVariantContext)

  return (
    <CommandPrimitive.Item
      aria-checked={checked || undefined}
      className={cn(
        variant === 'menu'
          ? cn(
              menuItemClass,
              'cursor-pointer data-[selected=true]:bg-(--ui-control-active-background) data-[selected=true]:text-foreground'
            )
          : 'relative flex cursor-default select-none items-center gap-2 rounded-sm px-2 py-1.5 text-sm outline-none data-[selected=true]:bg-accent data-[selected=true]:text-accent-foreground',
        'data-[selected=true]:outline-hidden forced-colors:data-[selected=true]:-outline-offset-2 data-[disabled=true]:pointer-events-none data-[disabled=true]:opacity-50',
        className
      )}
      data-slot="command-item"
      {...props}
    />
  )
}

/** The trailing check a menu row wears when it's the current value — same glyph and spot as DropdownMenu/Select. */
function CommandItemCheck({ checked }: { checked: boolean }) {
  return checked ? <Codicon className="ml-auto pl-2 text-foreground" name="check" size="0.75rem" /> : null
}

function CommandShortcut({ className, ...props }: React.ComponentProps<'span'>) {
  return (
    <span
      className={cn('ml-auto text-xs tracking-widest text-muted-foreground', className)}
      data-slot="command-shortcut"
      {...props}
    />
  )
}

export {
  Command,
  CommandEmpty,
  CommandGroup,
  type CommandIds,
  CommandIdsReporter,
  CommandInput,
  CommandItem,
  CommandItemCheck,
  CommandList,
  CommandSeparator,
  CommandShortcut
}
