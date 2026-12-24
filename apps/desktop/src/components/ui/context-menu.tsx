import { ContextMenu as ContextMenuPrimitive } from 'radix-ui'
import * as React from 'react'

import { Codicon } from '@/components/ui/codicon'
import { DialogPortalContainerContext, usePopoverPortalContainer } from '@/components/ui/dialog-portal-context'
import {
  MenuBackdropScrim,
  MenuModalContext,
  ScrimSessionContext,
  useHideSiblingsFromScreenReaders,
  useReclaimScrimFocus,
  useScrimModalMode,
  useScrimSession,
  wrapScrimMenuSelect
} from '@/components/ui/menu-scrim'
import { useWindowChromeCollision } from '@/components/ui/window-chrome-collision'
import { cn } from '@/lib/utils'

function ContextMenu({ modal = true, onOpenChange, ...props }: React.ComponentProps<typeof ContextMenuPrimitive.Root>) {
  // Match DropdownMenu: at top level (when no native modal layer is active),
  // use a transparent portal scrim instead of Radix's `modal={true}` body mutations.
  const [open, setOpen] = React.useState(false)
  const scrimSession = useScrimSession()
  const insideDialog = Boolean(React.useContext(DialogPortalContainerContext))
  const useScrim = useScrimModalMode(modal, open, insideDialog)

  const handleOpenChange = (next: boolean) => {
    if (next) {
      scrimSession.markOpen()
    } else {
      scrimSession.markClosed()
    }

    setOpen(next)
    onOpenChange?.(next)
  }

  return (
    <ScrimSessionContext.Provider value={useScrim ? scrimSession : null}>
      <MenuModalContext.Provider value={useScrim}>
        <ContextMenuPrimitive.Root
          data-slot="context-menu"
          modal={useScrim ? false : modal}
          onOpenChange={handleOpenChange}
          {...props}
        />
      </MenuModalContext.Provider>
    </ScrimSessionContext.Provider>
  )
}

function ContextMenuPortal({ ...props }: React.ComponentProps<typeof ContextMenuPrimitive.Portal>) {
  return <ContextMenuPrimitive.Portal data-slot="context-menu-portal" {...props} />
}

/** Coordinator marker that survives Radix `asChild` Slot merges.
 * `data-slot` is overwritten when the child sets its own `data-slot`
 * (status bar footer); this attribute is not. */
export const HERMES_CONTEXT_MENU_TRIGGER_ATTR = 'data-hermes-context-menu-trigger'

function ContextMenuTrigger({ ...props }: React.ComponentProps<typeof ContextMenuPrimitive.Trigger>) {
  return (
    <ContextMenuPrimitive.Trigger data-slot="context-menu-trigger" {...props} data-hermes-context-menu-trigger="" />
  )
}

function ContextMenuGroup({ ...props }: React.ComponentProps<typeof ContextMenuPrimitive.Group>) {
  return <ContextMenuPrimitive.Group data-slot="context-menu-group" {...props} />
}

function ContextMenuContent({
  className,
  collisionPadding = 0,
  onFocusOutside,
  onKeyDown,
  ref,
  ...props
}: React.ComponentProps<typeof ContextMenuPrimitive.Content>) {
  const container = usePopoverPortalContainer()
  const modalScrim = React.useContext(MenuModalContext)
  const [contentNode, setContentNode] = React.useState<HTMLDivElement | null>(null)
  // A right-click near the window top must not open the menu under the window controls.
  const chrome = useWindowChromeCollision(collisionPadding, ref)
  const chromeRef = chrome.ref
  const attachRef = React.useCallback(
    (node: HTMLDivElement | null) => {
      setContentNode(node)

      if (typeof chromeRef === 'function') {
        chromeRef(node)
      } else if (chromeRef) {
        ;(chromeRef as React.MutableRefObject<HTMLDivElement | null>).current = node
      }
    },
    [chromeRef]
  )

  useHideSiblingsFromScreenReaders(modalScrim, contentNode)
  useReclaimScrimFocus(modalScrim, contentNode)

  return (
    <>
      {modalScrim && (
        <ContextMenuPrimitive.Portal container={container}>
          <MenuBackdropScrim className="z-[calc(var(--z-modal-popover)-1)]" />
        </ContextMenuPrimitive.Portal>
      )}
      <ContextMenuPrimitive.Portal container={container}>
        <ContextMenuPrimitive.Content
        className={cn(
          modalScrim ? 'z-(--z-modal-popover)' : 'z-50',
          'max-h-(--radix-context-menu-content-available-height) min-w-36 origin-(--radix-context-menu-content-transform-origin) overflow-x-hidden overflow-y-auto rounded-lg border border-(--ui-stroke-secondary) bg-[color-mix(in_srgb,var(--ui-bg-elevated)_96%,transparent)] p-1 text-[length:var(--conversation-text-font-size)] text-popover-foreground shadow-md backdrop-blur-md data-[side=bottom]:slide-in-from-top-1 data-[side=left]:slide-in-from-right-1 data-[side=right]:slide-in-from-left-1 data-[side=top]:slide-in-from-bottom-1 data-[state=closed]:animate-out data-[state=closed]:fade-out-0 data-[state=closed]:zoom-out-95 data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95',
          className
        )}
        collisionPadding={chrome.collisionPadding}
        data-slot="context-menu-content"
        onFocusOutside={event => {
          onFocusOutside?.(event)

          if (modalScrim) {
            event.preventDefault()
          }
        }}
        onKeyDown={event => {
          if (modalScrim && event.key === 'Tab') {
            event.preventDefault()
          }

          onKeyDown?.(event)
        }}
        ref={attachRef}
        {...props}
      />
      </ContextMenuPrimitive.Portal>
    </>
  )
}

function ContextMenuItem({
  className,
  inset,
  onSelect,
  variant = 'default',
  ...props
}: React.ComponentProps<typeof ContextMenuPrimitive.Item> & {
  inset?: boolean
  variant?: 'default' | 'destructive'
}) {
  const scrimSession = React.useContext(ScrimSessionContext)

  return (
    <ContextMenuPrimitive.Item
      className={cn(
        "relative flex cursor-default items-center gap-2 rounded-md px-2 py-1 text-xs focus-visible:outline-hidden select-none focus:bg-(--ui-control-active-background) focus:text-foreground data-[disabled]:pointer-events-none data-[disabled]:opacity-50 data-[inset]:pl-7 data-[variant=destructive]:text-destructive data-[variant=destructive]:focus:bg-destructive/10 data-[variant=destructive]:focus:text-destructive dark:data-[variant=destructive]:focus:bg-destructive/20 [&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-3.5 [&_svg:not([class*='text-'])]:text-(--ui-text-tertiary) data-[variant=destructive]:*:[svg]:text-destructive!",
        className
      )}
      data-inset={inset}
      data-slot="context-menu-item"
      data-variant={variant}
      onSelect={wrapScrimMenuSelect(scrimSession, onSelect)}
      {...props}
    />
  )
}

function ContextMenuCheckboxItem({
  className,
  children,
  checked,
  onSelect,
  ...props
}: React.ComponentProps<typeof ContextMenuPrimitive.CheckboxItem>) {
  const scrimSession = React.useContext(ScrimSessionContext)

  return (
    <ContextMenuPrimitive.CheckboxItem
      checked={checked}
      className={cn(
        "relative flex cursor-default items-center gap-2 rounded-md px-2 py-1 text-xs focus-visible:outline-hidden select-none focus:bg-(--ui-control-active-background) focus:text-foreground data-[disabled]:pointer-events-none data-[disabled]:opacity-50 [&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-3.5",
        className
      )}
      data-slot="context-menu-checkbox-item"
      onSelect={wrapScrimMenuSelect(scrimSession, onSelect)}
      {...props}
    >
      {children}
      <ContextMenuPrimitive.ItemIndicator className="ml-auto flex items-center pl-2 text-foreground">
        <Codicon name="check" size="0.75rem" />
      </ContextMenuPrimitive.ItemIndicator>
    </ContextMenuPrimitive.CheckboxItem>
  )
}

function ContextMenuLabel({
  className,
  inset,
  ...props
}: React.ComponentProps<typeof ContextMenuPrimitive.Label> & {
  inset?: boolean
}) {
  return (
    <ContextMenuPrimitive.Label
      className={cn('px-2 py-1 text-xs font-medium text-(--ui-text-tertiary) data-[inset]:pl-7', className)}
      data-inset={inset}
      data-slot="context-menu-label"
      {...props}
    />
  )
}

function ContextMenuSeparator({ className, ...props }: React.ComponentProps<typeof ContextMenuPrimitive.Separator>) {
  return (
    <ContextMenuPrimitive.Separator
      className={cn('-mx-1 my-1 h-px bg-(--ui-stroke-tertiary)', className)}
      data-slot="context-menu-separator"
      {...props}
    />
  )
}

function ContextMenuSub({ ...props }: React.ComponentProps<typeof ContextMenuPrimitive.Sub>) {
  return <ContextMenuPrimitive.Sub data-slot="context-menu-sub" {...props} />
}

function ContextMenuSubTrigger({
  className,
  inset,
  children,
  ...props
}: React.ComponentProps<typeof ContextMenuPrimitive.SubTrigger> & {
  inset?: boolean
}) {
  return (
    <ContextMenuPrimitive.SubTrigger
      className={cn(
        "flex cursor-default items-center gap-2 rounded-md px-2 py-1 text-xs focus-visible:outline-hidden select-none focus:bg-(--ui-control-active-background) focus:text-foreground data-[inset]:pl-7 data-[state=open]:bg-(--ui-control-active-background) data-[state=open]:text-foreground [&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-3.5 [&_svg:not([class*='text-'])]:text-(--ui-text-tertiary)",
        className
      )}
      data-inset={inset}
      data-slot="context-menu-sub-trigger"
      {...props}
    >
      {children}
      <Codicon className="ml-auto text-(--ui-text-tertiary)" name="chevron-right" size="1rem" />
    </ContextMenuPrimitive.SubTrigger>
  )
}

function ContextMenuSubContent({
  className,
  collisionPadding = 8,
  ref,
  style,
  ...props
}: React.ComponentProps<typeof ContextMenuPrimitive.SubContent>) {
  const container = usePopoverPortalContainer()
  const modalScrim = React.useContext(MenuModalContext)
  const chrome = useWindowChromeCollision(collisionPadding, ref)

  return (
    // Portal the submenu out of the parent Content so it escapes that Content's
    // `overflow` clip — without this a submenu opening from a scrollable /
    // overflow-hidden menu gets visually cut off at the parent's edges. Radix
    // Popper still anchors it to the SubTrigger, so portaling is safe. Mirrors
    // DropdownMenuSubContent.
    <ContextMenuPrimitive.Portal container={container}>
      <ContextMenuPrimitive.SubContent
        className={cn(
          // `max-h-80` (not the Radix available-height var, which is published
          // only on Content) so a long submenu scrolls instead of collapsing.
          'dt-portal-scrollbar max-h-80 min-w-36 origin-(--radix-context-menu-content-transform-origin) overflow-y-auto rounded-lg border border-(--ui-stroke-secondary) bg-[color-mix(in_srgb,var(--ui-bg-elevated)_96%,transparent)] p-1 text-[length:var(--conversation-text-font-size)] text-popover-foreground shadow-md backdrop-blur-md data-[side=bottom]:slide-in-from-top-1 data-[side=left]:slide-in-from-right-1 data-[side=right]:slide-in-from-left-1 data-[side=top]:slide-in-from-bottom-1 data-[state=closed]:animate-out data-[state=closed]:fade-out-0 data-[state=closed]:zoom-out-95 data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95',
          // Sharing the parent's container (or riding above MenuBackdropScrim)
          // means stepping onto the modal-popover rung.
          container || modalScrim ? 'z-(--z-modal-popover)' : 'z-50',
          className
        )}
        collisionPadding={chrome.collisionPadding}
        data-slot="context-menu-sub-content"
        ref={chrome.ref}
        style={{ ...(container ? { pointerEvents: 'auto' } : null), ...style }}
        {...props}
      />
    </ContextMenuPrimitive.Portal>
  )
}

export {
  ContextMenu,
  ContextMenuCheckboxItem,
  ContextMenuContent,
  ContextMenuGroup,
  ContextMenuItem,
  ContextMenuLabel,
  ContextMenuPortal,
  ContextMenuSeparator,
  ContextMenuSub,
  ContextMenuSubContent,
  ContextMenuSubTrigger,
  ContextMenuTrigger
}
