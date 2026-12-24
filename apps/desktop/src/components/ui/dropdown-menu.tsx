import { DropdownMenu as DropdownMenuPrimitive } from 'radix-ui'
import * as React from 'react'

import { Codicon } from '@/components/ui/codicon'
import { DialogPortalContainerContext, usePopoverPortalContainer } from '@/components/ui/dialog-portal-context'
import {
  menuItemClass,
  menuItemFocusClass,
  menuLabelClass,
  menuMotionClass,
  menuSurfaceClass
} from '@/components/ui/menu'
import {
  MenuBackdropScrim,
  MenuHostedContainerContext,
  MenuModalContext,
  ScrimSessionContext,
  useHideSiblingsFromScreenReaders,
  useReclaimScrimFocus,
  useScrimModalMode,
  useScrimSession,
  wrapScrimMenuSelect
} from '@/components/ui/menu-scrim'
import { useWindowChromeCollisionPadding } from '@/components/ui/window-chrome-collision'
import { layoutRect, layoutViewport, onBrowserZoomSettled } from '@/lib/browser-zoom'
import { cn } from '@/lib/utils'

// Shared class tokens for edge-to-edge menus (use with `p-0` content): rows go
// full-width, square, and compact so the highlight spans the whole surface.
// Reuse these instead of re-deriving per menu so every searchable/compact menu
// reads identically.
export const dropdownMenuRow = 'gap-2 rounded-none px-2.5 py-1 text-xs'
export const dropdownMenuSectionLabel =
  'px-2.5 pt-1 pb-0.5 text-[0.625rem] font-medium uppercase tracking-wide text-(--ui-text-secondary)'

// Keys that must reach Radix's menu handler (navigation/close). Everything else
// is a filter keystroke and is stopped so the menu's typeahead doesn't hijack it.
const DROPDOWN_NAV_KEYS = new Set(['ArrowDown', 'ArrowUp', 'Enter', 'Escape', 'Tab'])

// Radix highlights a row by FOCUSING it on hover (MenuItemImpl's pointermove
// calls item.focus()). In a menu with a DropdownMenuSearch, that pulls the
// caret out of the field mid-word (#53980). So while the field holds focus,
// rows cancel the pointermove (Radix skips its handler when the event is
// defaultPrevented) and set `data-highlighted` themselves. Once focus is
// elsewhere, e.g. arrowed onto a row, Radix hover applies as usual.
function searchHoldsFocus(row: HTMLElement): boolean {
  const active = row.ownerDocument.activeElement

  return Boolean(
    active?.closest('[data-slot="dropdown-menu-search"]') && row.closest('[role="menu"]')?.contains(active)
  )
}

const searchHoverClass = 'data-[highlighted]:bg-(--ui-control-active-background) data-[highlighted]:text-foreground'

type RowPointerHandlers = Pick<React.HTMLAttributes<HTMLDivElement>, 'onPointerLeave' | 'onPointerMove'>

function useSearchSafeHover(
  { onPointerLeave, onPointerMove }: RowPointerHandlers,
  { enter, leave }: { enter?: () => void; leave?: () => void } = {}
) {
  const [hovered, setHovered] = React.useState(false)

  return {
    ...(hovered ? { 'data-highlighted': '' } : {}),
    onPointerLeave: (event: React.PointerEvent<HTMLDivElement>) => {
      onPointerLeave?.(event)

      if (event.defaultPrevented || event.pointerType !== 'mouse') {
        return
      }

      setHovered(false)

      // Radix's leave handler focuses the menu surface: same theft.
      if (searchHoldsFocus(event.currentTarget)) {
        event.preventDefault()
        leave?.()
      }
    },
    onPointerMove: (event: React.PointerEvent<HTMLDivElement>) => {
      onPointerMove?.(event)

      if (event.defaultPrevented || event.pointerType !== 'mouse') {
        return
      }

      const held = searchHoldsFocus(event.currentTarget)

      setHovered(held)

      if (held) {
        event.preventDefault()
        enter?.()
      }
    }
  }
}

// Cancelling the pointermove also skips Radix's submenu hover-open, and Radix
// closes an open submenu only when focus moves to another row, which no longer
// happens. The menu re-creates both with Radix's delay as the travel grace:
// one hover-opened submenu at a time, closed when another row is hovered
// unless the pointer reaches the submenu first.
const SUBMENU_HOVER_DELAY_MS = 100

type SetSubOpen = (open: boolean) => void

function createHoverSubmenus() {
  let current: SetSubOpen | null = null
  let pending: SetSubOpen | null = null
  let openTimer = 0
  let closeTimer = 0

  const cancelOpen = () => {
    window.clearTimeout(openTimer)
    pending = null
  }

  const keep = () => {
    window.clearTimeout(closeTimer)
    closeTimer = 0
  }

  return {
    cancelOpen,
    cancelOpenOf: (setOpen: SetSubOpen) => {
      if (pending === setOpen) {
        cancelOpen()
      }
    },
    dispose: () => {
      cancelOpen()
      keep()
    },
    enterSub: (setOpen: SetSubOpen, open: boolean) => {
      keep()

      if (open) {
        cancelOpen()
        current = setOpen

        return
      }

      if (pending === setOpen) {
        return
      }

      cancelOpen()
      pending = setOpen
      openTimer = window.setTimeout(() => {
        pending = null

        if (current !== setOpen) {
          current?.(false)
        }

        current = setOpen
        setOpen(true)
      }, SUBMENU_HOVER_DELAY_MS)
    },
    enterRow: () => {
      cancelOpen()

      if (current && !closeTimer) {
        closeTimer = window.setTimeout(() => {
          closeTimer = 0
          current?.(false)
          current = null
        }, SUBMENU_HOVER_DELAY_MS)
      }
    },
    keep
  }
}

const HoverSubmenusContext = React.createContext<ReturnType<typeof createHoverSubmenus> | null>(null)
const SubOpenContext = React.createContext<{ open: boolean; setOpen: SetSubOpen } | null>(null)
// The parent Content's resolved portal target (dialog content or an explicit
// portalContainer), so its submenus portal into the same node.
const MenuPortalContainerContext = React.createContext<HTMLElement | undefined>(undefined)

function useRowSearchHover(props: RowPointerHandlers) {
  const hoverSubmenus = React.useContext(HoverSubmenusContext)

  return useSearchSafeHover(props, { enter: () => hoverSubmenus?.enterRow() })
}

function DropdownMenu({
  modal = true,
  onOpenChange,
  open,
  portalContainer,
  ...props
}: React.ComponentProps<typeof DropdownMenuPrimitive.Root> & {
  /** Optional explicit portal destination (e.g. a dialog node passed by
   *  `AppContextMenu`, which lives outside `DialogPortalContainerContext`) so
   *  the root decides native modal lock vs scrim from the same target as content. */
  portalContainer?: HTMLElement | null
}) {
  const [contentHosted, setContentHosted] = React.useState(false)
  const scrimSession = useScrimSession()
  const inContext = React.useContext(DialogPortalContainerContext) !== null
  const inExplicitHost = Boolean(portalContainer && (typeof document === 'undefined' || portalContainer !== document.body))
  const useScrim = useScrimModalMode(modal, open, inContext || inExplicitHost || contentHosted)

  const handleOpenChange = (next: boolean) => {
    if (next) {
      scrimSession.markOpen()
    } else {
      scrimSession.markClosed()
    }

    onOpenChange?.(next)
  }

  return (
    <MenuHostedContainerContext.Provider value={setContentHosted}>
      <ScrimSessionContext.Provider value={useScrim ? scrimSession : null}>
        <MenuModalContext.Provider value={useScrim}>
          <DropdownMenuPrimitive.Root
            data-slot="dropdown-menu"
            modal={useScrim ? false : modal}
            onOpenChange={handleOpenChange}
            open={open}
            {...props}
          />
        </MenuModalContext.Provider>
      </ScrimSessionContext.Provider>
    </MenuHostedContainerContext.Provider>
  )
}

function DropdownMenuPortal({ ...props }: React.ComponentProps<typeof DropdownMenuPrimitive.Portal>) {
  return <DropdownMenuPrimitive.Portal data-slot="dropdown-menu-portal" {...props} />
}

function DropdownMenuTrigger({ ...props }: React.ComponentProps<typeof DropdownMenuPrimitive.Trigger>) {
  return <DropdownMenuPrimitive.Trigger data-slot="dropdown-menu-trigger" {...props} />
}

/**
 * Borderless filter input for a searchable dropdown. Autofocuses, keeps the
 * menu's typeahead from eating keystrokes, and still lets arrow/enter/escape
 * drive the list. Drop it in as the first child of a `DropdownMenuContent`.
 */
function DropdownMenuSearch({
  className,
  onChange,
  onKeyDown,
  onValueChange,
  ...props
}: Omit<React.ComponentProps<'input'>, 'type'> & {
  onValueChange?: (value: string) => void
}) {
  const hoverSubmenus = React.useContext(HoverSubmenusContext)

  return (
    <div
      className="px-2.5 py-1.5 has-[>input:focus]:shadow-[inset_0_-1px_0_var(--color-ring)]"
      data-slot="dropdown-menu-search"
    >
      <input
        autoFocus
        className={cn(
          'h-4 w-full bg-transparent text-xs leading-none text-foreground placeholder:text-(--ui-text-tertiary) focus:outline-hidden',
          className
        )}
        onChange={event => {
          onChange?.(event)
          onValueChange?.(event.target.value)
        }}
        onKeyDown={event => {
          if (!DROPDOWN_NAV_KEYS.has(event.key)) {
            event.stopPropagation()
          }

          // Radix focuses a submenu that opens after a keypress; a hover-open
          // still pending while the user types would take the caret with it.
          hoverSubmenus?.cancelOpen()

          onKeyDown?.(event)
        }}
        // Search fields here filter ids, slugs, and model names — dictionary
        // squiggles under them are noise (matching the composer/settings
        // inputs, which already disable spellcheck).
        spellCheck={false}
        type="text"
        {...props}
      />
    </div>
  )
}

function isModelPickerPortal(target: EventTarget | null): boolean {
  return target instanceof Element && Boolean(target.closest('[data-model-picker-portal="true"]'))
}

type CollisionPadding = React.ComponentProps<typeof DropdownMenuPrimitive.Content>['collisionPadding']

function resolveHorizontalPadding(padding: CollisionPadding): { left: number; right: number } {
  if (typeof padding === 'number') {
    return { left: padding, right: padding }
  }

  return { left: padding?.left ?? 0, right: padding?.right ?? 0 }
}

/** Horizontal CSS offset (layout px) to keep a popper inside `[padding.left, viewportWidth - padding.right]`.
 *  Radix Popper never cross-axis-shifts `side="right"|"left"` submenus, so on narrow viewports where
 *  neither side of the parent menu fits, the submenu hangs off-screen unless clamped here (#166427). */
function clampHorizontalShift(
  box: { left: number; right: number; width: number },
  viewportWidth: number,
  padding: { left: number; right: number }
): number {
  const minLeft = padding.left
  const maxRight = viewportWidth - padding.right
  const available = maxRight - minLeft

  if (available <= 0) {
    return 0
  }

  if (box.width >= available) {
    return minLeft - box.left
  }

  if (box.right > maxRight) {
    return maxRight - box.right
  }

  if (box.left < minLeft) {
    return minLeft - box.left
  }

  return 0
}

function useComposedElementRef(
  externalRef: React.Ref<HTMLDivElement> | undefined,
  onNode: (node: HTMLDivElement | null) => void
) {
  return React.useCallback(
    (node: HTMLDivElement | null) => {
      onNode(node)

      if (typeof externalRef === 'function') {
        const cleanup = externalRef(node)

        if (typeof cleanup === 'function') {
          return () => {
            onNode(null)
            cleanup()
          }
        }
      } else if (externalRef) {
        externalRef.current = node
      }
    },
    [externalRef, onNode]
  )
}

function hasRunningTransformTransition(element: HTMLElement): boolean {
  if (typeof element.getAnimations !== 'function') {
    return false
  }

  return element.getAnimations().some(
    animation =>
      animation.playState === 'running' &&
      'transitionProperty' in animation &&
      (animation as CSSTransition).transitionProperty === 'transform'
  )
}

function useViewportHorizontalClamp(
  node: HTMLDivElement | null,
  collisionPadding: CollisionPadding,
  enabled: boolean,
  callerLeft: React.CSSProperties['left']
) {
  const { left: padLeft, right: padRight } = resolveHorizontalPadding(collisionPadding)

  React.useLayoutEffect(() => {
    if (!enabled || !node) {
      return
    }

    const wrapper = node.parentElement
    const win = node.ownerDocument.defaultView

    if (!wrapper || !win) {
      return
    }

    let clampedShift = false
    let savedLeft = ''
    let appliedLeft: string | null = null
    let clampedWidth = false
    let lastAvailable = -1
    let pendingFrame = 0

    const restoreLeft = () => {
      if (clampedShift && node.style.left === appliedLeft) {
        node.style.left = savedLeft
      }

      clampedShift = false
      appliedLeft = null
    }

    const update = () => {
      // Before Floating UI positions the popper, Radix parks the wrapper at `translate(0, -200%)`.
      // When the wrapper carries a transform transition (under prefers-reduced-motion, elements
      // with a transition utility keep 0.01ms), the first mutation from `-200%` to the real
      // coordinates starts a CSS transition whose initial
      // getBoundingClientRect() is still at x=0, y=-200%; wait for transitionend / the next frame.
      if (wrapper.style.transform.includes('-200%') || hasRunningTransformTransition(wrapper)) {
        return
      }

      const viewportWidth = layoutViewport({ height: win.innerHeight, width: win.innerWidth }, node).width
      const available = viewportWidth - padLeft - padRight

      if (available <= 0) {
        return
      }

      if (clampedWidth && Math.abs(available - lastAvailable) > 0.5) {
        node.style.removeProperty('max-width')
        node.style.removeProperty('min-width')
        clampedWidth = false
      }

      lastAvailable = available

      let box = layoutRect(wrapper)

      if (box.width <= 0) {
        return
      }

      if (box.width > available + 0.5) {
        node.style.maxWidth = `${available}px`
        node.style.minWidth = '0px'
        clampedWidth = true
        box = layoutRect(wrapper)
      }

      const dx = clampHorizontalShift(box, viewportWidth, { left: padLeft, right: padRight })

      if (Math.abs(dx) > 0.5) {
        if (!clampedShift) {
          savedLeft = node.style.left
        }

        const nextLeft = `${dx}px`

        if (node.style.left !== nextLeft) {
          node.style.left = nextLeft
        }

        appliedLeft = node.style.left
        clampedShift = true
      } else if (clampedShift) {
        restoreLeft()
      }
    }

    const scheduleUpdate = () => {
      update()

      if (!pendingFrame) {
        pendingFrame = win.requestAnimationFrame(() => {
          pendingFrame = 0
          update()
        })
      }
    }

    update()

    const mo = new MutationObserver(scheduleUpdate)
    mo.observe(wrapper, { attributeFilter: ['style'], attributes: true })

    const ro = typeof ResizeObserver === 'function' ? new ResizeObserver(update) : null
    ro?.observe(node)
    wrapper.addEventListener('transitionend', update)
    wrapper.addEventListener('transitioncancel', update)
    win.addEventListener('resize', update)
    const unsubscribeZoom = onBrowserZoomSettled(update)

    return () => {
      if (pendingFrame) {
        win.cancelAnimationFrame(pendingFrame)
        pendingFrame = 0
      }

      mo.disconnect()
      ro?.disconnect()
      wrapper.removeEventListener('transitionend', update)
      wrapper.removeEventListener('transitioncancel', update)
      win.removeEventListener('resize', update)
      unsubscribeZoom()
      restoreLeft()

      if (clampedWidth) {
        node.style.removeProperty('max-width')
        node.style.removeProperty('min-width')
      }
    }
  }, [callerLeft, enabled, node, padLeft, padRight])
}

function DropdownMenuContent({
  avoidCollisions,
  className,
  collisionPadding = 8,
  onFocusOutside,
  onInteractOutside,
  onKeyDown,
  onPointerDownOutside,
  portalContainer,
  ref,
  sideOffset = 4,
  sticky = 'always',
  style,
  ...props
}: React.ComponentProps<typeof DropdownMenuPrimitive.Content> & {
  portalContainer?: HTMLElement | null
}) {
  // An explicit target-owned container supports global menus whose component
  // lives outside the dialog's React context. Nested menus still inherit the
  // enclosing dialog; everything else falls back to document.body.
  const container = usePopoverPortalContainer(portalContainer)
  const setHostedContainer = React.useContext(MenuHostedContainerContext)
  const isExplicitNonBody = Boolean(portalContainer && (typeof document === 'undefined' || portalContainer !== document.body))

  React.useLayoutEffect(() => {
    if (!setHostedContainer) {
      return undefined
    }

    setHostedContainer(isExplicitNonBody)

    return () => setHostedContainer(false)
  }, [isExplicitNonBody, setHostedContainer])

  const modalScrim = React.useContext(MenuModalContext)
  const [hoverSubmenus] = React.useState(createHoverSubmenus)
  const [contentNode, setContentNode] = React.useState<HTMLDivElement | null>(null)
  const attachRef = useComposedElementRef(ref, setContentNode)

  useHideSiblingsFromScreenReaders(modalScrim, contentNode)
  useReclaimScrimFocus(modalScrim, contentNode)
  const padding = useWindowChromeCollisionPadding(collisionPadding, contentNode)

  React.useEffect(() => hoverSubmenus.dispose, [hoverSubmenus])
  useViewportHorizontalClamp(contentNode, collisionPadding, avoidCollisions !== false, style?.left)

  return (
    <>
      {modalScrim && (
        <DropdownMenuPrimitive.Portal container={container}>
          <MenuBackdropScrim className="z-[calc(var(--z-modal-popover)-1)]" />
        </DropdownMenuPrimitive.Portal>
      )}
      <DropdownMenuPrimitive.Portal container={container}>
        <MenuPortalContainerContext.Provider value={container}>
        <HoverSubmenusContext.Provider value={hoverSubmenus}>
          <DropdownMenuPrimitive.Content
            avoidCollisions={avoidCollisions}
            className={cn(
              menuSurfaceClass,
              menuMotionClass,
              modalScrim ? 'z-(--z-modal-popover)' : 'z-50',
              'relative max-h-(--radix-dropdown-menu-content-available-height) max-w-[calc(100vw/var(--browser-ui-scale,1)-1rem)] min-w-36 origin-(--radix-dropdown-menu-content-transform-origin) overflow-x-hidden overflow-y-auto [-webkit-app-region:no-drag]',
              className
            )}
            // Keep the menu inside the viewport: Radix flips/shifts away from edges
            // (avoidCollisions defaults on); the padding stops it kissing the edge,
            // and its top stays below the window controls (macOS traffic lights).
            collisionPadding={padding}
            data-slot="dropdown-menu-content"
            onFocusOutside={event => {
              if (isModelPickerPortal(event.target)) {
                event.preventDefault()

                return
              }

              onFocusOutside?.(event)

              if (modalScrim) {
                event.preventDefault()
              }
            }}
            onInteractOutside={event => {
              if (isModelPickerPortal(event.target)) {
                event.preventDefault()

                return
              }

              onInteractOutside?.(event)
            }}
            onKeyDown={event => {
              if (modalScrim && event.key === 'Tab') {
                event.preventDefault()
              }

              onKeyDown?.(event)
            }}
            onPointerDownOutside={event => {
              if (isModelPickerPortal(event.target)) {
                event.preventDefault()

                return
              }

              onPointerDownOutside?.(event)
            }}
            ref={attachRef}
            sideOffset={sideOffset}
            sticky={sticky}
            style={style}
            {...props}
          />
        </HoverSubmenusContext.Provider>
      </MenuPortalContainerContext.Provider>
      </DropdownMenuPrimitive.Portal>
    </>
  )
}

function DropdownMenuGroup({ ...props }: React.ComponentProps<typeof DropdownMenuPrimitive.Group>) {
  return <DropdownMenuPrimitive.Group data-slot="dropdown-menu-group" {...props} />
}

function DropdownMenuItem({
  className,
  inset,
  onSelect,
  variant = 'default',
  ...props
}: React.ComponentProps<typeof DropdownMenuPrimitive.Item> & {
  inset?: boolean
  variant?: 'default' | 'destructive'
}) {
  const hoverProps = useRowSearchHover(props)
  const scrimSession = React.useContext(ScrimSessionContext)

  return (
    <DropdownMenuPrimitive.Item
      className={cn(
        menuItemClass,
        menuItemFocusClass,
        searchHoverClass,
        "data-[disabled]:pointer-events-none data-[disabled]:opacity-50 data-[inset]:pl-7 data-[variant=destructive]:text-destructive data-[variant=destructive]:focus:bg-destructive/10 data-[variant=destructive]:focus:text-destructive dark:data-[variant=destructive]:focus:bg-destructive/20 [&_svg:not([class*='text-'])]:text-(--ui-text-tertiary) data-[variant=destructive]:*:[svg]:text-destructive!",
        className
      )}
      data-inset={inset}
      data-slot="dropdown-menu-item"
      data-variant={variant}
      onSelect={wrapScrimMenuSelect(scrimSession, onSelect)}
      {...props}
      {...hoverProps}
    />
  )
}

function DropdownMenuCheckboxItem({
  className,
  children,
  checked,
  onSelect,
  ...props
}: React.ComponentProps<typeof DropdownMenuPrimitive.CheckboxItem>) {
  const hoverProps = useRowSearchHover(props)
  const scrimSession = React.useContext(ScrimSessionContext)

  return (
    <DropdownMenuPrimitive.CheckboxItem
      checked={checked}
      className={cn(
        menuItemClass,
        menuItemFocusClass,
        searchHoverClass,
        'data-[disabled]:pointer-events-none data-[disabled]:opacity-50',
        className
      )}
      data-slot="dropdown-menu-checkbox-item"
      onSelect={wrapScrimMenuSelect(scrimSession, onSelect)}
      {...props}
      {...hoverProps}
    >
      {children}
      <DropdownMenuPrimitive.ItemIndicator className="ml-auto flex items-center pl-2 text-foreground">
        <Codicon name="check" size="0.75rem" />
      </DropdownMenuPrimitive.ItemIndicator>
    </DropdownMenuPrimitive.CheckboxItem>
  )
}

function DropdownMenuRadioGroup({ ...props }: React.ComponentProps<typeof DropdownMenuPrimitive.RadioGroup>) {
  return <DropdownMenuPrimitive.RadioGroup data-slot="dropdown-menu-radio-group" {...props} />
}

function DropdownMenuRadioItem({
  className,
  children,
  onSelect,
  ...props
}: React.ComponentProps<typeof DropdownMenuPrimitive.RadioItem>) {
  const hoverProps = useRowSearchHover(props)
  const scrimSession = React.useContext(ScrimSessionContext)

  return (
    <DropdownMenuPrimitive.RadioItem
      className={cn(
        menuItemClass,
        menuItemFocusClass,
        searchHoverClass,
        'data-[disabled]:pointer-events-none data-[disabled]:opacity-50',
        className
      )}
      data-slot="dropdown-menu-radio-item"
      onSelect={wrapScrimMenuSelect(scrimSession, onSelect)}
      {...props}
      {...hoverProps}
    >
      {children}
      <DropdownMenuPrimitive.ItemIndicator className="ml-auto flex items-center pl-2 text-foreground">
        <Codicon name="check" size="0.75rem" />
      </DropdownMenuPrimitive.ItemIndicator>
    </DropdownMenuPrimitive.RadioItem>
  )
}

function DropdownMenuLabel({
  className,
  inset,
  ...props
}: React.ComponentProps<typeof DropdownMenuPrimitive.Label> & {
  inset?: boolean
}) {
  return (
    <DropdownMenuPrimitive.Label
      className={cn(menuLabelClass, 'data-[inset]:pl-7', className)}
      data-inset={inset}
      data-slot="dropdown-menu-label"
      {...props}
    />
  )
}

function DropdownMenuSeparator({ className, ...props }: React.ComponentProps<typeof DropdownMenuPrimitive.Separator>) {
  return (
    <DropdownMenuPrimitive.Separator
      className={cn('-mx-1 my-1 h-px bg-(--ui-stroke-tertiary)', className)}
      data-slot="dropdown-menu-separator"
      {...props}
    />
  )
}

function DropdownMenuShortcut({ className, ...props }: React.ComponentProps<'span'>) {
  return (
    <span
      className={cn('ml-auto text-xs tracking-widest text-muted-foreground', className)}
      data-slot="dropdown-menu-shortcut"
      {...props}
    />
  )
}

function DropdownMenuSub({
  defaultOpen = false,
  onOpenChange,
  open: openProp,
  ...props
}: React.ComponentProps<typeof DropdownMenuPrimitive.Sub>) {
  // Owned here (still honouring a controlled `open`) so a sub trigger can
  // hover-open it while a menu search keeps focus; see createHoverSubmenus.
  const [openState, setOpenState] = React.useState(defaultOpen)
  const open = openProp ?? openState
  const onOpenChangeRef = React.useRef(onOpenChange)

  React.useEffect(() => {
    onOpenChangeRef.current = onOpenChange
  })

  const setOpen = React.useCallback((next: boolean) => {
    setOpenState(next)
    onOpenChangeRef.current?.(next)
  }, [])

  const sub = React.useMemo(() => ({ open, setOpen }), [open, setOpen])

  return (
    <SubOpenContext.Provider value={sub}>
      <DropdownMenuPrimitive.Sub data-slot="dropdown-menu-sub" onOpenChange={setOpen} open={open} {...props} />
    </SubOpenContext.Provider>
  )
}

function DropdownMenuSubTrigger({
  className,
  inset,
  hideChevron = false,
  children,
  ...props
}: Omit<React.ComponentProps<typeof DropdownMenuPrimitive.SubTrigger>, 'ref'> & {
  inset?: boolean
  /** Suppress the trailing caret — for triggers that own their right-side affordance. */
  hideChevron?: boolean
}) {
  const sub = React.useContext(SubOpenContext)
  const hoverSubmenus = React.useContext(HoverSubmenusContext)
  const triggerRef = React.useRef<HTMLDivElement>(null)
  const subOpen = sub?.open ?? false
  const setSubOpen = sub?.setOpen

  // The submenu tracks its trigger every frame (see SubContent), so when the
  // parent list scrolls it would ride the row up and float detached over the
  // window once the row leaves the list (#158986). Close it on any scroll that
  // moves this trigger, and drop a hover-open still pending on it so the
  // submenu cannot open after the row has scrolled away. Scrolls inside the
  // portaled submenu or other menus never contain the trigger, so they leave
  // it alone.
  React.useEffect(() => {
    const trigger = triggerRef.current

    if (!setSubOpen || !trigger) {
      return
    }

    const closeOnAncestorScroll = (event: Event) => {
      if (!(event.target instanceof Node && event.target.contains(trigger))) {
        return
      }

      if (subOpen) {
        setSubOpen(false)
      } else {
        hoverSubmenus?.cancelOpenOf(setSubOpen)
      }
    }

    const doc = trigger.ownerDocument
    doc.addEventListener('scroll', closeOnAncestorScroll, true)

    return () => doc.removeEventListener('scroll', closeOnAncestorScroll, true)
  }, [hoverSubmenus, subOpen, setSubOpen])

  const hoverProps = useSearchSafeHover(props, {
    enter: () => sub && hoverSubmenus?.enterSub(sub.setOpen, sub.open),
    leave: () => hoverSubmenus?.cancelOpen()
  })

  return (
    <DropdownMenuPrimitive.SubTrigger
      className={cn(
        searchHoverClass,
        "flex cursor-pointer items-center gap-2 rounded-md px-2 py-1 text-xs focus-visible:outline-hidden select-none focus:bg-(--ui-control-active-background) focus:text-foreground data-[inset]:pl-7 data-[state=open]:bg-(--ui-control-active-background) data-[state=open]:text-foreground [&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-3.5 [&_svg:not([class*='text-'])]:text-(--ui-text-tertiary)",
        className
      )}
      data-inset={inset}
      data-slot="dropdown-menu-sub-trigger"
      {...props}
      {...hoverProps}
      ref={triggerRef}
    >
      {children}
      {!hideChevron && <Codicon className="ml-auto text-(--ui-text-tertiary)" name="chevron-right" size="1rem" />}
    </DropdownMenuPrimitive.SubTrigger>
  )
}

function DropdownMenuSubContent({
  avoidCollisions,
  className,
  collisionPadding = 8,
  onPointerMove,
  ref,
  sticky = 'always',
  style,
  ...props
}: React.ComponentProps<typeof DropdownMenuPrimitive.SubContent>) {
  const hoverSubmenus = React.useContext(HoverSubmenusContext)
  // A body portal would sit under a dialog's modal overlay: blurred, and the
  // overlay eats its clicks (#80798).
  const container = React.useContext(MenuPortalContainerContext)
  const modalScrim = React.useContext(MenuModalContext)
  const [subNode, setSubNode] = React.useState<HTMLDivElement | null>(null)
  const attachRef = useComposedElementRef(ref, setSubNode)
  const padding = useWindowChromeCollisionPadding(collisionPadding, subNode)

  useViewportHorizontalClamp(subNode, collisionPadding, avoidCollisions !== false, style?.left)

  return (
    // Portal the submenu out of the parent Content so it escapes that Content's
    // `overflow` clip. Radix Popper still anchors it to the SubTrigger and
    // handles collision/flip. React events still bubble through the portal, so
    // the parent menu doesn't treat a press here as an outside click.
    //
    // `updatePositionStrategy="always"` makes Floating UI's autoUpdate use a
    // continuous rAF loop instead of the default "optimized" passive scroll
    // listeners. Without it, a portaled submenu visibly lags behind its trigger
    // while the parent Content scrolls: the scroll → getBoundingClientRect →
    // reposition pipeline cannot keep pace with fast wheel events.
    <DropdownMenuPrimitive.Portal container={container}>
      <DropdownMenuPrimitive.SubContent
        avoidCollisions={avoidCollisions}
        // Fixed `20rem` cap (bounded by the scaled viewport) rather than the
        // Radix available-height variable: that variable is only published on
        // Content, NOT SubContent — using it here collapses the submenu to 0px.
        className={cn(
          menuSurfaceClass,
          menuMotionClass,
          // Sharing the parent's container (or riding above MenuBackdropScrim)
          // means stepping onto the modal-popover rung.
          container || modalScrim ? 'z-(--z-modal-popover)' : 'z-50',
          'relative max-h-[min(20rem,calc(100dvh/var(--browser-ui-scale,1)-1rem))] max-w-[calc(100vw/var(--browser-ui-scale,1)-1rem)] min-w-36 origin-(--radix-dropdown-menu-content-transform-origin) overflow-y-auto',
          className
        )}
        // Flip to the other side / shift vertically when near a viewport edge
        // (e.g. the status bar menu opening from the bottom-right corner) so
        // the submenu never gets clipped, nor slides under the window controls.
        collisionPadding={padding}
        data-slot="dropdown-menu-sub-content"
        onPointerMove={event => {
          // The pointer made it into the submenu: cancel a pending hover close.
          hoverSubmenus?.keep()
          onPointerMove?.(event)
        }}
        ref={attachRef}
        sticky={sticky}
        // The modal parent menu disables pointer events on dismissable layers
        // registered before it. A submenu that mounts with the menu registers
        // first (child effects run first), so Radix marks it `none`.
        style={{ ...(container ? { pointerEvents: 'auto' } : null), ...style }}
        {...props}
        // Placed after the spread so callers cannot override it: the rAF loop
        // is load-bearing for scroll-tracked submenus and must never revert to
        // the default passive-listener strategy.
        updatePositionStrategy="always"
      />
    </DropdownMenuPrimitive.Portal>
  )
}

export {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuGroup,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuPortal,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSearch,
  DropdownMenuSeparator,
  DropdownMenuShortcut,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger
}
