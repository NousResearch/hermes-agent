import './tooltip.css'

import { Slot, Tooltip as TooltipPrimitive } from 'radix-ui'
import * as React from 'react'

import { usePopoverPortalContainer } from '@/components/ui/dialog-portal-context'
import { useI18n } from '@/i18n'
import { type InputModality, lastInputModality } from '@/lib/input-modality'
import { useKeybindHint } from '@/lib/keybinds/use-keybind-hint'
import { cn } from '@/lib/utils'

import { TOOLTIP_PLACEMENTS, type TooltipPlacement } from './tooltip-placement'

/** Default hover-open delay for `Tip`. Below 150ms a passing cursor still
 *  opens the tip; above 250ms an intentional hover feels broken. Call sites
 *  that need an instant tip pass `delayDuration={0}`. */
const TIP_DELAY_MS = 200

/** After a tip closes, this window stays warm: the next trigger opens
 *  instantly (Radix `skipDelayDuration`). Long enough to cover the move
 *  between adjacent chrome, short enough that a hover a second later waits
 *  again. */
const TIP_SKIP_DELAY_MS = 300

/** The composer's deliberate-hover delay (HADESK-378): long enough that a passing cursor never
 *  flashes a tip, short enough that an intentional hover reads as answered. */
export const HOVERABLE_TIP_DELAY_MS = 350

/** True inside `RootTooltipProvider`. `Tip` uses this to decide whether it
 *  needs to supply its own provider — see the note on `Tip`. */
const HasTooltipProvider = React.createContext(false)
const TooltipAnchor = React.createContext<React.RefObject<HTMLButtonElement | null> | null>(null)

function TooltipProvider({
  delayDuration = 0,
  // First hover waits `delayDuration` so a sweep across chrome does not
  // flash a trail. After one tip has opened, the page is warm: every
  // trigger entered within this window skips the delay. The cooldown
  // starts on close; a hover a second later waits again.
  skipDelayDuration = TIP_SKIP_DELAY_MS,
  // Tips are labels, not interactive surfaces. Hoverable content + Radix's
  // pointer-grace bridge is what leaves tips stuck open — especially over
  // Electron `-webkit-app-region: drag` chrome where pointermove never fires
  // to clear the grace area. Default off so open state tracks the trigger only.
  disableHoverableContent = true,
  ...props
}: React.ComponentProps<typeof TooltipPrimitive.Provider>) {
  return (
    <TooltipPrimitive.Provider
      data-slot="tooltip-provider"
      delayDuration={delayDuration}
      disableHoverableContent={disableHoverableContent}
      skipDelayDuration={skipDelayDuration}
      {...props}
    />
  )
}

function Tooltip({ ...props }: React.ComponentProps<typeof TooltipPrimitive.Root>) {
  const anchor = React.useRef<HTMLButtonElement | null>(null)

  return (
    <TooltipAnchor value={anchor}>
      <TooltipPrimitive.Root data-slot="tooltip" {...props} />
    </TooltipAnchor>
  )
}

// Radix opens a tooltip on ANY trigger focus (its pointer-down guard only
// covers clicks on the trigger itself). Menus and dialogs return focus to
// their trigger when they close, so "open the model menu, pick a model" left
// the trigger's tip stuck open over the fresh selection. Gate focus-opens to
// KEYBOARD focus so a mouse pick's focus restore is suppressed while Tab-focus
// still shows the tip for a11y. preventDefault doesn't cancel the focus itself
// — Radix's composed handler just skips its onOpen when defaultPrevented.
//
// `:focus-visible` ALONE is not that gate. Radix menus autofocus their content
// and keyboard-navigate their items, so Chromium is in keyboard modality by the
// time a mouse pick restores focus and matches `:focus-visible` — the model
// pill's tip reopened over every selection. Qualify it with the device behind
// the last real interaction, which a mouse pick reports as `pointer`.
export function suppressNonKeyboardFocusOpen(
  event: React.FocusEvent<HTMLElement>,
  modality: InputModality = lastInputModality()
): void {
  if (!isKeyboardFocusVisible(event.currentTarget, modality)) {
    event.preventDefault()
  }
}

/** True when `el` holds a keyboard-driven focus ring: the last real interaction
 *  came from the keyboard AND Chromium agrees the element matches
 *  `:focus-visible`. Both halves matter — a menu/dialog restoring focus after a
 *  mouse pick leaves Chromium in keyboard modality, and `:focus-visible` alone
 *  would re-open a tip over the fresh selection (see the note above). jsdom
 *  lacks the selector's heuristics, so an unsupported selector falls back to
 *  the modality alone. */
export function isKeyboardFocusVisible(el: Element, modality: InputModality = lastInputModality()): boolean {
  if (modality !== 'keyboard') {
    return false
  }

  try {
    return el.matches(':focus-visible')
  } catch {
    return true
  }
}

function TooltipTrigger({ onFocus, ...props }: React.ComponentProps<typeof TooltipPrimitive.Trigger>) {
  const anchor = React.useContext(TooltipAnchor)
  const { ref, ...triggerProps } = props

  const setRef = React.useCallback(
    (node: HTMLButtonElement | null) => {
      if (anchor) {
        anchor.current = node
      }

      const cleanup = typeof ref === 'function' ? ref(node) : undefined

      if (ref && typeof ref !== 'function') {
        ref.current = node
      }

      return () => {
        if (anchor) {
          anchor.current = null
        }

        if (typeof cleanup === 'function') {
          cleanup()
        } else if (typeof ref === 'function') {
          ref(null)
        } else if (ref) {
          ref.current = null
        }
      }
    },
    [anchor, ref]
  )

  return (
    <TooltipPrimitive.Trigger
      data-slot="tooltip-trigger"
      onFocus={event => {
        onFocus?.(event)
        suppressNonKeyboardFocusOpen(event)
      }}
      {...triggerProps}
      ref={setRef}
    />
  )
}

interface TooltipContentProps extends React.ComponentProps<typeof TooltipPrimitive.Content> {
  placement?: TooltipPlacement
  /** Row descriptions may extend beyond a pane; local controls stay inside. */
  boundary?: 'pane' | 'viewport'
}

/** The tip is portaled out of its row's DOM, but not out of its React tree: a
 *  click on the floating label still bubbles to the row's resume/open handlers.
 *  The tip is not a second hit area for the row (controls INSIDE it keep their
 *  own handlers — they run before the event reaches this boundary), and a
 *  middle click must land both its press and its release on the row itself. */
// Stop ONLY React synthetic propagation so portaled tip events never bubble up
// the React fiber tree into a parent row, while the native event still reaches
// document/window bubble listeners (drag releases, grab-scroll, popover outside
// dismissal, and mouse Back).
function composeTipHandler<E extends React.SyntheticEvent>(handler?: (event: E) => void) {
  return (event: E) => {
    handler?.(event)
    event.isPropagationStopped = () => true
  }
}

/** `display: contents` (and detached) elements report an all-zero rect. */
function hasLayout(element: Element | null): boolean {
  const rect = element?.getBoundingClientRect()

  return !!rect && (rect.width > 0 || rect.height > 0)
}

function TooltipContent(props: TooltipContentProps) {
  const container = usePopoverPortalContainer(undefined, 'tooltip')

  return (
    <TooltipPrimitive.Portal container={container}>
      <PaneClippedContent {...props} />
    </TooltipPrimitive.Portal>
  )
}

// Rendered inside the Portal, which Radix mounts only while the tip is open —
// so the pane is resolved at OPEN time, on every open. Resolving it once at
// `Tip` mount clipped composer tips against the zero-rect floating host for
// good: the trigger had no layout yet when the effect ran, the host was kept
// "as before", and nothing ever re-resolved it (#114602, live pass).
function PaneClippedContent({
  align,
  arrowPadding = 6,
  children,
  className,
  collisionBoundary,
  collisionPadding = 12,
  hideWhenDetached,
  placement = 'control',
  boundary = placement === 'control' || placement === 'toolbar' ? 'pane' : 'viewport',
  side,
  sideOffset = 5,
  ...props
}: TooltipContentProps) {
  const preferred = TOOLTIP_PLACEMENTS[placement]
  const anchor = React.useContext(TooltipAnchor)
  const [pane, setPane] = React.useState<Element | null>(null)

  React.useLayoutEffect(() => {
    if (boundary !== 'pane') {
      setPane(null)

      return
    }

    // A boundary without geometry (a `display: contents` host, e.g. the
    // floating-composer tree-group) zeroes every clipping rect, so `hide()`
    // detaches a fully visible trigger and the tip mounts straight into
    // `visibility: hidden`. Only a pane that has layout of its own may clip:
    // skip layout-less hosts up to the enclosing pane, or the viewport when
    // none has layout. A trigger without geometry cannot be judged (jsdom),
    // so the nearest pane stands as before.
    const trigger = anchor?.current ?? null
    let candidate = trigger?.closest('[data-tree-group]') ?? null

    if (hasLayout(trigger)) {
      while (candidate && !hasLayout(candidate)) {
        candidate = candidate.parentElement?.closest('[data-tree-group]') ?? null
      }
    }

    setPane(candidate)
  }, [anchor, boundary])

  return (
    <TooltipPrimitive.Content
      align={align ?? preferred.align}
      arrowPadding={arrowPadding}
      className={cn(
        'tooltip-bubble pointer-events-none z-(--z-over-modal) w-fit select-none bg-foreground px-2 py-1 text-[0.6875rem] font-medium leading-[1.4] text-background',
        className
      )}
      collisionBoundary={collisionBoundary ?? pane ?? undefined}
      collisionPadding={collisionPadding}
      data-slot="tooltip-content"
      // Radix's `collisionPadding` also insets the hide middleware's clip box, so
      // a 7px rail tick drawn flush against the strip's edge reads as scrolled
      // out and mounts hidden — a mark that looks dead on hover (#115723). Rail
      // ticks unmount when scrolled away, so the middleware has nothing to hide
      // there; leave it to triggers that stay put inside scrolling lists.
      hideWhenDetached={hideWhenDetached ?? (placement !== 'left-rail' && placement !== 'right-rail')}
      side={side ?? preferred.side}
      sideOffset={sideOffset}
      {...props}
      onAuxClick={composeTipHandler(props.onAuxClick)}
      onClick={composeTipHandler(props.onClick)}
      onMouseDown={composeTipHandler(props.onMouseDown)}
      onMouseUp={composeTipHandler(props.onMouseUp)}
      onPointerDown={composeTipHandler(props.onPointerDown)}
      onPointerUp={composeTipHandler(props.onPointerUp)}
    >
      <div className="tooltip-bubble-label" data-slot="tooltip-label">
        {children}
      </div>
      <TooltipPrimitive.Arrow asChild height={5} width={10}>
        <svg aria-hidden data-slot="tooltip-arrow" viewBox="0 0 10 5">
          <path d="M0 0h10L5.7 4.3a1 1 0 0 1-1.4 0Z" />
        </svg>
      </TooltipPrimitive.Arrow>
    </TooltipPrimitive.Content>
  )
}

type RadixTriggerProps = React.ComponentPropsWithRef<'button'>

/** The Radix trigger's own props, handed over by `TriggerStandIn` while a tooltip is attached. */
interface LiveTrigger {
  attach: (node: HTMLElement | null) => void
  props: RadixTriggerProps
}

/** Sits where Radix expects its trigger element, renders nothing, and lends Radix the real one. */
function TriggerStandIn({
  live,
  node,
  onAttributes,
  onReady,
  ref,
  rowSelector,
  ...props
}: RadixTriggerProps & {
  live: React.RefObject<LiveTrigger | null>
  node: React.RefObject<HTMLElement | null>
  onAttributes: (describedBy: string | undefined, state: string | undefined) => void
  onReady: (props: RadixTriggerProps) => void
  rowSelector?: string
}) {
  const describedBy = props['aria-describedby']
  const state = (props as { 'data-state'?: string })['data-state']
  const ready = React.useEffectEvent(() => onReady(props))
  const lend = React.useEffectEvent((target: HTMLElement | null) => {
    const button = ((rowSelector && target?.closest(rowSelector)) || target) as HTMLButtonElement | null

    if (typeof ref === 'function') {
      return ref(button)
    }

    if (ref) {
      ref.current = button
    }
  })

  React.useLayoutEffect(() => {
    let release: unknown

    const attach = (target: HTMLElement | null) => {
      if (typeof release === 'function') {
        release()
      } else if (release !== undefined) {
        lend(null)
      }

      release = target ? (lend(target) ?? null) : undefined
    }

    live.current = { attach, props: {} }
    attach(node.current)

    return () => {
      attach(null)
      live.current = null
    }
  }, [live, node])

  React.useLayoutEffect(() => {
    if (live.current) {
      live.current.props = props
    }
  })

  React.useLayoutEffect(() => onAttributes(describedBy, state), [describedBy, onAttributes, state])
  React.useEffect(() => ready(), [])

  return null
}

interface DeferredTooltipProps {
  children: React.ReactNode
  content: React.ReactNode
  delayDuration?: number
  disabled?: boolean
  disableHoverableContent?: boolean
  onOpenChange?: (open: boolean) => void
  /** The owner alone opens this tip (`open`): hover and focus never reach Radix. */
  ownerOpens?: boolean
  open?: boolean
  /** The enclosing row stands in for the trigger once open: the tip sits against it, and the pointer is
   *  still on the trigger over the row's own buttons, so their tips open. */
  rowSelector?: string
  trigger?: RadixTriggerProps
}

/**
 * A tooltip that costs only its trigger until someone points at it.
 *
 * Radix's tooltip is about fifteen components, and the app shows hundreds of icon buttons with a
 * closed tip each: one chat switch rendered more tooltip internals than anything else. So the
 * trigger stands alone, and the first hover or keyboard focus attaches Radix BESIDE it. The
 * trigger's element, attributes and ref never change when that happens (wrapping it on demand
 * replaced the node, which lost focus and refs), and from then on Radix's own handlers decide
 * delay, warm window, placement and closing.
 */
function DeferredTooltip({
  children,
  content,
  delayDuration,
  disabled = false,
  disableHoverableContent,
  onOpenChange,
  open,
  ownerOpens = false,
  rowSelector,
  trigger = {}
}: DeferredTooltipProps) {
  const node = React.useRef<HTMLElement | null>(null)
  const live = React.useRef<LiveTrigger | null>(null)
  // The hover or focus that attached Radix happened before it could listen: replayed once it can.
  const missed = React.useRef<'focus' | 'hover' | null>(null)
  const [attached, setAttached] = React.useState(false)
  const [describedBy, setDescribedBy] = React.useState<string | undefined>()
  const [state, setState] = React.useState<string | undefined>('closed')
  const { ref, ...triggerProps } = trigger

  // Radix's provider counts an open request as a warm page BEFORE `onOpenChange` can refuse it, and a
  // refused open never closes, so the page would stay warm until some other tip opens and closes. A tip
  // that may not open on hover or focus keeps both from Radix, also once it is attached.
  const held = disabled || ownerOpens
  const wanted = held ? Boolean(open) : undefined
  const [shown, setShown] = React.useState(false)

  if (open && !attached) {
    setAttached(true)
  }

  // The provider never hears a flipped `open` prop, so a held tip opens and closes through Radix's own
  // handlers: that warms and cools the page, and closes any other open tip. Its focus handler is a plain
  // "open now"; the hover one drops an open while the pointer is in another tip's grace area.
  React.useLayoutEffect(() => {
    // Not preventable: the keyboard-only focus gate is for real focus, and the owner has decided.
    const event = { currentTarget: node.current, defaultPrevented: false, preventDefault() {} }

    if (wanted) {
      live.current?.props.onFocus?.(event as unknown as React.FocusEvent<HTMLButtonElement>)
    } else if (wanted === false) {
      live.current?.props.onClick?.(event as unknown as React.MouseEvent<HTMLButtonElement>)
    }
  }, [wanted])

  const setRef = React.useCallback(
    (target: HTMLButtonElement | null) => {
      node.current = target
      live.current?.attach(target)

      const cleanup = typeof ref === 'function' ? ref(target) : undefined

      if (ref && typeof ref !== 'function') {
        ref.current = target
      }

      return () => {
        node.current = null
        live.current?.attach(null)

        if (typeof cleanup === 'function') {
          cleanup()
        } else if (typeof ref === 'function') {
          ref(null)
        } else if (ref) {
          ref.current = null
        }
      }
    },
    [ref]
  )

  const onAttributes = React.useCallback((nextDescribedBy: string | undefined, nextState: string | undefined) => {
    setDescribedBy(nextDescribedBy)
    setState(nextState)
  }, [])

  const attachFor = (reason: 'focus' | 'hover') => {
    missed.current = reason
    setAttached(true)
  }

  const replay = (props: RadixTriggerProps) => {
    const reason = missed.current
    missed.current = null

    if (!reason || !node.current?.isConnected) {
      return
    }

    const event = {
      currentTarget: node.current,
      defaultPrevented: false,
      pointerType: 'mouse',
      preventDefault() {
        this.defaultPrevented = true
      }
    }

    if (reason === 'hover') {
      props.onPointerMove?.(event as unknown as React.PointerEvent<HTMLButtonElement>)
    } else {
      props.onFocus?.(event as unknown as React.FocusEvent<HTMLButtonElement>)
    }
  }

  return (
    <>
      <Slot.Root
        data-slot="tooltip-trigger"
        data-state={state}
        {...(triggerProps as React.HTMLAttributes<HTMLElement>)}
        aria-describedby={[triggerProps['aria-describedby'], describedBy].filter(Boolean).join(' ') || undefined}
        onBlur={event => {
          trigger.onBlur?.(event as React.FocusEvent<HTMLButtonElement>)
          missed.current = null
          live.current?.props.onBlur?.(event as React.FocusEvent<HTMLButtonElement>)
        }}
        onClick={event => {
          trigger.onClick?.(event as React.MouseEvent<HTMLButtonElement>)
          live.current?.props.onClick?.(event as React.MouseEvent<HTMLButtonElement>)
        }}
        onFocus={event => {
          trigger.onFocus?.(event as React.FocusEvent<HTMLButtonElement>)

          if (held) {
            return
          }

          if (live.current) {
            live.current.props.onFocus?.(event as React.FocusEvent<HTMLButtonElement>)
          } else if (isKeyboardFocusVisible(event.currentTarget)) {
            attachFor('focus')
          }
        }}
        onPointerDown={event => {
          trigger.onPointerDown?.(event as React.PointerEvent<HTMLButtonElement>)
          missed.current = null

          // Radix answers no focus between a press and its `pointerup`, which a cancelled press (a drag, a
          // touch scroll) never sends. A held tip opens through that focus handler.
          if (!held) {
            live.current?.props.onPointerDown?.(event as React.PointerEvent<HTMLButtonElement>)
          }
        }}
        onPointerLeave={event => {
          trigger.onPointerLeave?.(event as React.PointerEvent<HTMLButtonElement>)
          missed.current = null
          live.current?.props.onPointerLeave?.(event as React.PointerEvent<HTMLButtonElement>)
        }}
        onPointerMove={event => {
          trigger.onPointerMove?.(event as React.PointerEvent<HTMLButtonElement>)

          if (held) {
            return
          }

          if (live.current) {
            live.current.props.onPointerMove?.(event as React.PointerEvent<HTMLButtonElement>)
          } else if (event.pointerType !== 'touch' && !event.defaultPrevented) {
            attachFor('hover')
          }
        }}
        ref={setRef as React.Ref<HTMLElement>}
      >
        {children}
      </Slot.Root>
      {attached && (
        <Tooltip
          delayDuration={delayDuration}
          disableHoverableContent={disableHoverableContent}
          onOpenChange={next => {
            if (ownerOpens && next === wanted) {
              setShown(next)
            } else {
              onOpenChange?.(next)
            }
          }}
          open={ownerOpens ? shown : open}
        >
          <TooltipTrigger asChild>
            <TriggerStandIn
              live={live}
              node={node}
              onAttributes={onAttributes}
              onReady={replay}
              rowSelector={rowSelector}
            />
          </TooltipTrigger>
          {content}
        </Tooltip>
      )}
    </>
  )
}

interface TipProps extends Omit<TooltipContentProps, 'content'> {
  label: React.ReactNode
  children: React.ReactNode
  delayDuration?: number
  /** Keep the trigger mounted but never open, so a width-driven reveal can suppress the tip
   *  without remounting (and losing focus on) the row underneath it. */
  disabled?: boolean
  /** WCAG 1.4.13: the pointer may move onto the tip's own content without dismissing it. */
  hoverable?: boolean
  /** Controlled open state. Triggers that need the tip gone the moment a pointer leaves (drag
   *  handles, splitters) own the open state so no Radix hover/focus transition can outlive it. */
  open?: boolean
  onOpenChange?: (open: boolean) => void
  /** For a controlled tip that times its own hover: only `open` opens it, never Radix's own hover or
   *  focus. Radix still asks to close it through `onOpenChange`. */
  ownerOpens?: boolean
}

// Drop-in replacement for native `title=`: wrap any single element. Instant,
// position-aware, themed. Renders the child untouched when label is falsy.
// Open state is trigger-hover only — never sticky, never click-blocking.
//
// NO per-instance `TooltipProvider`. There are ~107 `Tip` call sites, and each
// private provider is another subtree that re-renders whenever anything above
// it does. Measured on a sash drag with five mounted tiles: 52,784
// TooltipProvider renders and 18.3s of component time in a single gesture.
//
// Radix's provider holds only refs and stable callbacks (no reactive state), so
// hoisting one to the app root is exactly what it is designed for — see
// `RootTooltipProvider`, mounted in main.tsx. `Tooltip` still reads
// `delayDuration`/`disableHoverableContent` from context, and the per-Tip
// overrides below keep the previous behavior for anything that passed them.
//
// The Radix parts attach on first hover or keyboard focus: see `DeferredTooltip`.
function Tip({
  disabled,
  label,
  children,
  delayDuration = TIP_DELAY_MS,
  hoverable = false,
  open,
  onOpenChange,
  ownerOpens,
  ...props
}: TipProps) {
  // A component rendered in isolation (every unit test, and any surface
  // mounted outside the app root) has no provider above it, and Radix throws
  // "`Tooltip` must be used within `TooltipProvider`". Fall back to a local
  // one there. Inside the app this is always false, so the common path is a
  // bare Tooltip and the ~107 providers collapse to one.
  const provided = React.useContext(HasTooltipProvider)

  if (!label) {
    return <>{children}</>
  }

  const tip = (
    <DeferredTooltip
      content={
        <TooltipContent {...props} className={cn(props.className, hoverable && 'pointer-events-auto')}>
          {label}
        </TooltipContent>
      }
      delayDuration={delayDuration}
      disabled={disabled}
      disableHoverableContent={!hoverable}
      onOpenChange={onOpenChange}
      open={open && !disabled}
      ownerOpens={ownerOpens}
    >
      {children}
    </DeferredTooltip>
  )

  if (provided) {
    // Root accepts `disableHoverableContent` itself, so one tip can be hoverable without a private
    // provider: a nested provider would break Radix's shared warm window and let several composer
    // tips sit open at once.
    return tip
  }

  // A component rendered in isolation (every unit test, and any surface mounted outside the app
  // root) still needs a provider of its own.
  return (
    <TooltipProvider delayDuration={delayDuration} disableHoverableContent={!hoverable}>
      {tip}
    </TooltipProvider>
  )
}

/** Hover-open delay for `OverflowTip`. Longer than `TIP_DELAY_MS`: the trigger
 *  is a row's own content (not a control), so the tip should only appear on a
 *  deliberate, lingering hover — a cursor travelling the list must not pop a
 *  trail of titles. */
const OVERFLOW_TIP_DELAY_MS = 350

/** Same 2px slack the sidebar marquee uses: sub-pixel rounding can report a 1px
 *  "overflow" on a title that fully fits. */
const OVERFLOW_TIP_EPSILON = 2

/** True when the element's rendered content overflows its content box on
 *  either axis: the same test the label's own ellipsis makes. Vertical rails
 *  clip on the block axis, horizontal strips on the inline axis. */
function isTruncated(el: HTMLElement): boolean {
  return (
    el.scrollWidth - el.clientWidth > OVERFLOW_TIP_EPSILON ||
    el.scrollHeight - el.clientHeight > OVERFLOW_TIP_EPSILON
  )
}

/**
 * A `Tip` that only opens when the trigger's content is actually truncated
 * (its `scrollWidth` exceeds its `clientWidth` when hovered or focused). A
 * tooltip that repeats a fully visible label is noise, and Radix's uncontrolled
 * hover-open can't see overflow — so this owns `open` and arms its own timer
 * after measuring.
 *
 * Hover waits {@link OVERFLOW_TIP_DELAY_MS} so a cursor travelling the list
 * does not flash a trail of titles. Keyboard focus opens immediately: React's
 * `onFocus` is `focusin` and bubbles, so a title span inside a focusable row
 * button (or a tab label) shows its full text the moment a sighted keyboard
 * user lands on the row. The bubble is hoverable (WCAG 1.4.13): the pointer may
 * move onto it without dismissing it, and Escape still closes it.
 *
 * Measurement happens on the CHILD element (`asChild` puts the trigger props on
 * it), so wrap the element that carries the truncation/overflow styling — never
 * a row button that owns its own `data-state` / drag handlers.
 */
function OverflowTip({
  label,
  children,
  delayDuration = OVERFLOW_TIP_DELAY_MS,
  hoverable = true,
  rowSelector,
  ...props
}: TipProps & {
  /** The row this text is cut off in: the tip opens past the row's end, clear of its buttons. */
  rowSelector?: string
}) {
  const provided = React.useContext(HasTooltipProvider)
  const [open, setOpen] = React.useState(false)
  // Read as it opens: a right-to-left row ends on the left.
  const [rtl, setRtl] = React.useState(false)
  const timer = React.useRef<number | undefined>(undefined)
  const triggerRef = React.useRef<HTMLButtonElement | null>(null)
  const hasLabel = Boolean(label)

  const cancel = React.useCallback(() => {
    if (timer.current !== undefined) {
      window.clearTimeout(timer.current)
      timer.current = undefined
    }
  }, [])

  const close = React.useCallback(() => {
    cancel()
    setOpen(false)
  }, [cancel])

  const show = React.useCallback(() => {
    setRtl(!!triggerRef.current && getComputedStyle(triggerRef.current).direction === 'rtl')
    setOpen(true)
  }, [])

  // A row unmounting mid-hover (list refresh, filter) must not fire a stale
  // timer into a torn-down tooltip.
  React.useEffect(() => cancel, [cancel])

  // A title span inside a row button (or a tab) cannot see that button's focus:
  // `focusin` bubbles up, not down. Watch the nearest focusable ancestor and
  // open the full title immediately for a sighted keyboard user, then close it
  // when focus leaves. `:focus-visible` keeps a programmatic focus (a menu
  // restoring focus after a mouse choice) from opening it.
  //
  // The label can arrive after the first render (a lazily resolved title): the
  // effect re-binds when that flips, and a label that disappears closes and
  // cancels everything instead of leaving a stale observer on the old node.
  React.useEffect(() => {
    if (!hasLabel) {
      cancel()
      setOpen(false)

      return
    }

    const trigger = triggerRef.current
    const focusable = trigger?.closest('button, [role="button"], [role="tab"], [tabindex]')

    if (!trigger || !focusable || focusable === trigger) {
      return
    }

    const onFocus = () => {
      if (isKeyboardFocusVisible(focusable) && isTruncated(trigger)) {
        cancel()
        show()
      }
    }

    const onBlur = () => {
      cancel()
      setOpen(false)
    }

    focusable.addEventListener('focus', onFocus)
    focusable.addEventListener('blur', onBlur)

    return () => {
      focusable.removeEventListener('focus', onFocus)
      focusable.removeEventListener('blur', onBlur)
    }
  }, [hasLabel, cancel, show])

  // A hoverable bubble can be stranded by the pointer leaving the window over a
  // `-webkit-app-region: drag` titlebar, where Chromium stops delivering the
  // trigger's own pointerleave. Leaving the document (or the window) always
  // dismisses it.
  React.useEffect(() => {
    if (!open) {
      return
    }

    document.documentElement.addEventListener('pointerleave', close)
    window.addEventListener('blur', close)

    return () => {
      document.documentElement.removeEventListener('pointerleave', close)
      window.removeEventListener('blur', close)
    }
  }, [open, close])

  if (!label) {
    return <>{children}</>
  }

  const tip = (
    // Controlled: only closes are honored from Radix (Escape, pointer-down,
    // leaving the grace area); opens are ours, gated on the measured overflow.
    <DeferredTooltip
      content={
        <TooltipContent
          {...(rowSelector ? { placement: 'row', side: rtl ? 'left' : 'right' } : {})}
          {...props}
          className={cn(props.className, hoverable && 'pointer-events-auto')}
        >
          {label}
        </TooltipContent>
      }
      disableHoverableContent={!hoverable}
      onOpenChange={next => !next && close()}
      open={open}
      ownerOpens
      rowSelector={rowSelector}
      trigger={{
        onBlur: close,
        onFocus: event => {
          // Keyboard focus only: a pointer pick that restores focus to the row
          // must not pop its title tip. `onFocus` is `focusin`, so a directly
          // focusable trigger also lands here; a title inside a row button is
          // handled by the ancestor listener above.
          if (isKeyboardFocusVisible(event.currentTarget) && isTruncated(event.currentTarget)) {
            cancel()
            show()
          }
        },
        // Clicking the row means the user is acting on it, not reading the tip.
        onPointerDown: close,
        onPointerEnter: event => {
          cancel()

          if (isTruncated(event.currentTarget)) {
            timer.current = window.setTimeout(show, delayDuration)
          }
        },
        // Leaving before the delay cancels the pending open. Once open, Radix's
        // own hoverable grace area decides whether the pointer reached the
        // bubble; forcing a close here would make the tip un-hoverable.
        onPointerLeave: cancel,
        ref: triggerRef
      }}
    >
      {children}
    </DeferredTooltip>
  )

  return provided ? (
    tip
  ) : (
    // Rendered in isolation (unit tests, a surface outside the app root): a
    // private provider keeps Radix's contract without changing the app path.
    <TooltipProvider delayDuration={delayDuration} disableHoverableContent={!hoverable}>
      {tip}
    </TooltipProvider>
  )
}

/** The app's single tooltip provider. Mounted once at the root so every
 *  `Tip` shares one delay + warm-window. */
function RootTooltipProvider({ children }: { children: React.ReactNode }) {
  return (
    <HasTooltipProvider value>
      <TooltipProvider delayDuration={0} disableHoverableContent>
        {children}
      </TooltipProvider>
    </HasTooltipProvider>
  )
}

interface TipHintLabelProps {
  text: string
  hint?: string
}

/** Tooltip label with an optional trailing hotkey hint. */
function TipHintLabel({ text, hint }: TipHintLabelProps) {
  if (!hint) {
    return <>{text}</>
  }

  return (
    <>
      {text}
      <span className="ms-2 opacity-55">{hint}</span>
    </>
  )
}

interface TipKeybindLabelProps {
  /** Keybind action id — pulls the label from i18n AND the combo from the store. */
  actionId: string
  /** Override the i18n label (for context-dependent text like "Show"/"Hide"). */
  text?: string
}

/** TipHintLabel that auto-reads both its label and keybind from the action
 *  registry. Pass only `actionId` for the common case; pass `text` to override
 *  when the button's tooltip is context-dependent. */
function TipKeybindLabel({ actionId, text }: TipKeybindLabelProps) {
  const { t } = useI18n()
  const hint = useKeybindHint(actionId)

  const label = text ?? t.keybinds.actions[actionId] ?? actionId

  return <TipHintLabel hint={hint ?? undefined} text={label} />
}

export {
  OverflowTip,
  RootTooltipProvider,
  Tip,
  TipHintLabel,
  TipKeybindLabel,
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger
}
