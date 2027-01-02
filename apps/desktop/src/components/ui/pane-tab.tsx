import * as React from 'react'

import { type MenuKit, renderActionItem } from '@/components/ui/actions-menu'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { OverflowTip, Tip } from '@/components/ui/tooltip'
import { translateNow } from '@/i18n'
import { subscribeRuntimeI18nLocale } from '@/i18n/runtime'
import { isMetaClose, middleClickHandlers } from '@/lib/middle-click'
import { hasNativeResizeObserver } from '@/lib/native-observer'
import { cn } from '@/lib/utils'

/** Inset stroke for a vertical tab rail — content-facing edge. */
export const PANE_TAB_STRIP_LINE_LEFT = 'shadow-[inset_1px_0_0_var(--ui-stroke-tertiary)]'
export const PANE_TAB_STRIP_LINE_RIGHT = 'shadow-[inset_-1px_0_0_var(--ui-stroke-tertiary)]'

// Surface tokens become transparent under glass; the body owns the tint.
// The close-button fade masks the label, so it needs no second surface fill.
const TAB =
  'group/tab relative flex shrink-0 items-center border-transparent bg-(--tab-bg) text-[0.6875rem] font-medium [-webkit-app-region:no-drag] focus-visible:z-10 focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-(--ui-accent)'

// Full height: with the strip's rule removed there is no last-pixel row to
// leave uncovered, so tabs fill the bar and no sliver of gutter shows through.
const TAB_HORIZONTAL = 'h-full min-w-0 max-w-48 not-first:border-l not-first:border-l-(--ui-stroke-quaternary)'

// A closeable tab's floor keeps short labels left of the close button.
// A floor, not padding — a tab already wider than it pays nothing.
const TAB_CLOSEABLE = 'min-w-13'

const TAB_VERTICAL =
  'w-full max-h-48 justify-center not-first:border-t not-first:border-t-(--ui-stroke-quaternary) [writing-mode:vertical-rl]'

const TAB_ACTIVE = 'h-full text-foreground [--tab-bg:var(--pane-tab-active-bg,var(--ui-editor-surface-background))]'

// Horizontal only: the active tab is the sole seam on the strip — a
// theme-primary underline drawn as an inset shadow in its own last pixel row,
// so it costs no layout and can't shift the tab.
const TAB_ACTIVE_UNDERLINE = 'shadow-[inset_0_-2px_0_var(--pane-tab-active-accent,var(--theme-primary))]'

// Inactive = gutter, defaulting to the shared chrome surface so a strip that
// sets no vars still matches the sidebar/titlebar instead of falling through to
// the raw (unmixed) card seed. Hover DARKENS: surfaces this close in value need
// a darkening wash to register at all.
const TAB_IDLE =
  'text-(--ui-text-tertiary) [--tab-bg:var(--pane-tab-strip-bg,var(--ui-sidebar-surface-background))] hover:shadow-[inset_0_0_0_100vmax_color-mix(in_srgb,#000_var(--ui-tab-hover-darken),transparent)] hover:text-(--ui-text-secondary)'

// A tab riding a multi-tab selection: an accent wash over whatever surface the
// tab sits on. A background-image gradient (not a shadow) so it stacks cleanly
// over `--tab-bg` without fighting the active underline / hover shadows.
const TAB_SELECTED =
  '[background-image:linear-gradient(color-mix(in_srgb,var(--ui-accent)_14%,transparent),color-mix(in_srgb,var(--ui-accent)_14%,transparent))] text-foreground'

interface PaneTabProps extends React.ComponentProps<'div'> {
  active?: boolean
  dirty?: boolean
  /** Keyboard activation is separate from pointerdown so drag/tap routing stays intact. */
  onActivate?: () => void
  /** Close verb. Horizontal tabs reveal a hover ✕ over the label's masked
   *  right edge; Delete, middle-click and ⌘-click also close.
   *  Vertical rails omit the chip ✕ but keep those gestures.
   *  Omit `onClose` to make a tab uncloseable. */
  onClose?: () => void
  /** Part of a multi-tab selection (⌥/Ctrl-click, Shift-click) — an accent
   *  wash marks every tab that a drag would carry, Chrome-style. */
  selected?: boolean
  /** Vertical rail form (collapsed sidebar zones). */
  vertical?: boolean
  /** Content-facing edge of a vertical rail — the strip line the active tab cuts. */
  side?: 'left' | 'right'
}

/**
 * Editor tab shell — preview rail + zone headers + collapsed vertical rails.
 *
 * Defaults need no vars: the active tab takes the editor surface, inactive the
 * sidebar one. Override `--pane-tab-active-bg` to change what the active tab
 * merges into, `--pane-tab-strip-bg` for a gutter unlike the bar around it.
 */
export const PaneTab = React.forwardRef<HTMLDivElement, PaneTabProps>(function PaneTab(
  {
    active = false,
    dirty = false,
    onActivate,
    onClose,
    onMouseDown,
    onPointerDown,
    onPointerUp,
    onClickCapture,
    onKeyDown,
    selected = false,
    vertical = false,
    side = 'left',
    children,
    className,
    ...props
  },
  ref
) {
  // Vertical rails only. Horizontal tabs draw no bottom border — the strip owns
  // that rule, and a per-tab border stacked a second translucent line over it.
  const edge = vertical ? (side === 'right' ? 'border-l' : 'border-r') : undefined
  const middle = middleClickHandlers(onClose)
  // Subscribed: a background tab does not draw again on its own when the language changes.
  const closeLabel = React.useSyncExternalStore(subscribeRuntimeI18nLocale, () => translateNow('common.close'))

  return (
    <div
      className={cn(
        TAB,
        vertical ? TAB_VERTICAL : TAB_HORIZONTAL,
        !vertical && onClose && TAB_CLOSEABLE,
        edge,
        active
          ? cn(TAB_ACTIVE, !vertical && TAB_ACTIVE_UNDERLINE)
          : cn(TAB_IDLE, edge && `${edge}-(--ui-stroke-tertiary)`),
        selected && TAB_SELECTED,
        className
      )}
      data-active={active}
      data-closeable={(onClose && !vertical) || undefined}
      data-selected={selected || undefined}
      data-vertical={vertical || undefined}
      onClickCapture={event => {
        // Sites whose tab activates on the label's own onClick (the preview
        // rail) fire it AFTER our pointerdown close — swallow that stray click
        // in the capture phase so it can't re-select the just-closed tab.
        if (onClose && isMetaClose(event)) {
          event.preventDefault()
          event.stopPropagation()
        }

        onClickCapture?.(event)
      }}
      onKeyDown={event => {
        // Radix asChild and caller handlers run before our defaults. In
        // particular, leave ContextMenu/Shift+F10 and modified app shortcuts alone.
        onKeyDown?.(event)

        if (
          event.defaultPrevented ||
          event.target !== event.currentTarget ||
          props.role !== 'tab' ||
          event.altKey ||
          event.ctrlKey ||
          event.metaKey ||
          event.shiftKey ||
          event.nativeEvent.isComposing
        ) {
          return
        }

        const action =
          event.key === 'Delete' ? onClose : event.key === 'Enter' || event.key === ' ' ? onActivate : undefined

        if (!action) {
          return
        }

        event.preventDefault()
        event.stopPropagation()
        action()
      }}
      onMouseDown={event => {
        middle.onMouseDown(event)
        onMouseDown?.(event)
      }}
      onPointerDown={event => {
        middle.onPointerDown(event)

        // ⌘-click closes. Preempt here — the tab strips activate/drag on
        // pointerdown (drag-session onTap), so we must claim the press before
        // the shell's own handler starts a drag, and skip it entirely.
        if (onClose && isMetaClose(event)) {
          event.preventDefault()
          event.stopPropagation()
          onClose()

          return
        }

        onPointerDown?.(event)
      }}
      onPointerUp={event => {
        middle.onPointerUp(event)
        onPointerUp?.(event)
      }}
      ref={ref}
      {...props}
      data-slot="pane-tab"
    >
      <div
        className={cn('pane-tab-content flex h-full min-w-0 max-w-full flex-1 items-center', vertical && 'contents')}
      >
        {children}
      </div>
      {dirty && (
        <span
          aria-hidden
          className={cn(
            'pointer-events-none absolute grid size-4 place-items-center group-hover/tab:group-data-[closeable]/tab:opacity-0',
            vertical ? 'bottom-1.5 left-1/2 -translate-x-1/2' : 'right-1.5 top-1/2 -translate-y-1/2'
          )}
        >
          <span className="size-2 rounded-full bg-ds-warning shadow-[0_0_0_2px_var(--tab-bg),0_1px_2px_rgba(0,0,0,0.45)]" />
        </span>
      )}
      {onClose && !vertical && (
        // Mask the content beneath the close button instead of painting over it.
        // Geometry stays fixed; the same fade works on solid and glass surfaces.
        <span
          className="pointer-events-none absolute inset-y-0 right-0 flex items-stretch opacity-0 transition-opacity group-hover/tab:pointer-events-auto group-hover/tab:opacity-100"
          data-slot="pane-tab-close"
        >
          <button
            aria-label={closeLabel}
            className="grid w-(--pane-tab-close-width) cursor-pointer place-items-center bg-transparent text-(--ui-text-tertiary) outline-none hover:text-foreground"
            onClick={event => {
              event.preventDefault()
              event.stopPropagation()
              onClose()
            }}
            onPointerDown={event => {
              // Claim a plain left press so the shell can't also activate or
              // drag the tab. Middle/⌘ presses bubble on purpose — the tab's
              // own close gestures already route them.
              if (event.button === 0 && !isMetaClose(event)) {
                event.stopPropagation()
              }
            }}
            tabIndex={-1}
            type="button"
          >
            <Codicon name="close" size="0.6875rem" />
          </button>
        </span>
      )}
    </div>
  )
})

interface PaneTabLabelProps extends React.ComponentProps<'button'> {
  /** `button` when the label is the activation target (preview rail);
   *  default `span` defers to the shell (zone drag/activate). */
  as?: 'button' | 'span'
}

/** Same 2px slack `OverflowTip` uses: sub-pixel rounding can report a 1px
 *  "overflow" on a label that fully fits. */
const LABEL_OVERFLOW_EPSILON = 2

/** True while the label's text is clipped on either axis — the same test
 *  `OverflowTip` makes. A strip reads the `data-truncated` attribute it drives
 *  to fade a clipped title's trailing edge; a title that fits stays opaque.
 *
 *  Returns the text span's ref rather than taking one: `OverflowTip` renders the
 *  span bare until it has a label, then swaps it inside its tooltip, so the node
 *  to measure changes identity — a plain `useRef` would keep observing the
 *  detached one. The effects rebind on the node. They also watch the owning
 *  tab's `data-active`: the active tab sets a heavier label weight, which
 *  changes the text's width while its box stays clamped, so no resize fires.
 *  And they re-measure once webfonts settle. */
function useLabelTruncated(): { setLabel: (node: HTMLSpanElement | null) => void; truncated: boolean } {
  const [label, setLabel] = React.useState<HTMLSpanElement | null>(null)
  const [truncated, setTruncated] = React.useState(false)

  React.useLayoutEffect(() => {
    if (!label) {
      return
    }

    const measure = () => {
      const next =
        label.scrollWidth - label.clientWidth > LABEL_OVERFLOW_EPSILON ||
        label.scrollHeight - label.clientHeight > LABEL_OVERFLOW_EPSILON
      setTruncated(current => (current === next ? current : next))
    }

    const nativeRO = hasNativeResizeObserver()
    let idleId = 0
    let timerId = 0

    // Truncation only gates hover tooltips/fade edges; deferring MutationObserver
    // checks to browser idle (after session-switch backfill settles) avoids
    // forcing a full-document scrollWidth reflow on every session switch.
    const schedulePostPaintMeasure = () => {
      if (idleId !== 0 || timerId !== 0) {
        return
      }

      if (typeof window.requestIdleCallback === 'function') {
        idleId = window.requestIdleCallback(
          () => {
            idleId = 0
            measure()
          },
          { timeout: 250 }
        )
      } else {
        timerId = window.setTimeout(() => {
          timerId = 0
          measure()
        }, 120)
      }
    }

    if (!nativeRO) {
      measure()
    }

    // Inside ResizeObserver, Blink has already finished layout for the frame, so
    // measuring directly is free (deferring to rAF ran on a dirty next frame).
    const resize = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(measure)
    resize?.observe(label)
    // MutationObserver runs as a microtask right after React mutates `data-active`
    // on a tab click (before layout). Coalescing past paint avoids forcing a
    // full-page synchronous reflow on every tab switch.
    const mutations =
      typeof MutationObserver === 'undefined' ? null : new MutationObserver(nativeRO ? schedulePostPaintMeasure : measure)
    mutations?.observe(label, { characterData: true, childList: true, subtree: true })
    const tab = label.closest("[role='tab']")
    if (tab) {
      mutations?.observe(tab, { attributes: true, attributeFilter: ['data-active'] })
    }

    let live = true
    const fonts = typeof document === 'undefined' ? undefined : document.fonts
    void fonts?.ready.then(() => {
      if (live) {
        if (nativeRO) {
          schedulePostPaintMeasure()
        } else {
          measure()
        }
      }
    })

    return () => {
      live = false

      if (idleId !== 0 && typeof window.cancelIdleCallback === 'function') {
        window.cancelIdleCallback(idleId)
      }

      if (timerId !== 0) {
        window.clearTimeout(timerId)
      }

      resize?.disconnect()
      mutations?.disconnect()
    }
  }, [label])

  return { setLabel, truncated }
}

/** Truncating label inside a `PaneTab`. `className` merges into the text span
 *  (e.g. `normal-case tracking-normal` for filenames). On a closeable tab the
 *  text clips instead of ellipsizing, so the hover mask can fade its right edge. */
export const PaneTabLabel = React.forwardRef<HTMLElement, PaneTabLabelProps>(function PaneTabLabel(
  { as = 'span', className, children, ...props },
  ref
) {
  const Comp = as as React.ElementType
  const { setLabel, truncated } = useLabelTruncated()

  return (
    <Comp
      className="flex h-full min-w-0 max-w-full items-center overflow-hidden px-2 text-left outline-none group-data-[vertical]/tab:h-auto group-data-[vertical]/tab:w-full group-data-[vertical]/tab:justify-center group-data-[vertical]/tab:py-2"
      data-slot="pane-tab-label"
      ref={ref}
      {...props}
    >
      <OverflowTip hoverable={false} label={children} placement="toolbar">
        <span
          className={cn(
            'block min-w-0 truncate font-medium tracking-wide uppercase group-data-[closeable]/tab:text-clip',
            className
          )}
          data-truncated={truncated ? 'true' : undefined}
          ref={setLabel}
        >
          {children}
        </span>
      </OverflowTip>
    </Comp>
  )
})

interface PaneTabStripProps extends React.ComponentProps<'div'> {
  /** The scrolling tab list — receives `role="tablist"`. */
  children: React.ReactNode
  /** Non-scrolling drag square just outside the scroller, before `trailing` (the zone's
   *  `HeaderDragReserve`): never inside the tablist, never after the zone's trailing actions. */
  dragReserve?: React.ReactNode
  /** Ref on the scroller itself, for `useActiveTabVisible`. */
  listRef?: React.Ref<HTMLDivElement>
  /** Non-scrolling trailing chrome pinned to the right (the minimize chevron). */
  trailing?: React.ReactNode
  /** Top-edge panel header shares the native window-control band. */
  titlebar?: boolean
}

/**
 * The horizontal tab bar every strip in the app sits in. Owns the bar's height
 * and surface, the scroll behaviour (hidden scrollbars, contained overscroll),
 * and the pinned trailing slot — so a new strip inherits all of it instead of
 * re-deriving the geometry and drifting out of alignment.
 *
 * Tabs go in `children` as `PaneTab`s; per-strip extras (drag handlers,
 * `data-zone-tabstrip`, drop carets) ride on the usual div props.
 */
function assignRef<T>(ref: React.Ref<T> | undefined, value: T | null): void {
  if (typeof ref === 'function') {
    ref(value)
  } else if (ref) {
    ref.current = value
  }
}

const OVERFLOW_EPSILON = 2

/** The strip's direction, with the document `dir` it was read under.
 *  Reads DOM `dir` attributes / inline style instead of `getComputedStyle` so
 *  tab-strip mounts never force a synchronous full-document style recalc. */
function readStripDirection(el: HTMLElement): { dir: string; rtl: boolean } {
  const docDir = typeof document === 'undefined' ? '' : document.documentElement.dir
  const explicit = el.style.direction || el.closest<HTMLElement>('[dir]')?.getAttribute('dir') || docDir

  return {
    dir: docDir,
    rtl: explicit.toLowerCase() === 'rtl'
  }
}

function useTabStripOverflow(scrollerRef: React.RefObject<HTMLDivElement | null>) {
  const [overflow, setOverflow] = React.useState({ left: false, right: false })
  // Direction changes with the document's `dir` (or a restyle that comes with a resize), so it is
  // cached: `getComputedStyle` on every scroll tick and mutation forced style resolution on each
  // one (HADESK-1008). Refreshed on mount, on a resize, and when the document dir attribute moved.
  const direction = React.useRef({ dir: '', rtl: false })
  const directionDirty = React.useRef(false)
  const frame = React.useRef(0)

  const measure = React.useCallback(() => {
    const el = scrollerRef.current

    if (!el) {
      return
    }

    const dir = typeof document === 'undefined' ? '' : document.documentElement.dir

    if (directionDirty.current || dir !== direction.current.dir) {
      direction.current = readStripDirection(el)
      directionDirty.current = false
    }

    // Chromium's RTL origin is the right edge: `scrollLeft` starts at 0 there
    // and runs negative toward the leftmost end, so the edges flip.
    const { rtl } = direction.current
    const max = Math.max(0, el.scrollWidth - el.clientWidth)
    const offset = Math.abs(el.scrollLeft)
    const left = rtl ? offset < max - OVERFLOW_EPSILON : el.scrollLeft > OVERFLOW_EPSILON
    const right = rtl ? offset > OVERFLOW_EPSILON : el.scrollLeft < max - OVERFLOW_EPSILON

    setOverflow(current => (current.left === left && current.right === right ? current : { left, right }))
  }, [scrollerRef])

  // Scroll, resize and mutation bursts (a drag reorders tabs one node at a time) collapse into one
  // read per frame instead of one forced layout per event.
  const scheduleMeasure = React.useCallback(() => {
    if (frame.current !== 0) {
      return
    }

    if (typeof requestAnimationFrame !== 'function') {
      measure()

      return
    }

    frame.current = requestAnimationFrame(() => {
      frame.current = 0
      measure()
    })
  }, [measure])

  React.useLayoutEffect(() => {
    const el = scrollerRef.current

    if (!el) {
      return
    }

    const nativeRO = hasNativeResizeObserver()

    if (!nativeRO) {
      direction.current = readStripDirection(el)
    } else {
      directionDirty.current = true
    }

    const onWheel = (event: WheelEvent) => {
      if (el.scrollWidth <= el.clientWidth + OVERFLOW_EPSILON) {
        return
      }

      if (event.deltaY !== 0 && Math.abs(event.deltaY) >= Math.abs(event.deltaX)) {
        event.preventDefault()
        el.scrollLeft += event.deltaY
        scheduleMeasure()
      }
    }

    const onScroll = () => scheduleMeasure()

    // In real browsers, ResizeObserver delivers the initial measurement right after
    // Blink's natural layout pass without forcing getComputedStyle/scrollWidth in useLayoutEffect.
    if (!nativeRO) {
      measure()
    }
    el.addEventListener('scroll', onScroll, { passive: true })
    el.addEventListener('wheel', onWheel, { passive: false })

    const onResize = () => {
      directionDirty.current = true
      scheduleMeasure()
    }
    const ro = typeof ResizeObserver === 'function' ? new ResizeObserver(onResize) : null
    ro?.observe(el)

    const mo =
      typeof MutationObserver === 'function' ? new MutationObserver(() => scheduleMeasure()) : null
    mo?.observe(el, { childList: true, subtree: true })

    return () => {
      if (frame.current !== 0) {
        cancelAnimationFrame(frame.current)
        frame.current = 0
      }

      el.removeEventListener('scroll', onScroll)
      el.removeEventListener('wheel', onWheel)
      ro?.disconnect()
      mo?.disconnect()
    }
  }, [measure, scheduleMeasure, scrollerRef])

  const scrollByDirection = React.useCallback(
    (stepDirection: -1 | 1) => {
      const el = scrollerRef.current

      if (!el) {
        return
      }

      const step = Math.max(120, Math.round(el.clientWidth * 0.65)) * stepDirection

      if (typeof el.scrollBy === 'function') {
        el.scrollBy({ behavior: 'smooth', left: step })
      } else {
        el.scrollLeft += step
      }

      scheduleMeasure()
    },
    [scheduleMeasure, scrollerRef]
  )

  return { overflow, scrollByDirection }
}

export const PaneTabStrip = React.forwardRef<HTMLDivElement, PaneTabStripProps>(function PaneTabStrip(
  { children, className, dragReserve, listRef, trailing, titlebar = false, ...props },
  ref
) {
  const scrollerRef = React.useRef<HTMLDivElement | null>(null)
  const { overflow, scrollByDirection } = useTabStripOverflow(scrollerRef)

  const bindList = React.useCallback(
    (node: HTMLDivElement | null) => {
      scrollerRef.current = node
      assignRef(listRef, node)
    },
    [listRef]
  )

  return (
    <div
      // Strip and active tab both sit on the sidebar surface, so the bar reads
      // as one piece of chrome with the titlebar above it. No bottom rule — the
      // active tab's primary underline is the only seam.
      className={cn(
        'group/pane-header relative flex min-w-0 shrink-0 select-none bg-(--ui-sidebar-surface-background) [--pane-tab-active-bg:var(--ui-sidebar-surface-background)]',
        titlebar ? 'h-full flex-1 [-webkit-app-region:drag]' : 'h-7 [-webkit-app-region:no-drag]',
        className
      )}
      // Marks the strip as a real drag container so styles.css carves its
      // tabs/`+`/tools out of the region (and nothing in content gets the rule).
      data-window-drag={titlebar ? '' : undefined}
      ref={ref}
      {...props}
    >
      {overflow.left ? (
        <button
          aria-label="Scroll tabs left"
          className="grid size-6 shrink-0 place-items-center self-center rounded-md text-(--ui-text-secondary) [-webkit-app-region:no-drag] hover:bg-(--ui-control-hover-background) hover:text-foreground focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-(--ui-accent)"
          data-slot="pane-tab-scroll-left"
          onClick={() => scrollByDirection(-1)}
          onPointerDown={event => event.stopPropagation()}
          type="button"
        >
          <Codicon aria-hidden name="chevron-left" size="0.75rem" />
        </button>
      ) : null}
      <div
        aria-orientation="horizontal"
        className="flex min-w-0 flex-1 overflow-x-auto overflow-y-hidden overscroll-x-contain [-ms-overflow-style:none] [scrollbar-width:none] [&::-webkit-scrollbar]:hidden"
        data-overflow-left={overflow.left || undefined}
        data-overflow-right={overflow.right || undefined}
        ref={bindList}
        role="tablist"
      >
        {children}
      </div>
      {overflow.right ? (
        <button
          aria-label="Scroll tabs right"
          className="grid size-6 shrink-0 place-items-center self-center rounded-md text-(--ui-text-secondary) [-webkit-app-region:no-drag] hover:bg-(--ui-control-hover-background) hover:text-foreground focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-(--ui-accent)"
          data-slot="pane-tab-scroll-right"
          onClick={() => scrollByDirection(1)}
          onPointerDown={event => event.stopPropagation()}
          type="button"
        >
          <Codicon aria-hidden name="chevron-right" size="0.75rem" />
        </button>
      ) : null}
      {dragReserve}
      {trailing}
    </div>
  )
})

/** A glyph button on a tab strip: the "+" and anything a pane contributes (a
 *  preview's console / DevTools). Callers pass DATA, never classes — the same
 *  contract as `TitlebarTool`, so every glyph on every strip matches. */
export interface PaneStripTool {
  active?: boolean
  disabled?: boolean
  icon: React.ReactNode
  id: string
  /** Tooltip text and accessible name. */
  label: string
  onSelect: () => void
}

/**
 * Renders one `PaneStripTool` through the app's `Button` + `Tip` primitives, the
 * way `TitlebarToolButton` does: ghost variant, no active background — state
 * reads from the glyph's own opacity, with `aria-pressed` carrying it for a11y.
 *
 * Pointerdown is claimed here so a click can never also activate or drag the
 * zone behind the strip.
 */
export function PaneStripGlyph({ active, disabled, icon, label, onSelect }: Omit<PaneStripTool, 'id'>) {
  return (
    <Tip label={label} placement="toolbar">
      <Button
        aria-label={label}
        aria-pressed={active ?? undefined}
        className={cn(
          'self-center bg-transparent select-none [-webkit-app-region:no-drag]',
          active ? 'opacity-100' : 'opacity-60 hover:opacity-100'
        )}
        disabled={disabled}
        onClick={onSelect}
        onPointerDown={event => event.stopPropagation()}
        size="icon-xs"
        type="button"
        variant="ghost"
      >
        {icon}
      </Button>
    </Tip>
  )
}

/** Close-verb enablement for `paneTabCloseItems` — how many tabs each verb hits. */
export interface PaneTabCloseCounts {
  all: number
  others: number
  right: number
}

interface PaneTabCloseItemsOptions {
  counts: PaneTabCloseCounts
  /** Omit a verb with nothing to close instead of showing it disabled. */
  hideDisabled?: boolean
  /** Omit to hide Close entirely (an uncloseable tab shows no dead action). */
  onClose?: () => void
  onCloseAll: () => void
  onCloseOthers: () => void
  onCloseToRight: () => void
}

/**
 * The four close verbs every tab menu offers — Close / others / to the right /
 * all — so a tab answers a right-click the same way wherever it lives. No ⌘W
 * hint on Close: the keybind closes the FOCUSED zone's active tab, so it would
 * be a lie on the inactive tab the user actually right-clicked.
 */
export function paneTabCloseItems(
  kit: MenuKit,
  { counts, hideDisabled = false, onClose, onCloseAll, onCloseOthers, onCloseToRight }: PaneTabCloseItemsOptions
) {
  const shown = (count: number) => !hideDisabled || count > 0

  return (
    <>
      {onClose &&
        renderActionItem(kit, {
          icon: 'close',
          label: translateNow('common.close'),
          onSelect: onClose
        })}
      {shown(counts.others) &&
        renderActionItem(kit, {
          disabled: !counts.others,
          icon: 'close-all',
          label: translateNow('zones.closeOthers'),
          onSelect: onCloseOthers
        })}
      {shown(counts.right) &&
        renderActionItem(kit, {
          disabled: !counts.right,
          icon: 'arrow-right',
          label: translateNow('zones.closeToRight'),
          onSelect: onCloseToRight
        })}
      {shown(counts.all) &&
        renderActionItem(kit, {
          disabled: !counts.all,
          icon: 'clear-all',
          label: translateNow('zones.closeAll'),
          onSelect: onCloseAll
        })}
    </>
  )
}
