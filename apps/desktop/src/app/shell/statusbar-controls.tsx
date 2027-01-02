import { useStore } from '@nanostores/react'
import {
  type ComponentProps,
  createContext,
  Fragment,
  memo,
  type ReactNode,
  type PointerEvent as ReactPointerEvent,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState
} from 'react'
import { useNavigate } from 'react-router'

import {
  ContextMenu,
  ContextMenuCheckboxItem,
  ContextMenuContent,
  ContextMenuItem,
  ContextMenuLabel,
  ContextMenuSeparator,
  ContextMenuTrigger
} from '@/components/ui/context-menu'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { Tip, TipKeybindLabel, Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '@/components/ui/tooltip'
import { ContribRender } from '@/contrib/react/boundary'
import { useI18n } from '@/i18n'
import {
  handleExternalAnchorAuxClick,
  handleExternalAnchorClick,
  hasExternalOpener,
  openExternalLink
} from '@/lib/external-open'
import { Check } from '@/lib/icons'
import { useKeybindHint } from '@/lib/keybinds/use-keybind-hint'
import { cn } from '@/lib/utils'
import {
  $statusbarHiddenIds,
  isStatusbarLayoutDefault,
  resetStatusbarLayout,
  setStatusbarItemVisible,
  toggleStatusbarVisible
} from '@/store/statusbar-prefs'

// Shared chrome styling for interactive statusbar items (button / link / menu
// trigger). The 'text' variant intentionally omits hover/transition/disabled.
const STATUSBAR_ACTION_CLASS =
  'inline-flex h-full items-center gap-1 rounded-none px-1.5 text-[0.6875rem] text-(--ui-text-tertiary) transition-colors hover:bg-(--chrome-action-hover) hover:text-foreground disabled:cursor-default disabled:opacity-45'

/** Dismisses the open statusbar dropdown from inside element `menuContent`
 *  (render-fn content gets `close()` as an argument instead). */
export const StatusbarMenuCloseContext = createContext<() => void>(() => {})

function renderMenuContent(content: NonNullable<StatusbarItem['menuContent']>, close: () => void): ReactNode {
  if (typeof content === 'function') {
    return content(close)
  }

  return <StatusbarMenuCloseContext.Provider value={close}>{content}</StatusbarMenuCloseContext.Provider>
}

/** Set by a host whose chips can be dragged (the redesign's status bar). There a menu chip opens
 *  when a press is let go without becoming a drag, not at the press the way Radix's trigger does:
 *  Radix's press handler cancels the pointerdown the drag needs and would pop the menu under every
 *  drag. `pressBecameDrag` says whether the press being let go turned into a drag. Without a host
 *  (the classic bar) the trigger keeps Radix's behaviour. */
export const StatusbarDragHostContext = createContext<null | { pressBecameDrag: () => boolean }>(null)

/** What an opted-in readout shows until its first value arrives. */
export const STATUSBAR_WAITING = '—'

export interface StatusbarMenuItem {
  id: string
  icon?: ReactNode
  label: string
  checked?: boolean
  className?: string
  disabled?: boolean
  hidden?: boolean
  href?: string
  onSelect?: () => void
  separatorBefore?: boolean
  /** A submenu of further rows (it scrolls when long): the row opens it instead of selecting. */
  submenu?: readonly StatusbarMenuItem[]
  title?: string
  to?: string
}

export interface StatusbarItem {
  id: string
  /** Escape hatch: render an arbitrary node into the bar (own state, tooltip,
   *  events). When set, it OWNS the slot — label/variant/onSelect are ignored.
   *  This is how a plugin drops a full stateful React component into the bar. */
  render?: () => ReactNode
  label?: ReactNode
  detail?: ReactNode
  icon?: ReactNode
  /** The icon of the labelled row, for a readout that has none on the bar. */
  rowIcon?: ReactNode
  className?: string
  disabled?: boolean
  hidden?: boolean
  href?: string
  menuAlign?: 'center' | 'end' | 'start'
  menuClassName?: string
  // A render fn receives a `close()` to dismiss the popover from inside the content.
  menuContent?: ((close: () => void) => ReactNode) | ReactNode
  menuItems?: readonly StatusbarMenuItem[]
  onMenuOpenChange?: (open: boolean) => void
  onSelect?: (modifiers: StatusbarSelectModifiers) => void
  /** Keybind action id — when set, the tooltip shows the label + keybind hint. */
  actionId?: string
  title?: string
  to?: string
  variant?: 'action' | 'link' | 'menu' | 'text'
  /** Plain-text name for the bar's right-click show/hide menu. An item without
   *  one is never listed there and always shows — the safe default for plugin
   *  contributions that don't opt in. */
  toggleLabel?: string
  /** Listed in the menu but not switchable: the bar's own affordances (command
   *  center, update/version pills) would strand the user if they could be
   *  hidden from the surface that hides them. */
  lockedVisible?: boolean
}

export interface StatusbarSelectModifiers {
  shiftKey: boolean
}

export type StatusbarItemSide = 'left' | 'right'
export type SetStatusbarItemGroup = (id: string, items: readonly StatusbarItem[], side?: StatusbarItemSide) => void

interface StatusbarControlsProps extends ComponentProps<'footer'> {
  leftItems?: readonly StatusbarItem[]
  items?: readonly StatusbarItem[]
  sidebar?: boolean
}

export function StatusbarControls({ className, leftItems = [], items = [], sidebar = false, ...props }: StatusbarControlsProps) {
  const navigate = useNavigate()
  const hiddenIds = useStore($statusbarHiddenIds)

  const visible = (item: StatusbarItem) =>
    !item.hidden && (item.lockedVisible || !item.toggleLabel || !hiddenIds.includes(item.id))

  if (sidebar) {
    return (
      <div className="flex max-h-[min(32rem,60dvh)] flex-col gap-1 overflow-y-auto" data-slot="sidebar-status">
        {[...leftItems, ...items].filter(item => !item.hidden).map((item, index) => (
          <div className="flex min-h-8 shrink-0 empty:hidden [&>button]:min-h-8 [&>button]:w-full [&>button]:rounded-md [&>button]:text-xs [&>button>span.truncate]:flex-1 [&>div>span.truncate]:flex-1 [&>div]:min-h-8 [&>div]:w-full [&>a]:min-h-8 [&>a]:w-full" key={`${item.id}:${index}`}>
            <StatusbarItemView item={sidebarStatusItem(item)} navigate={navigate} />
          </div>
        ))}
      </div>
    )
  }

  return (
    <ContextMenu>
      <ContextMenuTrigger asChild>
        <footer
          className={cn(
            // Grow by the bottom safe-area inset so installed Android PWAs clear
            // gesture navigation; env() is 0 on desktop so the bar stays h-5.
            'flex h-[calc(1.25rem+env(safe-area-inset-bottom,0px))] shrink-0 items-stretch justify-between gap-2 bg-(--ui-sidebar-surface-background) px-1 pt-0 pb-[env(safe-area-inset-bottom,0px)] text-(--ui-text-tertiary) [-webkit-app-region:no-drag]',
            className
          )}
          data-slot="statusbar"
          {...props}
        >
          {/* `overflow-x-clip` (not `overflow-x-auto`) so a wide status item — for
              example "Connecting…" on a fresh/untitled session — can't paint a
              horizontal scrollbar across the bottom of the window. Items already
              `truncate` their labels, so clipping is the right behavior. */}
          <div className="flex min-w-0 items-stretch gap-0.5 overflow-x-clip">
            {leftItems.filter(visible).map(item => (
              <StatusbarItemView item={item} key={`left:${item.id}`} navigate={navigate} />
            ))}
          </div>
          <div className="flex min-w-0 items-stretch gap-0.5 overflow-x-clip">
            {items.filter(visible).map(item => (
              <StatusbarItemView item={item} key={`right:${item.id}`} navigate={navigate} />
            ))}
          </div>
        </footer>
      </ContextMenuTrigger>
      <StatusbarVisibilityMenu hiddenIds={hiddenIds} items={items} leftItems={leftItems} />
    </ContextMenu>
  )
}

/** Expand compact readouts into labelled rows without changing their actions. */
function sidebarStatusItem(item: StatusbarItem): StatusbarItem {
  const name = item.toggleLabel ?? item.title

  return {
    ...item,
    className: cn(item.className, '!w-full !justify-start !px-2'),
    icon: item.icon ?? item.rowIcon,
    label: name ? (
      <span className="flex min-w-0 flex-1 items-center justify-between gap-3">
        <span className="truncate">{name}</span>
        {item.label && item.label !== name && <span className="truncate text-(--ui-text-tertiary)">{item.label}</span>}
      </span>
    ) : item.label
  }
}

/** The show/hide checkboxes and the reset row, in bar order and deduped by id.
 *  Shared with the redesign's own bar menu: item visibility is one preference
 *  (`$statusbarHiddenIds`), so it stays one list. An item without a
 *  `toggleLabel` never opted into the list; a locked one is listed but stuck on. */
export function StatusbarVisibilityRows({
  hiddenIds,
  items
}: {
  hiddenIds: readonly string[]
  items: readonly StatusbarItem[]
}) {
  const { t } = useI18n()
  const copy = t.shell.statusbar

  // Deduped by id: an item can legitimately appear in both clusters across
  // renders (contributions move sides), and a repeated checkbox would let one
  // row's toggle silently contradict the other's.
  const toggles = useMemo(() => {
    const seen = new Set<string>()

    return items.filter(item => {
      if (!item.toggleLabel || seen.has(item.id)) {
        return false
      }

      seen.add(item.id)

      return true
    })
  }, [items])

  if (toggles.length === 0) {
    return null
  }

  return (
    <>
      <ContextMenuLabel>{copy.customizeTitle}</ContextMenuLabel>
      <ContextMenuSeparator />
      {toggles.map(item => (
        <ContextMenuCheckboxItem
          checked={item.lockedVisible || !hiddenIds.includes(item.id)}
          disabled={item.lockedVisible}
          key={item.id}
          onCheckedChange={checked => setStatusbarItemVisible(item.id, checked)}
          // Radix closes the menu on select; keep it open so several items can
          // be toggled in one pass (this is a preferences surface, not a
          // command list).
          onSelect={event => event.preventDefault()}
        >
          <span className="truncate">{item.toggleLabel}</span>
        </ContextMenuCheckboxItem>
      ))}
      <ContextMenuSeparator />
      {/* Disabled rather than hidden when nothing is customized: the row is
          also how you find out there IS a shipped layout to get back to.
          Groups with the other bar-wide rows — both act on the bar, not an item. */}
      <ContextMenuItem
        disabled={isStatusbarLayoutDefault(hiddenIds)}
        onSelect={event => {
          event.preventDefault()
          resetStatusbarLayout()
        }}
      >
        <span className="truncate">{copy.resetStatusbar}</span>
      </ContextMenuItem>
    </>
  )
}

/** Right-click the bar to choose what it shows. Lists every item that named
 *  itself with `toggleLabel`, in bar order (left cluster then right), so the
 *  menu reads like the surface it edits. Hiding the whole bar lives at the
 *  bottom — VS Code puts it on the same context menu. */
function StatusbarVisibilityMenu({
  hiddenIds,
  items,
  leftItems
}: {
  hiddenIds: readonly string[]
  items: readonly StatusbarItem[]
  leftItems: readonly StatusbarItem[]
}) {
  const { t } = useI18n()
  const copy = t.shell.statusbar

  return (
    <ContextMenuContent className="w-52">
      <StatusbarVisibilityRows hiddenIds={hiddenIds} items={[...leftItems, ...items]} />
      <ContextMenuItem onSelect={toggleStatusbarVisible}>
        <span className="truncate">{copy.hideStatusbar}</span>
        <StatusbarHideHint />
      </ContextMenuItem>
    </ContextMenuContent>
  )
}

/** The live ⌘⇧S hint on the hide row — the way back once the bar is gone. */
const STATUSBAR_MENU_ROW_CLASS = 'gap-2 text-foreground focus:bg-accent [&_svg]:size-4'

function StatusbarMenuRowContent({ item }: { item: StatusbarMenuItem }) {
  return (
    <>
      {item.icon}
      <span className="min-w-0 flex-1 truncate">{item.label}</span>
      {item.checked && <Check className="ml-auto size-3.5 shrink-0 opacity-80" />}
    </>
  )
}

/** One row of a statusbar item's menu: a link, an action, or a submenu of further rows. */
function StatusbarMenuRow({ item, navigate }: { item: StatusbarMenuItem; navigate: ReturnType<typeof useNavigate> }) {
  if (item.submenu) {
    return (
      <DropdownMenuSub>
        <DropdownMenuSubTrigger className={cn(STATUSBAR_MENU_ROW_CLASS, item.className)} disabled={item.disabled}>
          {item.icon}
          <span className="min-w-0 flex-1 truncate">{item.label}</span>
        </DropdownMenuSubTrigger>
        <DropdownMenuSubContent className="w-56">
          {item.submenu
            .filter(child => !child.hidden)
            .map(child => (
              <StatusbarMenuRow item={child} key={child.id} navigate={navigate} />
            ))}
        </DropdownMenuSubContent>
      </DropdownMenuSub>
    )
  }

  return (
    <DropdownMenuItem
      // The checkmark names the current choice (the chat's own project) for assistive tech too.
      aria-current={item.checked || undefined}
      className={cn(STATUSBAR_MENU_ROW_CLASS, item.className)}
      disabled={item.disabled}
      onSelect={() => {
        if (item.to) {
          void navigate(item.to)
        }

        if (item.href && hasExternalOpener()) {
          openExternalLink(item.href)
        }

        item.onSelect?.()
      }}
    >
      {item.href ? (
        <a
          className="inline-flex w-full items-center gap-2"
          href={item.href}
          onAuxClick={event => handleExternalAnchorAuxClick(event, item.href)}
          onClick={event => {
            // Cancel native browser/Electron target="_blank" navigation without setting
            // SyntheticEvent.defaultPrevented, so Radix DropdownMenuItem still runs onSelect
            // (which calls openExternalLink once and closes the menu).
            if (!event.defaultPrevented && hasExternalOpener()) {
              event.nativeEvent.preventDefault()
            }
          }}
          rel="noreferrer"
          target="_blank"
        >
          <StatusbarMenuRowContent item={item} />
        </a>
      ) : (
        <StatusbarMenuRowContent item={item} />
      )}
    </DropdownMenuItem>
  )
}

function StatusbarHideHint() {
  const hint = useKeybindHint('view.toggleStatusbar')

  return hint ? <span className="ml-auto pl-2 text-(--ui-text-quaternary)">{hint}</span> : null
}

/** Memoized: `useStatusbarItems` rebuilds the item array whenever ANY of its
 *  inputs change, but each individual item object is usually identical across
 *  those rebuilds. Without this, one changed item (the running timer, say)
 *  re-rendered every other item in the bar — measured at 1,446 wasted renders
 *  of 2,174 during a five-tab streaming run. `navigate` is stable for the
 *  router's lifetime, so item identity is the only real input. */
export const StatusbarItemView = memo(function StatusbarItemView({
  item,
  navigate
}: {
  item: StatusbarItem
  navigate: ReturnType<typeof useNavigate>
}) {
  const [menuOpen, setMenuOpen] = useState(false)
  const dragHost = useContext(StatusbarDragHostContext)
  // The document listeners of a press still waiting for its release; dropped on unmount so a late
  // release never reaches a chip that is gone.
  const disposePress = useRef<(() => void) | null>(null)

  useEffect(() => () => disposePress.current?.(), [])

  // Render escape hatch: the contribution owns its own chrome/state/tooltip.
  if (item.render) {
    return <ContribRender render={item.render} />
  }

  const tooltipLabel = item.actionId ? <TipKeybindLabel actionId={item.actionId} text={item.title} /> : item.title

  const content = (
    <>
      {item.icon}
      {item.label && <span className="truncate">{item.label}</span>}
      {item.detail && <span className="truncate text-muted-foreground/80">{item.detail}</span>}
    </>
  )

  if (item.variant === 'menu' && (item.menuContent || !!item.menuItems?.length)) {
    const changeMenuOpen = (next: boolean) => {
      setMenuOpen(next)
      item.onMenuOpenChange?.(next)
    }

    // In a drag host the press only arms: the release opens (or closes) the menu unless the press
    // became a drag. Keys stay with Radix; a click without a pointer press (assistive tech) toggles.
    const openOnRelease = dragHost
      ? {
          onClick: (event: { detail: number }) => {
            if (event.detail === 0) {
              changeMenuOpen(!menuOpen)
            }
          },
          onPointerDown: (event: ReactPointerEvent<HTMLButtonElement>) => {
            if (event.button !== 0 || event.ctrlKey) {
              return
            }

            // Still claimed from Radix (which would toggle on press) even when the press is ignored.
            event.preventDefault()

            // A second finger's press neither arms a release of its own nor replaces the first one's.
            if (!event.isPrimary) {
              return
            }

            disposePress.current?.()

            const wasOpen = menuOpen
            const activePointerId = event.pointerId
            const doc = event.currentTarget.ownerDocument

            const dispose = () => {
              doc.removeEventListener('pointerup', settle)
              doc.removeEventListener('pointercancel', settle)

              if (disposePress.current === dispose) {
                disposePress.current = null
              }
            }

            const settle = (released: PointerEvent) => {
              if (released.pointerId !== activePointerId) {
                return
              }

              dispose()

              if (released.type === 'pointerup' && !dragHost.pressBecameDrag()) {
                changeMenuOpen(!wasOpen)
              }
            }

            doc.addEventListener('pointerup', settle)
            doc.addEventListener('pointercancel', settle)
            disposePress.current = dispose
          }
        }
      : undefined

    // The `Tip` helper can't wrap a menu: its TooltipTrigger needs a DOM child,
    // but DropdownMenu's Root renders no element, so the hover listeners never
    // land on the button and the tooltip silently never shows. Compose the two
    // trigger Slots directly onto the same <button> instead (both asChild), the
    // way profile-switcher.tsx stacks Popover/ContextMenu/Tooltip triggers.
    const trigger = (
      <DropdownMenuTrigger asChild {...openOnRelease}>
        <button className={cn(STATUSBAR_ACTION_CLASS, item.className)} disabled={item.disabled} type="button">
          {content}
        </button>
      </DropdownMenuTrigger>
    )

    return (
      <DropdownMenu onOpenChange={changeMenuOpen} open={menuOpen}>
        {item.title ? (
          <TooltipProvider delayDuration={0}>
            <Tooltip>
              <TooltipTrigger asChild>{trigger}</TooltipTrigger>
              <TooltipContent>{tooltipLabel}</TooltipContent>
            </Tooltip>
          </TooltipProvider>
        ) : (
          trigger
        )}
        <DropdownMenuContent
          align={item.menuAlign ?? 'start'}
          className={cn('w-56', item.menuContent && 'p-0', item.menuClassName)}
          side="top"
          sideOffset={8}
        >
          {item.menuContent
            ? renderMenuContent(item.menuContent, () => setMenuOpen(false))
            : (item.menuItems ?? [])
                .filter(menuItem => !menuItem.hidden)
                .map((menuItem, index) => (
                  <Fragment key={menuItem.id}>
                    {index > 0 && menuItem.separatorBefore && <DropdownMenuSeparator />}
                    <StatusbarMenuRow item={menuItem} navigate={navigate} />
                  </Fragment>
                ))}
        </DropdownMenuContent>
      </DropdownMenu>
    )
  }

  if (item.variant === 'text' && !item.onSelect && !item.to && !item.href) {
    return (
      <Tip label={tooltipLabel}>
        <div
          className={cn(
            'inline-flex h-full items-center gap-1 px-1.5 text-[0.6875rem] text-(--ui-text-tertiary)',
            item.className
          )}
        >
          {content}
        </div>
      </Tip>
    )
  }

  if (item.href || item.variant === 'link') {
    return (
      <Tip label={tooltipLabel}>
        <a
          className={cn(STATUSBAR_ACTION_CLASS, item.className)}
          href={item.href}
          onAuxClick={event => handleExternalAnchorAuxClick(event, item.href)}
          onClick={event => handleExternalAnchorClick(event, item.href)}
          rel="noreferrer"
          target="_blank"
        >
          {content}
        </a>
      </Tip>
    )
  }

  return (
    <Tip label={tooltipLabel}>
      <button
        className={cn(STATUSBAR_ACTION_CLASS, item.className)}
        disabled={item.disabled}
        onClick={event => {
          if (item.to) {
            navigate(item.to)
          }

          item.onSelect?.({ shiftKey: event.shiftKey })
        }}
        type="button"
      >
        {content}
      </button>
    </Tip>
  )
})
