import { Fragment, memo, type ReactNode, useEffect, useId, useState } from 'react'

import { Button } from '@/components/ui/button'
import { DisclosureCaret } from '@/components/ui/disclosure-caret'
import { TabDropdown } from '@/components/ui/tab-dropdown'
import { useI18n } from '@/i18n'
import type { IconComponent } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { usePortalShell } from '@/store/shell-variant'

import { PAGE_MAX_W } from '../layout-constants'

import { OVERLAY_TOP_CLEARANCE } from './overlay-view'
import { PageSidebarHead, usePageSidebarOpen } from './page-sidebar'

// The wide rail and the narrow dropdown swap at exactly the width where
// OverlaySplitLayout drops to a single column, so the rail never stacks. A route tile does the same
// swap from its own width (portal-layout.css, @container max-width: 48rem): the rail hides and the
// bar shows together, so no width leaves the page without its nav.
const RAIL_HIDDEN = 'max-[47.5rem]:hidden'
const BAR_HIDDEN = 'hidden max-[47.5rem]:flex'

interface OverlaySplitLayoutProps {
  children: ReactNode
  className?: string
}

interface OverlaySidebarProps {
  children: ReactNode
  className?: string
  /** A redesigned page's docked panel: the artwork shifts past it, as beside the chat sidebar (portal-artwork.css). */
  docked?: boolean
}

interface OverlayMainProps {
  children: ReactNode
  className?: string
}

interface OverlayNavItemProps {
  active: boolean
  current?: boolean
  /** Optional: filter/value rows (catalog facets) read as plain labels. */
  icon?: IconComponent
  /** Stable identity for the row, used as its `data-tour` handle. */
  id?: string
  label: string
  // Renders as an indented child of another nav item: smaller icon and a
  // lighter active state so it never competes with the boxed parent item.
  nested?: boolean
  /** Presentational only (e.g. `CheckboxMark`); the row stays the one control. */
  leading?: ReactNode
  /** Toggle rows (multi-select facets) announce their state. */
  pressed?: boolean
  onClick: () => void
  trailing?: ReactNode
}

export function OverlaySplitLayout({ children, className }: OverlaySplitLayoutProps) {
  return (
    <div
      className={cn(
        // Full-width single column when no OverlayNav is mounted (HADESK-265 Settings);
        // two columns on wide viewports when Classic/CommandCenter mounts [data-tour="overlay-nav"].
        'grid h-full min-h-0 flex-1 grid-cols-[minmax(0,1fr)] min-[47.5rem]:has-[>[data-tour="overlay-nav"]]:grid-cols-[var(--portal-panel-width,13rem)_minmax(0,1fr)] overflow-hidden bg-transparent max-[47.5rem]:grid-rows-[auto_minmax(0,1fr)]',
        className
      )}
      data-slot="overlay-split"
    >
      {children}
    </div>
  )
}

export function OverlaySidebar({ children, className, docked }: OverlaySidebarProps) {
  return (
    <aside
      className={cn(
        // The left links sit beside (not under) the floating close button, so
        // they ride up via the shorter shared OVERLAY_TOP_CLEARANCE (same line
        // as a Panel header) instead of main's taller X-clearance. The bg still
        // fills from the card's top edge, so there's no gap above the sidebar.
        'flex min-h-0 flex-col gap-0.5 overflow-y-auto bg-(--ui-sidebar-surface-background) px-2.5 pb-3',
        OVERLAY_TOP_CLEARANCE,
        className
      )}
      // Every overlay's left nav (settings, cron, profiles, agents) answers to
      // one name, so a tour can point at "the nav" without knowing which
      // overlay is open. See lib/tour.
      data-page-panel={docked ? '' : undefined}
      data-tour="overlay-nav"
    >
      {children}
    </aside>
  )
}

export function OverlayMain({ children, className }: OverlayMainProps) {
  return (
    <main
      className={cn(
        // Main sits UNDER the floating close button (top-right), so it keeps the
        // taller top pad to clear the X — unlike the sidebar / Panel header,
        // which sit to its left and ride up via OVERLAY_TOP_CLEARANCE. All four
        // paddings are 1/3 tighter than the raw values (×2/3): the wide/narrow
        // top clearance, the bottom gutter, and the horizontal clamp gutter
        // (inlined from PAGE_INSET_X so only overlay panes tighten, not the
        // shared page gutter). Narrow top drops toward the OverlayNav bar.
        'mx-auto flex min-h-0 w-full flex-1 flex-col overflow-hidden bg-transparent pb-2 pt-[calc((var(--titlebar-height)/2+1rem)*2/3)] max-[47.5rem]:pt-[calc(0.5rem*2/3)] px-[clamp(0.8333rem,2.6667vw,2.6667rem)]',
        PAGE_MAX_W,
        className
      )}
      data-slot="overlay-main"
    >
      {children}
    </main>
  )
}

export const OverlayNavItem = memo(function OverlayNavItem({
  active,
  current = active,
  icon: Icon,
  id,
  label,
  nested,
  leading,
  pressed,
  onClick,
  trailing
}: OverlayNavItemProps) {
  const redesign = usePortalShell()

  return (
    <button
      aria-current={current ? 'page' : undefined}
      aria-pressed={pressed}
      className={cn(
        'row-hover flex w-full shrink-0 items-center justify-start gap-2 rounded-md border px-2 text-left text-[length:var(--conversation-text-font-size)] font-normal transition-colors',
        // Classic rows are main's fixed 28px; the redesign's grow with its row token and text size.
        !redesign ? 'h-7' : nested ? 'min-h-7' : 'min-h-(--page-nav-row-height,1.75rem)',
        nested
          ? active
            ? current
              ? 'border-transparent bg-(--chrome-action-hover) font-medium text-foreground'
              : // Ancestor of the current page (a plugin whose sub-page is open):
                // named, not filled, so exactly one nested row reads as selected.
                'border-transparent bg-transparent font-medium text-foreground hover:bg-(--chrome-action-hover)'
            : 'border-transparent bg-transparent text-(--ui-text-tertiary) hover:bg-(--chrome-action-hover) hover:text-foreground'
          : active
            ? 'border-(--ui-stroke-tertiary) bg-(--ui-bg-tertiary) text-foreground'
            : 'border-transparent bg-transparent text-(--ui-text-secondary) hover:bg-(--chrome-action-hover) hover:text-foreground'
      )}
      // Names the row by its own id, so a tour can address one link
      // (`[data-tour="nav-models"]`) instead of guessing at nth-child.
      data-tour={id ? `nav-${id}` : undefined}
      onClick={onClick}
      type="button"
    >
      {leading}
      {Icon && (
        <Icon
          className={cn(
            'shrink-0',
            nested ? 'size-3.5' : 'size-4',
            active ? 'text-foreground/80' : 'text-muted-foreground/80'
          )}
        />
      )}
      <span className="min-w-0 flex-1 truncate">{label}</span>
      {trailing}
    </button>
  )
})

export interface OverlayNavLink {
  active: boolean
  icon: IconComponent
  id: string
  label: string
  onSelect: () => void
  /** Third level (a group child's own sub-pages, e.g. Settings ▸ Plugins ▸
   *  <plugin> ▸ <sub-page>): listed under the child while it is active. */
  children?: OverlayNavLink[]
}

export interface OverlayNavGroup extends OverlayNavLink {
  /** Sub-links: revealed by navigation or independently by the disclosure.
   *  Always listed (flattened + indented) in the narrow dropdown. */
  children?: OverlayNavLink[]
  /** Visual break before this group — a spacer on the rail, a separator in
   *  the dropdown. */
  gapBefore?: boolean
  /** A group with no page of its own (e.g. Settings ▸ Organization, whose
   *  children open modals): clicking the label toggles its children instead of
   *  navigating. `onSelect` is then unused on the wide rail. */
  toggleOnSelect?: boolean
}

// Data-driven pane nav: one model renders a persistent left rail on wide
// viewports and a single dropdown bar on narrow ones (matching the tab
// dropdown in PageSearchShell), so every OverlaySplitLayout pane degrades the
// same way instead of stacking its whole sidebar. Drop it in as the first
// child of an OverlaySplitLayout, before OverlayMain.
interface OverlayNavProps {
  footer?: ReactNode
  groups: OverlayNavGroup[]
  header?: ReactNode
  title?: string
  /** A related destination outside this rail (Settings → Agent settings), set off by a divider. */
  related?: ReactNode
  /** A control at the title's end (the redesign's settings search, 16292:16369). */
  titleAction?: ReactNode
}

export function OverlayNav({ footer, groups, header, related, title, titleAction }: OverlayNavProps) {
  const { t } = useI18n()
  const navId = useId()
  const [disclosures, setDisclosures] = useState<Record<string, boolean>>({})
  const activeGroup = groups.find(group => group.active)
  const activeGroupId = activeGroup?.id
  const activeChildId = activeGroup?.children?.find(child => child.active)?.id

  const toggleGroup = (group: OverlayNavGroup) => {
    setDisclosures(previous => ({
      ...previous,
      [group.id]: !(previous[group.id] ?? group.active)
    }))
  }

  // Route entry reveals its branch. Explicitly opened inactive branches stay
  // open, while automatically revealed branches fold when leaving them.
  useEffect(() => {
    if (!activeGroupId) {
      return
    }

    setDisclosures(previous => {
      if (previous[activeGroupId] !== false) {
        return previous
      }

      const next = { ...previous }
      delete next[activeGroupId]

      return next
    })
  }, [activeGroupId, activeChildId])

  const rows = (
    <>
      {header}
      {groups.map(group => {
        const hasChildren = Boolean(group.children?.length)
        const expanded = disclosures[group.id] ?? group.active
        const childrenId = `${navId}-${group.id}`

        return (
          <Fragment key={group.id}>
            {group.gapBefore && <div aria-hidden className="h-2" />}
            <div className="relative">
              <OverlayNavItem
                active={group.active}
                current={group.active && !group.children?.some(child => child.active)}
                icon={group.icon}
                id={group.id}
                label={group.label}
                onClick={() => {
                  if (hasChildren && group.toggleOnSelect) {
                    toggleGroup(group)
                    return
                  }
                  if (hasChildren) {
                    setDisclosures(previous => {
                      if (previous[group.id] !== false) {
                        return previous
                      }

                      const next = { ...previous }
                      delete next[group.id]

                      return next
                    })
                  }

                  group.onSelect()
                }}
                trailing={hasChildren ? <span aria-hidden className="w-4 shrink-0" /> : undefined}
              />
              {hasChildren && (
                <Button
                  aria-controls={childrenId}
                  aria-expanded={expanded}
                  aria-label={`${expanded ? t.common.collapse : t.common.expand}: ${group.label}`}
                  className="absolute right-0.5 top-1/2 -translate-y-1/2"
                  data-tour={`nav-toggle-${group.id}`}
                  onClick={() => setDisclosures(previous => ({ ...previous, [group.id]: !expanded }))}
                  size="icon-xs"
                  type="button"
                  variant="ghost"
                >
                  <DisclosureCaret open={expanded} />
                </Button>
              )}
            </div>
            {hasChildren && (
              <div
                className={cn('ml-3.5 flex flex-col gap-0.5 pl-1.5', !expanded && 'hidden')}
                hidden={!expanded}
                id={childrenId}
              >
                {group.children?.map(child => (
                  <Fragment key={child.id}>
                    <OverlayNavItem
                      active={child.active}
                      current={child.active && !child.children?.some(grandchild => grandchild.active)}
                      icon={child.icon}
                      id={child.id}
                      label={child.label}
                      nested
                      onClick={child.onSelect}
                    />
                    {child.active && Boolean(child.children?.length) && (
                      <div className="ml-3 flex flex-col gap-0.5 pl-1.5">
                        {child.children?.map(grandchild => (
                          <OverlayNavItem
                            active={grandchild.active}
                            icon={grandchild.icon}
                            id={grandchild.id}
                            key={grandchild.id}
                            label={grandchild.label}
                            nested
                            onClick={grandchild.onSelect}
                          />
                        ))}
                      </div>
                    )}
                  </Fragment>
                ))}
              </div>
            )}
          </Fragment>
        )
      })}
      {related && (
        <div className="mt-3 border-t border-(--ui-stroke-tertiary) pt-3" data-slot="overlay-nav-related">
          {related}
        </div>
      )}
      {footer && <div className="mt-auto flex items-center gap-1 pt-2">{footer}</div>}
    </>
  )

  return (
    <>
      {/* Only the redesign titles its column, and only there is the column the page's sidebar panel. */}
      {title ? (
        <OverlayPanelRail action={titleAction} title={title}>
          {rows}
        </OverlayPanelRail>
      ) : (
        <OverlaySidebar className={RAIL_HIDDEN}>{rows}</OverlaySidebar>
      )}

      {/* Narrow: ride the OverlayView titlebar strip so the dropdown shares the
          close button's row instead of taking its own. The bar is
          pointer-events-none (children opt back in) so the floating X underneath
          stays clickable; pr clears it (and the native caption buttons it now
          keeps clear of), no-drag beats the strip's drag region, and the height
          matches the strip so the trigger lines up with the X. */}
      <div
        className={cn(
          'pointer-events-none relative z-20 h-[calc(var(--titlebar-height)+0.1875rem)] items-center justify-between gap-2 pl-3 pr-[calc(max(var(--titlebar-tools-right,0.75rem),var(--window-controls-right,0px))+2.25rem)]',
          BAR_HIDDEN
        )}
        data-slot="overlay-nav-bar"
      >
        <div className="pointer-events-auto min-w-0 [-webkit-app-region:no-drag]">
          <TabDropdown
            align="start"
            items={groups.flatMap(group => {
              const isDisclosure = Boolean(group.toggleOnSelect && group.children?.length)
              const expanded = disclosures[group.id] ?? group.active
              const children = isDisclosure && !expanded ? [] : (group.children ?? [])

              return [
                {
                  active: group.active && !group.children?.some(child => child.active),
                  expanded: isDisclosure ? expanded : undefined,
                  icon: group.icon,
                  id: group.id,
                  keepOpen: isDisclosure,
                  label: group.label,
                  onSelect: isDisclosure ? () => toggleGroup(group) : group.onSelect,
                  separatorBefore: group.gapBefore
                },
                ...children.flatMap(child => [
                  {
                    active: child.active && !child.children?.some(grandchild => grandchild.active),
                    icon: child.icon,
                    id: child.id,
                    indent: true,
                    label: child.label,
                    onSelect: child.onSelect
                  },
                  ...(child.children ?? []).map(grandchild => ({
                    active: grandchild.active,
                    icon: grandchild.icon,
                    id: grandchild.id,
                    indent: true,
                    label: `${child.label} › ${grandchild.label}`,
                    onSelect: grandchild.onSelect
                  }))
                ])
              ]
            })}
          />
        </div>
        {footer && (
          <div className="pointer-events-auto flex shrink-0 items-center gap-1 [-webkit-app-region:no-drag]">
            {footer}
          </div>
        )}
      </div>
    </>
  )
}

/** The nav as the page's sidebar panel: it registers as one, so the band offers "Show sidebar" while
 *  it is folded away, and folds with it. */
function OverlayPanelRail({ action, children, title }: { action?: ReactNode; children: ReactNode; title: string }) {
  const open = usePageSidebarOpen()

  return (
    <OverlaySidebar className={cn(RAIL_HIDDEN, !open && 'hidden')} docked={open}>
      <PageSidebarHead action={action} title={title} />
      {children}
    </OverlaySidebar>
  )
}
