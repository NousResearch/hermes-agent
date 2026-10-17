import { useStore } from '@nanostores/react'
import type * as React from 'react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { useLocation } from 'react-router'

import { Codicon } from '@/components/ui/codicon'
import { ContextMenu, ContextMenuContent, ContextMenuTrigger } from '@/components/ui/context-menu'
import { KbdGroup } from '@/components/ui/kbd'
import { SidebarMenu, SidebarMenuButton, SidebarMenuItem } from '@/components/ui/sidebar'
import { TipKeybindLabel } from '@/components/ui/tooltip'
import { useContributions } from '@/contrib/react/use-contributions'
import { useI18n } from '@/i18n'
import { comboTokens } from '@/lib/keybinds/combo'
import { cn } from '@/lib/utils'
import { recordAction } from '@/store/desktop-metrics'
import { $bindings } from '@/store/keybinds'
import { $newChatProfile } from '@/store/profile'
import { openRouteTile } from '@/store/route-tiles'
import {
  applySidebarNavOrganizer,
  moveSidebarNavItem,
  resolveSidebarNavOrganizer,
  SIDEBAR_NAV_ORGANIZER_AREA,
  type SidebarNavOrganizerContribution
} from '@/store/sidebar-nav'

import type { AppView } from '../../routes'
import type { SidebarNavItem } from '../../types'
import { type NewSessionSplitHandler, startNewSessionDrag } from '../new-session-drag'

import { navItemActive, NavItemTrailing } from './nav-items'
import { CONTEXT_SPLIT_KIT, SplitSubmenu } from './split-submenu'

interface SidebarNavMenuProps {
  navItems: SidebarNavItem[]
  currentView: AppView
  onNavigate: (item: SidebarNavItem) => void
  onNewSessionSplit: NewSessionSplitHandler
}

/** The classic sidebar's nav rows. Without a `sidebarNav.organizer`
 *  contribution this is the plain list; with one, rows gain a reorder grip
 *  and the organizer's grouped rows collapse under a "More" header. */
export function SidebarNavMenu({ navItems, currentView, onNavigate, onNewSessionSplit }: SidebarNavMenuProps) {
  const { t } = useI18n()
  const s = t.sidebar
  const { pathname } = useLocation()
  const newSessionCombo = useStore($bindings)['session.new']?.[0]
  const newSessionKbd = newSessionCombo ? comboTokens(newSessionCombo) : []
  const [newSessionKbdFlash, setNewSessionKbdFlash] = useState(false)

  // Flash the ⌘N hint full-opacity (no transition) for the press, so hitting
  // the shortcut visibly pings its affordance in the sidebar.
  useEffect(() => {
    let timeout: ReturnType<typeof setTimeout> | undefined

    const onShortcut = () => {
      setNewSessionKbdFlash(true)
      clearTimeout(timeout)
      timeout = setTimeout(() => setNewSessionKbdFlash(false), 140)
    }

    window.addEventListener('hermes:new-session-shortcut', onShortcut)

    return () => {
      window.removeEventListener('hermes:new-session-shortcut', onShortcut)
      clearTimeout(timeout)
    }
  }, [])

  const navOrganizers = useContributions(SIDEBAR_NAV_ORGANIZER_AREA)
  const navLayout = useMemo(() => applySidebarNavOrganizer(navItems, navOrganizers), [navItems, navOrganizers])
  const organizer = resolveSidebarNavOrganizer(navOrganizers)?.data as SidebarNavOrganizerContribution | undefined
  const draggingNavId = useRef<string | null>(null)
  const [draggingNav, setDraggingNav] = useState(false)
  const suppressNavClick = useRef(false)

  const moveNav = (id: string, lane: 'main' | 'group', beforeId?: string) => {
    if (!organizer) {
      return
    }

    organizer.onChange(
      moveSidebarNavItem(
        organizer.state,
        navItems.map(item => item.id),
        id,
        lane,
        beforeId
      )
    )
  }

  const dropNav = (event: React.DragEvent, lane: 'main' | 'group', beforeId?: string) => {
    const id = draggingNavId.current

    if (!id) {
      return
    }

    event.preventDefault()
    event.stopPropagation()
    moveNav(id, lane, beforeId)
    draggingNavId.current = null
    setDraggingNav(false)
    suppressNavClick.current = true
    window.setTimeout(() => {
      suppressNavClick.current = false
    }, 0)
  }

  const renderNavItems = (items: readonly SidebarNavItem[], lane: 'main' | 'group') =>
    items.map(item => {
      const isInteractive = Boolean(item.action) || Boolean(item.route)

      const active = navItemActive(item, currentView, pathname)

      const isNewSession = item.id === 'new-session'

      const button = (
        <SidebarMenuButton
          aria-disabled={!isInteractive}
          className={cn(
            // The zone titlebar is the drag chrome ABOVE this body, so
            // the row declares no window-drag region of its own (a
            // `no-drag` in a scroller folds over the titlebar once
            // scrolled; see the window-drag carve-out in styles.css).
            'flex h-7 w-full justify-start gap-2 rounded-md border border-transparent px-2 text-left text-[0.8125rem] font-medium text-(--ui-text-secondary) transition-colors duration-100 ease-out hover:bg-(--ui-control-hover-background) hover:text-foreground hover:transition-none',
            active &&
              'border-(--ui-stroke-tertiary) bg-(--ui-control-active-background) text-foreground shadow-none hover:border-(--ui-stroke-tertiary)!',
            !isInteractive && 'cursor-default hover:border-transparent hover:bg-transparent hover:text-inherit'
          )}
          // A tip anchored to the label points at the end of the
          // word; the row is what it's actually about.
          data-tip-region=""
          onClick={() => {
            if (suppressNavClick.current) {
              return
            }

            // A plain new session lands in whatever profile the live
            // gateway is on (= the active switcher context). null →
            // no swap. The switcher header is the single place to
            // change which profile that is.
            if (isNewSession) {
              $newChatProfile.set(null)
            }

            if (item.keybindActionId) {
              recordAction(item.keybindActionId, 'click')
            }

            onNavigate(item)
          }}
          onPointerDown={event => {
            // The "New session" row is a drag source too: drag it onto
            // a chat zone's tab strip / edge / center to create the
            // session exactly there (stack / split). The pointer drag
            // session owns the gesture — a sub-threshold release falls
            // through to the onClick above (ordinary new session), and
            // an engaged drag suppresses that click so it never
            // double-creates. The create callback sets $newChatProfile
            // itself (the suppressed click can't), so a dragged new
            // session lands in the same profile a click would.
            if (!isNewSession) {
              return
            }

            startNewSessionDrag(placement => {
              $newChatProfile.set(null)
              onNewSessionSplit(placement.dir, { anchor: placement.anchor, before: placement.before })
            }, event)
          }}
          tooltip={
            item.keybindActionId
              ? {
                  children: <TipKeybindLabel actionId={item.keybindActionId} text={s.nav[item.id] ?? item.label} />
                }
              : (s.nav[item.id] ?? item.label)
          }
          type="button"
        >
          <item.icon className="size-4 shrink-0 text-[color-mix(in_srgb,currentColor_72%,transparent)]" />
          {/* Shrink-to-fit, not flex-1: the label carries the row's
                        `data-tour` handle, and anything anchored to it should
                        land at the end of the WORD, not out at the sidebar's
                        edge. Still truncates — `min-w-0` lets it shrink past
                        its content when the rail is narrow — and the trailing
                        chip's `ml-auto` was already doing the pushing that
                        `flex-1` looked like it was for.
                        Its own `sidebar-nav-` namespace: the overlay nav owns
                        `nav-<id>`, and both are on screen with Settings open. */}
          <span className="min-w-0 truncate" data-tip-arrow-only="" data-tour={`sidebar-nav-${item.id}`}>
            {s.nav[item.id] ?? item.label}
          </span>
          <NavItemTrailing item={item} />
          {isNewSession && (
            <KbdGroup
              className={cn('ml-auto opacity-55', newSessionKbdFlash && 'opacity-100!')}
              keys={newSessionKbd}
              size="sm"
            />
          )}
        </SidebarMenuButton>
      )

      // New session + route-backed pages can open in a split —
      // right-click for the directional "Open in split" submenu.
      return (
        <SidebarMenuItem
          key={item.id}
          onDragOver={
            navLayout
              ? event => {
                  if (draggingNavId.current) {
                    event.preventDefault()
                  }
                }
              : undefined
          }
          onDrop={navLayout ? event => dropNav(event, lane, item.id) : undefined}
        >
          {navLayout && (
            <button
              aria-description={`Use arrow keys to move. Press Enter or Space to move to ${lane === 'main' ? 'More' : 'the main list'}.`}
              aria-label={`Reorder ${s.nav[item.id] ?? item.label}`}
              className="absolute right-2 top-1 z-10 grid size-5 cursor-grab place-items-center rounded text-(--ui-text-tertiary) hover:text-foreground focus-visible:outline focus-visible:outline-(--ui-accent)"
              draggable
              onClick={event => {
                event.stopPropagation()

                if (!suppressNavClick.current) {
                  moveNav(item.id, lane === 'main' ? 'group' : 'main')
                }
              }}
              onDragEnd={() => {
                draggingNavId.current = null
                setDraggingNav(false)
                suppressNavClick.current = true
                window.setTimeout(() => {
                  suppressNavClick.current = false
                }, 0)
              }}
              onDragStart={event => {
                draggingNavId.current = item.id
                setDraggingNav(true)
                event.dataTransfer.effectAllowed = 'move'
                event.dataTransfer.setData('text/plain', item.id)
              }}
              onKeyDown={event => {
                const siblings = lane === 'main' ? navLayout.main : navLayout.group
                const index = siblings.findIndex(row => row.id === item.id)

                if (event.key === 'ArrowRight' && lane === 'main') {
                  moveNav(item.id, 'group')
                } else if (event.key === 'ArrowLeft' && lane === 'group') {
                  moveNav(item.id, 'main')
                } else if (event.key === 'ArrowUp' && index > 0) {
                  moveNav(item.id, lane, siblings[index - 1].id)
                } else if (event.key === 'ArrowDown' && index < siblings.length - 1) {
                  moveNav(item.id, lane, siblings[index + 2]?.id)
                } else {
                  return
                }

                event.preventDefault()
                event.stopPropagation()
              }}
              type="button"
            >
              <Codicon className="size-3.5" name="gripper" />
            </button>
          )}
          {isNewSession || item.route ? (
            <ContextMenu>
              <ContextMenuTrigger asChild>{button}</ContextMenuTrigger>
              <ContextMenuContent aria-label={s.nav[item.id] ?? item.label}>
                <SplitSubmenu
                  kit={CONTEXT_SPLIT_KIT}
                  label={s.row.openInSplit}
                  onSplit={dir => {
                    if (isNewSession) {
                      onNewSessionSplit(dir)
                    } else if (item.route) {
                      openRouteTile(item.route, dir)
                    }
                  }}
                />
              </ContextMenuContent>
            </ContextMenu>
          ) : (
            button
          )}
        </SidebarMenuItem>
      )
    })

  return (
    <SidebarMenu
      className="gap-px"
      onDragOver={
        navLayout
          ? event => {
              if (draggingNavId.current) {
                event.preventDefault()
              }
            }
          : undefined
      }
      onDrop={navLayout ? event => dropNav(event, 'main') : undefined}
    >
      {renderNavItems(navLayout?.main ?? navItems, 'main')}
      {navLayout && draggingNav && (
        <SidebarMenuItem>
          <div
            aria-label="Drop at end of main list"
            className="flex h-7 w-full items-center justify-center rounded-md border border-dashed border-(--ui-accent) text-xs text-(--ui-text-secondary)"
            onDragOver={event => {
              if (draggingNavId.current) {
                event.preventDefault()
              }
            }}
            onDrop={event => dropNav(event, 'main')}
            role="region"
          >
            Drop at end of main list
          </div>
        </SidebarMenuItem>
      )}
      {navLayout && (
        <SidebarMenuItem
          onDragOver={event => {
            if (draggingNavId.current) {
              event.preventDefault()
            }
          }}
          onDrop={event => dropNav(event, 'group')}
        >
          <button
            aria-expanded={navLayout.expanded}
            className="flex h-7 w-full items-center gap-2 rounded-md px-2 text-left text-[0.8125rem] text-(--ui-text-secondary) hover:bg-(--ui-control-hover-background)"
            onClick={() => organizer?.onChange({ ...organizer.state, expanded: !navLayout.expanded })}
            type="button"
          >
            <Codicon className="size-4" name={navLayout.expanded ? 'chevron-down' : 'chevron-right'} />
            <span>More</span>
            <span className="ml-auto text-(--ui-text-tertiary)">{navLayout.group.length}</span>
          </button>
        </SidebarMenuItem>
      )}
      {navLayout?.expanded && renderNavItems(navLayout.group, 'group')}
    </SidebarMenu>
  )
}
