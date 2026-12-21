import { useStore } from '@nanostores/react'
import type { ReactNode } from 'react'

import { $widthClass } from '@/app/redesign/breakpoints'
import { useSidebarEdges } from '@/app/shell/titlebar-controls'
import { TitlebarIcon } from '@/app/shell/titlebar-icon'
import { useI18n } from '@/i18n'

import { $openSheet, toggleShellSheet } from './shell-sheet'

/** The compact (<640px) window's one navigation control (HADESK-999).
 *
 *  Every surface that needs a way back into navigation renders this same button: a workspace page's
 *  header row, a page overlay's titlebar, and the chat's combined navigation + chats drawer. It is a
 *  44×44 hit target with a 20px glyph, whichever pointer the window has. `chats` names the chat's
 *  drawer, whose control also opens the chat list; pages open the global navigation sheet. */
export function CompactNavButton({ chats = false }: { chats?: boolean }) {
  const { t } = useI18n()
  const navOpen = useStore($openSheet) === 'nav'
  const { left } = useSidebarEdges()
  const open = chats ? left.open : navOpen
  const label = chats
    ? open
      ? t.simplifiedAgents.hideChats
      : t.simplifiedAgents.showChats
    : open
      ? t.titlebar.hideSidebar
      : t.titlebar.showSidebar

  return (
    <button
      aria-expanded={open}
      aria-label={label}
      className="portal-compact-nav-button [-webkit-app-region:no-drag]"
      data-slot="compact-nav-toggle"
      onClick={() => (chats ? left.toggle() : toggleShellSheet('nav'))}
      onPointerDown={event => event.stopPropagation()}
      type="button"
    >
      <TitlebarIcon name="menu" size="1em" />
    </button>
  )
}

/** The 48px row a page header opens with at compact width: the menu button before the title.
 *  Children follow the button in the same row (a detail page's Back, for instance). The row is
 *  CSS-gated to compact widths; callers may pass it unconditionally. */
export function CompactNavRow({ chats = false, children }: { chats?: boolean; children?: ReactNode }) {
  const compact = useStore($widthClass) === 'compact'

  if (!compact) {
    return null
  }

  return (
    <div className="portal-compact-nav-row" data-slot="compact-nav-row">
      <CompactNavButton chats={chats} />
      {children}
    </div>
  )
}
