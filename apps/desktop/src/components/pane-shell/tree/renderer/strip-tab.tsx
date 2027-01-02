/**
 * One tab of a zone's horizontal strip.
 *
 * The zone draws its tabs in a loop and re-renders on every switch, so a tab may only take props
 * that move when THIS tab changes: scalars, its contribution, and the zone's row handlers (the
 * same object every render). A switch then draws the tab that was left and the one entered.
 */

import { type FocusEvent, type KeyboardEvent, memo, type PointerEvent, type ReactNode } from 'react'

import { Codicon } from '@/components/ui/codicon'
import { PaneTab, PaneTabLabel } from '@/components/ui/pane-tab'
import type { Contribution } from '@/contrib/types'
import { proseLanguage } from '@/lib/prose-language'
import { sameNode, samePropsBy } from '@/lib/same-props'

import { TabKeyHint } from '../tab-key-hints'

import { paneChrome } from './track-model'
import { useTabClipped } from './use-tab-clipped'

/** The built-in tools: each has an icon of its own (app/contrib/controller.tsx). */
const TOOL_TABS = new Set(['files', 'review', 'terminal'])

/** A plugin's own tab: a pane it registers, or a workspace it opens (sdk/open-workspace.ts). */
const isPluginTab = (paneId: string, pane: Contribution | undefined) =>
  paneId.startsWith('plugin-workspace:') || !!pane?.source?.startsWith('plugin:')

export interface StripTabHandlers {
  onActivate: (paneId: string) => void
  onBlur: (paneId: string, event: FocusEvent<HTMLDivElement>) => void
  onClose: (paneId: string) => void
  onFocus: (paneId: string, event: FocusEvent<HTMLDivElement>) => void
  onKeyDown: (paneId: string, event: KeyboardEvent<HTMLDivElement>) => void
  onPress: (paneId: string, event: PointerEvent<HTMLDivElement>) => void
}

interface StripTabProps {
  /** The pane on screen: the tab merges into it. Never while the zone is minimized. */
  active: boolean
  /** The zone's chosen pane, minimized or not. */
  chosen: boolean
  closeable: boolean
  groupId: string
  handlers: StripTabHandlers
  /** The tab's drawn name and lead: self-subscribing nodes, resolved by the zone so a pane that
   *  answers differently (a draft that got a real title) is seen here. */
  label: ReactNode
  lead: ReactNode
  pane: Contribution | undefined
  paneId: string
  pinned: boolean
  /** The redesigned shell: a tab the strip cuts off offers no close button (portal-shell.css). */
  portal: boolean
  selected: boolean
  slot: number
  /** The strip's one Tab-key stop. */
  tabStop: boolean
  title: string
}

export const StripTab = memo(
  function StripTab({
    active,
    chosen,
    closeable,
    groupId,
    handlers,
    label,
    lead,
    pane,
    paneId,
    pinned,
    portal,
    selected,
    slot,
    tabStop,
    title
  }: StripTabProps) {
    const chrome = paneChrome(pane)
    const [clipped, tabRef] = useTabClipped(portal)
    const plugin = isPluginTab(paneId, pane) && !chrome.conversation
    // A tool or plugin tab's × takes the place of its leading icon (portal-shell.css), so it sits at one spot
    // whichever tab is in front and never covers the name. Chats, pages and Logs keep theirs at the end.
    const iconLane = portal && closeable && (plugin || (TOOL_TABS.has(paneId) && !!chrome.tabLead))
    // A plugin pane that names no icon gets a stand-in, so it has the lane too.
    const icon = chrome.tabLead ? lead : iconLane ? <Codicon name="extensions" size="0.8125rem" /> : null

    const tab = (
      <PaneTab
        active={active}
        aria-describedby={chrome.tabDescription ? `${paneId}-tab-description` : undefined}
        aria-label={title}
        aria-selected={chosen}
        data-clipped={clipped || undefined}
        data-icon-lane={iconLane || undefined}
        data-pane-tab-id={paneId}
        data-pinned-tab={pinned || undefined}
        data-tree-tab={paneId}
        lang={proseLanguage(title)}
        onActivate={() => handlers.onActivate(paneId)}
        onBlur={event => handlers.onBlur(paneId, event)}
        onClose={closeable ? () => handlers.onClose(paneId) : undefined}
        onFocus={event => handlers.onFocus(paneId, event)}
        onKeyDown={event => handlers.onKeyDown(paneId, event)}
        onPointerDown={event => handlers.onPress(paneId, event)}
        ref={tabRef}
        role="tab"
        selected={selected}
        style={{ cursor: pinned ? 'pointer' : 'grab' }}
        tabIndex={tabStop ? 0 : -1}
      >
        {icon || chrome.tabLead ? (
          <TabKeyHint groupId={groupId} slot={slot}>
            {/* An idle chat's lead renders nothing; `empty:` drops
              the spacing wrapper so its margins don't widen the
              tab or clip the label sooner. */}
            <span className="ml-2 -mr-1 flex shrink-0 items-center empty:hidden">{icon}</span>
          </TabKeyHint>
        ) : null}
        <PaneTabLabel>{label}</PaneTabLabel>
        {chrome.tabDescription && (
          <span className="sr-only" id={`${paneId}-tab-description`}>
            {chrome.tabDescription()}
          </span>
        )}
      </PaneTab>
    )

    // A pane may wrap ITS tab in a domain menu (session verbs on a tile tab).
    return <>{chrome.tabWrap ? chrome.tabWrap(tab) : tab}</>
  },
  samePropsBy<StripTabProps>({ label: sameNode, lead: sameNode })
)
