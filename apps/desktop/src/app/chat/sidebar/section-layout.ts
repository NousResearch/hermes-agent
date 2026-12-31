// The classic sidebar's section stack: the shared scroll classes, and the saved
// heights, DOM ids and class rules that let the two SectionSash seams trade
// height around Sessions. ChatSidebar spreads what useSectionLayout returns;
// the seam geometry itself lives in section-resize.ts.
import { useStore } from '@nanostores/react'
import { type CSSProperties, useId, useRef } from 'react'

import { cn } from '@/lib/utils'
import { $paneHeightOverride } from '@/store/panes'

import { SIDEBAR_BOTTOM_SECTION_ID, SIDEBAR_PINNED_SECTION_ID, SIDEBAR_SESSIONS_SECTION_ID } from './section-resize'
import { BOTTOM_H_VAR, PINNED_H_VAR, type SectionSashProps, SESSIONS_H_VAR } from './section-sash'
import { VIRTUALIZE_THRESHOLD } from './sessions-section'

// Two modes via the `compact` height variant (styles.css):
//   tall    → each section is shrink-0, capped, its own scroller; Sessions is flex-1.
//   compact → COMPACT_FLAT drops the caps so the whole stack scrolls as one.
// Sections stay shrink-0 so none can be squeezed below its content and bleed onto
// the next — the flexbox `min-height: auto` overlap trap that caused the bug.
const COMPACT_FLAT = 'compact:max-h-none compact:overflow-visible'

// Vertical scroll only — never a horizontal bar from glow bleed, long titles,
// etc. The bar itself only shows while the pointer is in the list.
export const SCROLL_Y = 'overflow-y-auto overflow-x-hidden overscroll-contain scrollbar-fade'

// A non-session group's scroll body: own scroller when tall, flattened when compact.
export const GROUP_BODY = cn(SCROLL_Y, COMPACT_FLAT)

// A section holding a drag-saved height may shrink toward one row when the
// window gets shorter. Safe from the overlap trap above only because it is a
// scroller (pair it with one): its rows scroll inside instead of bleeding onto
// the next section. Compact restores shrink-0 with the flat list.
const SHRINK_TO_FIT = 'shrink min-h-8 compact:shrink-0 compact:min-h-0'

/** The inputs SidebarSessionsSection itself virtualizes on. */
export interface RecentsShape {
  enteredProjectContent: boolean
  grouped: boolean
  overview: boolean
  rows: number
}

export interface SectionLayoutInput {
  /** Rows the bottom block would hold: messaging platforms, and the cron jobs shown. */
  bottomCounts: { cron: number; messaging: number }
  labels: { pinnedBoundary: string; sessionsBottom: string }
  pinnedCount: number
  pinsOpen: boolean
  recents: RecentsShape
  searching: boolean
  sessionsOpen: boolean
  /** Workspace grouping renders messaging and cron inside its own tree. */
  worktreeGrouped: boolean
}

// Mirror the section's own virtualization inputs (the props it receives),
// not the raw tree cache: agentProjectTree persists after leaving Project
// grouping, and keying on it here while the section keys on projectOverview
// (which is nulled the moment grouping changes) left the two disagreeing —
// wrapper classes built for a virtualized list around a non-virtual one.
// Entered-project content is the third prop that suppresses virtualization.
export const recentsVirtualize = (recents: RecentsShape) =>
  !recents.grouped && !recents.overview && !recents.enteredProjectContent && recents.rows >= VIRTUALIZE_THRESHOLD

interface ClassFlags {
  bottomSaved: boolean
  hasBottomSeam: boolean
  hasPinned: boolean
  pinnedSaved: boolean
  sessionsOpen: boolean
  virtualizes: boolean
}

function sectionClasses({ bottomSaved, hasBottomSeam, hasPinned, pinnedSaved, sessionsOpen, virtualizes }: ClassFlags) {
  return {
    bottomBlock: cn(
      'flex h-(--sidebar-bottom-h) shrink-0 flex-col compact:h-auto',
      GROUP_BODY,
      bottomSaved && SHRINK_TO_FIT
    ),
    // The empty state renders in this same body; a saved height belongs to the
    // rows, not to the placeholder. Compact scrolls the whole list as one, so
    // it keeps natural height.
    pinnedBody: cn(
      'flex flex-col gap-px rounded-lg pb-2 pt-1',
      GROUP_BODY,
      hasPinned && 'h-(--sidebar-pinned-h) min-h-8 compact:h-auto compact:min-h-0'
    ),
    // A saved height is a preference, not a floor: when the window gets shorter
    // Pinned gives way (its body scrolls) instead of pushing the list into an
    // outer scroll.
    pinnedRoot: cn(
      'shrink-0 p-0 pb-1',
      pinnedSaved && hasPinned && cn(SHRINK_TO_FIT, 'overflow-hidden compact:overflow-visible')
    ),
    sessionsBody: cn(
      'flex min-h-0 flex-1 flex-col gap-px',
      // The bottom sash is the seam to the next section, so the trailing pad
      // would only hold the line off the last row. Compact hides the sash, so
      // the pad comes back there.
      hasBottomSeam ? 'pb-0 compact:pb-1.75' : 'pb-1.75',
      // The section is the ONE authority on whether the virtual list owns
      // scrolling: it neutralizes this wrapper scroller itself
      // (overflow-visible) when it virtualizes. Gating SCROLL_Y here on index's
      // own parallel guess desynced the two — a cached project tree flipped
      // this side but not the section's, leaving the list with no scroller at
      // all and the recents pane rendering blank under Updated grouping.
      SCROLL_Y,
      // Flatten into the single scroll when compact — unless this is the
      // virtualized long list, which must keep its own scroller.
      !virtualizes && COMPACT_FLAT
    ),
    // A dragged height is where Sessions starts, not a floor: it still grows
    // into spare room, and in a shorter window it shrinks back to min-h-32
    // before the list would scroll. Collapsed, it keeps the plain flex-1 so a
    // saved height can't leave a blank gap; compact ignores it.
    sessionsRoot: cn(
      'min-h-32 overflow-hidden p-0',
      sessionsOpen
        ? cn('grow basis-[max(8rem,var(--sidebar-sessions-h,0px))]', virtualizes && 'compact:basis-0')
        : 'flex-1',
      !virtualizes && 'compact:min-h-0 compact:flex-none compact:overflow-visible'
    )
  }
}

const px = (value: number | undefined) => (value === undefined ? undefined : `${value}px`)

export function useSectionLayout({
  bottomCounts,
  labels,
  pinnedCount,
  pinsOpen,
  recents,
  searching,
  sessionsOpen,
  worktreeGrouped
}: SectionLayoutInput) {
  // SectionSash writes the height variables onto the list directly mid-drag;
  // the store only changes on release.
  const listRef = useRef<HTMLDivElement>(null)
  const domId = useId()
  const ids = { bottom: `${domId}bottom`, pinned: `${domId}pinned`, sessions: `${domId}sessions` }
  const pinnedHeight = useStore($paneHeightOverride(SIDEBAR_PINNED_SECTION_ID))
  const sessionsHeight = useStore($paneHeightOverride(SIDEBAR_SESSIONS_SECTION_ID))
  const bottomHeight = useStore($paneHeightOverride(SIDEBAR_BOTTOM_SECTION_ID))
  const hasPinned = pinnedCount > 0
  // Messaging platforms and cron render below Sessions as ONE block: a single
  // unit that trades height with Sessions across the seam above it.
  const hasBottomBlock = !searching && !worktreeGrouped && bottomCounts.messaging + bottomCounts.cron > 0
  const hasBottomSeam = hasBottomBlock && sessionsOpen
  const virtualizes = recentsVirtualize(recents)

  const classes = sectionClasses({
    bottomSaved: bottomHeight !== undefined,
    hasBottomSeam,
    hasPinned,
    pinnedSaved: pinnedHeight !== undefined,
    sessionsOpen,
    virtualizes
  })

  const pinnedSeam: null | SectionSashProps =
    !searching && sessionsOpen && pinsOpen && hasPinned
      ? {
          containerRef: listRef,
          controls: `${ids.pinned} ${ids.sessions}`,
          edge: 'pinned-seam',
          label: labels.pinnedBoundary
        }
      : null

  // With a seam below Sessions, its load-more row renders under the line
  // (after this sash), not at the end of the scrolling list.
  const bottomSeam: null | SectionSashProps = hasBottomSeam
    ? {
        containerRef: listRef,
        controls: `${ids.sessions} ${ids.bottom}`,
        edge: 'bottom-seam',
        label: labels.sessionsBottom
      }
    : null

  return {
    bottomBlock: hasBottomBlock
      ? { className: classes.bottomBlock, 'data-sidebar-section': 'bottom', id: ids.bottom }
      : null,
    bottomSeam,
    list: {
      ref: listRef,
      style: {
        [PINNED_H_VAR]: px(pinnedHeight),
        [SESSIONS_H_VAR]: px(sessionsHeight),
        [BOTTOM_H_VAR]: px(bottomHeight)
      } as CSSProperties
    },
    pinnedBodyClassName: classes.pinnedBody,
    pinnedSection: {
      rootClassName: classes.pinnedRoot,
      rootProps: { 'data-sidebar-section': 'pinned', id: ids.pinned }
    },
    pinnedSeam,
    sessionsBodyClassName: classes.sessionsBody,
    sessionsSection: {
      rootClassName: classes.sessionsRoot,
      rootProps: { 'data-sidebar-section': 'sessions', id: ids.sessions }
    }
  }
}
