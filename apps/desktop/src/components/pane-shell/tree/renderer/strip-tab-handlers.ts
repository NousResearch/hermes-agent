/** What a strip's tabs do when pressed, focused, keyed or closed: one steady set for all of them. */

import type { PointerEvent as ReactPointerEvent, RefObject } from 'react'

import type { usePaneTabKeyboard } from '@/components/ui/pane-tab-keyboard'
import { useI18n } from '@/i18n'
import { useRowHandlers } from '@/lib/use-row-handlers'

import { isToggleSelectClick, selectionFor, selectTabRange, toggleTabSelected } from '../tab-selection'

import { startPaneDrag } from './drag-session'
import type { StripTabHandlers } from './strip-tab'
import { paneChrome, type TrackContext } from './track-model'

function beginOrTapTabDrag(params: {
  chrome: ReturnType<typeof paneChrome>
  e: ReactPointerEvent<HTMLDivElement>
  groupId: string
  onTap: () => void
  paneId: string
  pinned: boolean
  strip: HTMLDivElement | null
  title: string
}) {
  const { chrome, e, groupId, onTap, paneId, pinned, strip, title } = params

  if (pinned) {
    onTap()

    return
  }

  if (!chrome.tabDrag?.(e, onTap)) {
    startPaneDrag(paneId, e, onTap, strip ? { groupId, strip } : undefined, title)
  }
}

export function useStripTabHandlers({
  activateTab,
  activeId,
  closeTab,
  groupId,
  keyboardProps,
  paneFor,
  pinnedId,
  shown,
  stripRef,
  tabText
}: {
  activateTab: (paneId: string) => void
  activeId: string
  closeTab: (paneId: string) => void
  groupId: string
  keyboardProps: ReturnType<typeof usePaneTabKeyboard>
  paneFor: TrackContext['paneFor']
  pinnedId: string | undefined
  shown: readonly string[]
  stripRef: RefObject<HTMLDivElement | null>
  tabText: (paneId: string) => string
}): StripTabHandlers {
  const { t } = useI18n()

  // A press on a tab: Chrome's tab-selection grammar, then activate or drag.
  const pressTab = (paneId: string, e: ReactPointerEvent<HTMLDivElement>) => {
    // Shift-click selects a range and ⌥-click (Ctrl-click off-Mac) toggles. Neither activates nor
    // starts a drag: the press IS the selection edit. ⌘-click stays close (PaneTab claims it
    // first) and ⌃-click stays the macOS context menu.
    if (e.button === 0 && e.shiftKey) {
      e.preventDefault()
      e.stopPropagation()
      selectTabRange(groupId, shown, paneId, activeId)

      return
    }

    if (isToggleSelectClick(e)) {
      e.preventDefault()
      e.stopPropagation()
      toggleTabSelected(groupId, paneId, activeId)

      return
    }

    // Tabs ACTIVATE (restoring a collapsed group). Minimize lives on the chevron — overloading the
    // active tab made double-click a minimize/restore/hide lottery. A plain click also collapses
    // any multi-tab selection back to the one tab (Chrome semantics).
    const tab = e.currentTarget

    const onTap = () => {
      activateTab(paneId)

      // Selecting a cut-off tab scrolls it into view; the one already selected has nothing to trigger that.
      if (paneId === activeId && tab.dataset.clipped) {
        tab.scrollIntoView({ block: 'nearest', inline: 'nearest' })
      }
    }

    // Claim the press so the STRIP's own pane-drag handler (parent onPointerDown) can't also fire.
    // startPaneDrag does this internally; the session drag (shared with sidebar rows) doesn't, so
    // do it here for both paths.
    if (e.button === 0) {
      e.preventDefault()
      e.stopPropagation()
    }

    // Dragging a SELECTED tab carries the whole selection as one block through the generic pane
    // move — a multi-tab drag outranks the pane's own tab drag (the session drop language is
    // single-session).
    const dragSelection = selectionFor(groupId, shown, paneId)

    if (dragSelection) {
      startPaneDrag(
        paneId,
        e,
        onTap,
        stripRef.current ? { groupId: groupId, strip: stripRef.current } : undefined,
        t.zones.tabCount(dragSelection.length),
        dragSelection
      )

      return
    }

    // A pane may own its tab drag (a session tab speaks the session drop language —
    // link/stack/split); `false` defers to the generic pane move (the workspace tab on a fresh
    // draft has no session to link).
    beginOrTapTabDrag({
      chrome: paneChrome(paneFor(paneId)),
      e,
      groupId: groupId,
      onTap,
      paneId,
      pinned: paneId === pinnedId,
      strip: stripRef.current,
      title: tabText(paneId)
    })
  }

  return useRowHandlers<StripTabHandlers>({
    onActivate: activateTab,
    onBlur: (paneId, event) => keyboardProps(paneId).onBlur(event),
    onClose: closeTab,
    onFocus: (paneId, event) => keyboardProps(paneId).onFocus(event),
    onKeyDown: (paneId, event) => keyboardProps(paneId).onKeyDown(event),
    onPress: pressTab
  })
}
