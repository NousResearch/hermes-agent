/**
 * PREVIEW TILES — every open preview (a file, a URL, an artifact) rendered as a
 * layout-tree pane, the preview analog of session and route tiles.
 *
 * The rail used to bring its OWN tab strip: a second bar beside the zone's own,
 * at a different height, with its own close menu and its own label casing. It
 * predated the layout tree. Now `$previewTabs` mirrors into pane contributions
 * through the same `paneMirror` the other tiles use, so a preview tab IS a zone
 * tab — same strip, same drag/stack/split, same ⌘W, same right-click verbs, and
 * one bar instead of two.
 */

import { useStore } from '@nanostores/react'
import { useState } from 'react'

import {
  $developerToolShown,
  DEVELOPER_TOOL_PANEL_WIDTH,
  hideDeveloperToolPanel,
  inDeveloperToolPanel,
  keepsOwnSpot,
  portalPreviewHostPane,
  prepareDeveloperToolPanel,
  sideOpenedByPage
} from '@/app/redesign/developer-tool-panel'
import { DiscardChangesDialog } from '@/components/chat/discard-changes'
import { togglePaneReveal } from '@/components/pane-shell'
import { $narrowOverlayPaneIds } from '@/components/pane-shell/narrow-overlay-state'
import { findGroup, findGroupOfPane } from '@/components/pane-shell/tree/model'
import { forgetPlaces } from '@/components/pane-shell/tree/parked-places'
import {
  $activeTreeGroup,
  $layoutTree,
  $narrowViewport,
  closeTabPane,
  revealTreePane,
  setTreePaneHidden,
  treePanesWithPrefix
} from '@/components/pane-shell/tree/store'
import { holdTabOpeners } from '@/components/pane-shell/tree/tab-opener'
import { type MenuKit, renderActionItem } from '@/components/ui/actions-menu'
import { FileTypeIcon } from '@/components/ui/file-type-icon'
import { ToolIcon } from '@/components/ui/tool-icon'
import { translateNow, useI18n } from '@/i18n'
import { openExternalLink } from '@/lib/external-link'
import { useStoreSelector } from '@/lib/use-session-slice'
import { $browserPageIcons, $browserPages, type BrowserPage, forgetBrowserPage } from '@/store/browser-pages'
import { $hostedArtifacts, artifactPortalUrl, hostedArtifactAt } from '@/store/hosted-artifact-list'
import { $rightRailActiveTabId, type RightRailTabId, selectRightRailTab } from '@/store/layout'
import { openOverviewPane, OVERVIEW_PANE_ID } from '@/store/overview-pane'
import {
  $dockedVisiblePreviewTabs,
  $offscreenPreviewOpen,
  $poppedBrowserTabIds,
  $previewReveal,
  $previewTabs,
  $visiblePreviewTabs,
  adoptPersistedBrowserTab,
  closeRightRailTab,
  discardDraftAndCloseTab,
  isPreviewSelectionHeld,
  isPreviewTabOpen,
  isSilentPreviewTabUpdate,
  markBrowserTabPopped,
  newBrowserTab,
  popOutBrowserTab,
  preferredVisibleTabId,
  previewTabInAnyProfile,
  type PreviewTarget,
  rememberActiveTab,
  setPreviewTabPinned
} from '@/store/preview'
import { watchPreviewDraftScope } from '@/store/preview-draft-scope'
import { $dirtyPreviewUrls, $pendingPreviewDiscards, dequeuePreviewDiscard } from '@/store/preview-edit'
import {
  $previewOpening,
  explicitOpenBlocksZone,
  noteExplicitPreviewOpen,
  PREVIEW_TILE_PREFIX
} from '@/store/preview-explicit'
import { pageTabOpener } from '@/store/preview-ownership'
import { $focusedTreePaneId } from '@/store/session-focus'
import { $portalShell } from '@/store/shell-variant'
import { canOpenBrowserWindow } from '@/store/windows'

import { watchCoveredChatRequests } from './covered-chat-requests'
import { paneMirror } from './pane-mirror'
import { isPreviewPutAway, watchPutAwayPreviews } from './preview-put-away'
import { PreviewTilePane } from './right-rail/preview'
import { forgetPreviewConsole } from './right-rail/preview-console-store'
import { previewPageHeld } from './right-rail/preview-page-hold'

/** The target behind a tile id, or null once its tab is gone. */
function targetFor(tabId: string): PreviewTarget | null {
  return $previewTabs.get().find(tab => tab.id === tabId)?.target ?? null
}

/** Schemes that are not a page the user's default browser can usefully open
 *  (blank vessel, Chromium internals, injected documents). */
const NON_EXTERNAL_URL = /^(about|blob|chrome|data|devtools|javascript):/i

/** The URL a Browser tab should hand to the OS browser — the page it is
 *  showing now, else the address it was opened with. Null when there isn't
 *  one (`about:blank`, a half-typed address, a file/artifact tab). */
export function browserTabExternalUrl(tabId: string): null | string {
  const target = targetFor(tabId)

  if (target?.kind !== 'url') {
    return null
  }

  const url = $browserPages.get()[tabId]?.url || target.url

  return url && !NON_EXTERNAL_URL.test(url) ? url : null
}

function browserTabMenuPrefix(tabId: string) {
  const target = targetFor(tabId)

  if (target?.kind === 'hosted') {
    // Sharing and deleting an artifact happen in the Portal.
    return (kit: MenuKit) =>
      renderActionItem(kit, {
        icon: 'link-external',
        key: 'open-external',
        label: translateNow('preview.openInExternal'),
        onSelect: () => {
          const hosted = hostedArtifactAt(target.url)

          if (hosted) {
            openExternalLink(artifactPortalUrl(hosted.portalUrl, hosted.id))
          }
        }
      })
  }

  if (target?.kind !== 'url') {
    return undefined
  }

  return (kit: MenuKit) => (
    <>
      {canOpenBrowserWindow()
        ? renderActionItem(kit, {
            icon: 'empty-window',
            key: 'pop-out',
            label: translateNow('preview.popOut'),
            onSelect: () => popOutBrowserTab(tabId)
          })
        : null}
      {renderActionItem(kit, {
        disabled: !browserTabExternalUrl(tabId),
        icon: 'link-external',
        key: 'open-external',
        label: translateNow('preview.openInExternal'),
        onSelect: () => openExternalLink(browserTabExternalUrl(tabId) ?? '')
      })}
    </>
  )
}

/** Pin/unpin for EVERY preview tab's zone menu: pinned tabs are the explicit
 *  cross-session workspace, everything else belongs to the session that
 *  opened it (#73890). URL tabs keep their browser rows below it. */
function previewTabMenuPrefix(tabId: string) {
  const browserRows = browserTabMenuPrefix(tabId)

  // Pin state is read when the menu renders and again on select, never at
  // registration: the mirror keeps a same-title registration (and so this
  // closure) for the tab's whole life, so a captured flag goes stale after the
  // first toggle and the row keeps offering — and re-applying — the same pin.
  const isPinned = () => Boolean($previewTabs.get().find(tab => tab.id === tabId)?.pinned)

  return (kit: MenuKit) => {
    const pinned = isPinned()

    return (
      <>
        {renderActionItem(kit, {
          icon: pinned ? 'pinned' : 'pin',
          key: 'pin',
          label: translateNow(pinned ? 'preview.unpin' : 'preview.pin'),
          onSelect: () => setPreviewTabPinned(tabId, !isPinned())
        })}
        {browserRows?.(kit) ?? null}
      </>
    )
  }
}

/** Tab title. A URL tab is titled by the CONTRIBUTION as the surface — see
 *  `BrowserTabLabel` for the live page name the strip actually renders — so
 *  navigating doesn't re-register the pane on every hop. A file names the
 *  file; an artifact is titled rather than located, so its label is the whole
 *  name. */
function previewTitle(tabId: string): string {
  const target = targetFor(tabId)

  if (!target) {
    return 'Preview'
  }

  if (target.kind === 'url') {
    return 'Browser'
  }

  if (target.kind === 'artifact') {
    return target.label || 'Preview'
  }

  if (target.kind === 'hosted') {
    return hostedArtifactAt(target.url)?.title || target.label || 'Artifact'
  }

  const value = target.label || target.path || target.source || target.url
  const tail = value.split(/[\\/]/).filter(Boolean).at(-1)

  return tail || value || 'Preview'
}

/**
 * What to call a Browser tab. Its page title, else the host it is on, else
 * the surface — the ladder every browser walks, and the reason more than one
 * Browser is usable at all: three tabs reading "Browser" name nothing.
 *
 * A page that never set a title reports its own address as one, which is a
 * worse label than the host it came from, so an address-shaped title falls
 * through.
 */
export function browserTabLabel(target: PreviewTarget, page?: BrowserPage): string {
  const url = page?.url || target.url
  const title = page?.title.trim()

  if (title && title !== url) {
    return title
  }

  try {
    return new URL(url).hostname.replace(/^www\./, '') || 'Browser'
  } catch {
    // `about:blank` and half-typed addresses have no host to fall back to.
    return 'Browser'
  }
}

/** Live tab label for a Browser: it renames itself as the page navigates,
 *  without the contribution re-registering (see PaneChrome.tabTitle). The side
 *  panel is a per-page tab strip, so every shell names the page (title → host →
 *  surface) instead of collapsing them all into "Browser". */
function BrowserTabLabel({ tabId }: { tabId: string }) {
  const pages = useStore($browserPages)
  const target = targetFor(tabId)

  if (!target) {
    return null
  }

  return browserTabLabel(target, pages[tabId])
}

/** A hosted artifact's tab takes the artifact's title once the list names it. */
function HostedTabLabel({ tabId }: { tabId: string }) {
  const lists = useStore($hostedArtifacts)
  const target = targetFor(tabId)

  // The mark keeps this tab narrower than a side panel's strip (portal-shell.css), so its title cuts at the end.
  return (
    <span data-hosted-artifact-tab="">
      {(target && hostedArtifactAt(target.url, undefined, lists)?.title) || previewTitle(tabId)}
    </span>
  )
}

/** The tab's lead glyph — the same file/tool icon family the file tree and code
 *  fences resolve through, so a `.tsx` peek and its sidebar row agree. */
function PreviewTabLead({ tabId }: { tabId: string }) {
  // Subscribed: the tab around it draws again only for its own changes.
  const target = useStoreSelector($previewTabs, () => targetFor(tabId))

  if (!target) {
    return null
  }

  if (target.kind === 'artifact' || target.kind === 'hosted') {
    return <ToolIcon className="opacity-70" name="sparkle" size="0.6875rem" />
  }

  if (target.kind === 'url') {
    return <BrowserTabIcon tabId={tabId} />
  }

  return (
    <span className="relative flex items-center">
      <FileTypeIcon className="opacity-70" path={target.path || target.url} size="0.6875rem" />
      <PreviewDraftDot tabId={tabId} />
    </span>
  )
}

/** The page's own icon; the globe while it has none, or one that cannot be drawn. */
function BrowserTabIcon({ tabId }: { tabId: string }) {
  const icon = useStoreSelector($browserPageIcons, icons => icons[tabId])
  const [broken, setBroken] = useState<string>()

  return icon && icon !== broken ? (
    <img alt="" className="size-3 shrink-0 rounded-xs object-contain" onError={() => setBroken(icon)} src={icon} />
  ) : (
    <ToolIcon className="opacity-70" name="globe" size="0.6875rem" />
  )
}

/** The "modified" dot on a file tab whose spot editor holds an unsaved draft. */
function PreviewDraftDot({ tabId }: { tabId: string }) {
  const dirty = useStore($dirtyPreviewUrls)[tabId]

  return dirty ? (
    <span
      aria-label={translateNow('preview.unsavedChanges')}
      className="absolute -right-0.5 -top-0.5 size-1.5 rounded-full bg-ds-warning"
      data-slot="preview-draft-dot"
      role="img"
    />
  ) : null
}

const previewPaneId = (tabId: string) => `${PREVIEW_TILE_PREFIX}:${tabId}`

/** The strip holding the page that opened this tab, without the tab itself; null when it is not docked. */
function openerStrip(tabId: string): null | { pane: string; panes: string[] } {
  const opener = pageTabOpener.get(tabId)
  const tree = $layoutTree.get()
  const pane = opener ? previewPaneId(opener) : ''
  const panes = opener && tree ? findGroupOfPane(tree, pane)?.panes : undefined

  return panes ? { pane, panes: panes.filter(id => id !== previewPaneId(tabId)) } : null
}

/** A page's new tab goes right after the page; one returning together with it keeps the list's order. */
function slotAfterOpener(tabId: string): string | undefined {
  if (!pageTabOpener.has(tabId)) {
    return undefined
  }

  const strip = openerStrip(tabId)

  if (strip) {
    return strip.panes[strip.panes.indexOf(strip.pane) + 1]
  }

  const tabs = $previewTabs.get()
  const next = tabs[tabs.findIndex(tab => tab.id === tabId) + 1]

  return next && previewPaneId(next.id)
}

/** Where a NEW preview tile stacks. In the redesign's wide side panel every
 *  preview is one of its tabs, so it docks against the panel whatever its kind
 *  (a file peek used to open its own column while only a URL joined the panel).
 *  Everywhere else — classic, and the redesign below wide where previews are
 *  sheets — another preview tile in the tree is the anchor, else the first of a
 *  batch; `undefined` means this is the first preview and it opens its own zone.
 *  One shared head keeps the anchors acyclic; adoption places a pane after an
 *  anchor arriving with it (store.ts). */
function existingPreviewAnchor(tabId: string): string | undefined {
  const own = previewPaneId(tabId)
  const opener = openerStrip(tabId)

  if (opener) {
    return opener.pane
  }

  const portalHost = portalPreviewHostPane()

  if (portalHost && portalHost !== own) {
    return portalHost
  }

  const inTree = treePanesWithPrefix(`${PREVIEW_TILE_PREFIX}:`).find(id => id !== own)

  if (inTree) {
    return inTree
  }

  const head = $dockedVisiblePreviewTabs.get()[0]

  return head && head.id !== tabId ? previewPaneId(head.id) : undefined
}

/** A popped-out Browser's window closed (Pop in, or its ✕): its page returns to the front of its own
 *  chat's previews. Popping out had moved the selection on, so docking alone left it behind a tab. */
function dockPoppedBrowserTab(tabId: string): void {
  adoptPersistedBrowserTab(tabId)
  markBrowserTabPopped(tabId, false)
  const tab = $previewTabs.get().find(item => item.id === tabId)

  if (tab && $visiblePreviewTabs.get().includes(tab)) {
    $previewOpening.set({ browser: true, tabId })
    noteExplicitPreviewOpen(tab.id)
    selectRightRailTab(tab.id)
    $previewReveal.set({ id: tab.id, seq: ($previewReveal.get()?.seq ?? 0) + 1 })
  } else if (tab) {
    rememberActiveTab(tab.sessionId ?? null, tab.id)
  }
}

/** Keep pane contributions mirroring `$previewTabs`, keep the store's selection
 *  and the tree's active pane agreeing, and front a tile when its tab is
 *  selected. Call once from the root. */
export function watchPreviewTiles(): void {
  watchPreviewDraftScope()
  watchPutAwayPreviews()
  watchCoveredChatRequests()
  watchPreviewTileMirror()
  // Closed for good, here or while its chat was away: opened again, it starts at the default dock.
  $previewTabs.listen(() => forgetPlaces(id => isPreviewTabOpen(id.slice(PREVIEW_TILE_PREFIX.length + 1))))
  window.hermesDesktop?.onBrowserPopoutClosed?.(dockPoppedBrowserTab)

  // The reveal analog of session tiles (session-states calls revealTreePane on
  // open): `openPreview` selects the tab, and the TREE must front its pane —
  // un-minimize, un-hide, activate in its zone. Both stores, because re-opening
  // the already-active tab changes only `$previewTabs` (fresh tab object), while
  // switching tabs changes only the active id.
  const reveal = () => {
    const tabId = $rightRailActiveTabId.get()
    const paneId = `${PREVIEW_TILE_PREFIX}:${tabId}`

    // A tab the user put away in this chat stays away: an explicit open clears that first, or
    // reveals through `$previewReveal` below.
    if (tabId && targetFor(tabId) && !isPreviewSelectionHeld() && !isPreviewPutAway(paneId)) {
      revealTreePane(paneId)
    }
  }

  $rightRailActiveTabId.listen(reveal)
  // One listener for the visible list: re-home the selection FIRST (a session
  // switch or an unpin can leave the active tab outside the visible set, and
  // a stale reveal of a just-hidden tab is a no-op — its pane left the tree),
  // THEN reveal the tab the re-home left active. Registered after the mirror,
  // so the pane set is already synced when this runs.
  $visiblePreviewTabs.listen(() => {
    // A close picks the next selection itself, after the tree's close choice.
    if (isPreviewSelectionHeld()) {
      return
    }

    rehome()

    if (!isSilentPreviewTabUpdate()) {
      reveal()
    }
  })
  // Registered after the mirror on the same `$dockedVisiblePreviewTabs` atom:
  // when a previously parked tab enters the tree on focus change, `reveal()`
  // above ran before the mirror adopted it, so front it once adoption finishes.
  $dockedVisiblePreviewTabs.listen(() => {
    if (!isPreviewSelectionHeld() && !isSilentPreviewTabUpdate()) {
      reveal()
    }
  })
  $previewReveal.listen(request => {
    if (!request || !$portalShell.get() || !targetFor(request.id)) {
      return
    }

    const paneId = `${PREVIEW_TILE_PREFIX}:${request.id}`

    // The wide redesign's one side panel owns every page: open pinned Overview
    // and gather the preview into it (root-row column, never a second split or
    // a tab inside the chat's own column), then front the page.
    if (!$narrowViewport.get()) {
      // A tab the user dragged out of the panel opens where it stands, sidebar shown or not.
      if ($portalShell.get() && keepsOwnSpot($layoutTree.get(), paneId)) {
        revealTreePane(paneId)

        return
      }

      // A preview opened while it was stacked over a conversation (a session
      // tile's reveal) leaves that group active on a NEIGHBOUR when gathered;
      // remember the chat that owned the open and hand its group back below.
      const chatPane = $focusedTreePaneId.get()

      // One open for opener tracking: fronting the Overview on the way must not
      // make it the preview's opener (closing the preview returns to its opener).
      holdTabOpeners(() => {
        openOverviewPane()
        revealTreePane(OVERVIEW_PANE_ID)
        prepareDeveloperToolPanel(paneId)

        if (chatPane && chatPane !== paneId) {
          revealTreePane(chatPane)
        }

        revealTreePane(paneId)
      }, () => $layoutTree.get())

      return
    }

    revealTreePane(paneId)

    if (!togglePaneReveal(paneId, 'open')) {
      // An agent's open: the page starts behind the closed sheet, for the agent's next call to act on.
      $offscreenPreviewOpen.set({ id: request.id })

      return
    }

    if (typeof requestAnimationFrame === 'function') {
      requestAnimationFrame(() => {
        if ($portalShell.get() && $narrowViewport.get() && $rightRailActiveTabId.get() === request.id) {
          togglePaneReveal(paneId, 'open')
        }
      })
    }
  })

  // A session switch (or an unpin) can leave the active tab outside the
  // visible set — re-home the selection onto the tab that session last had in
  // front (else its first) so the strip and the pane never point at a hidden
  // preview.
  const rehome = () => {
    const preferred = preferredVisibleTabId()

    if (preferred !== $rightRailActiveTabId.get()) {
      selectRightRailTab(preferred)
    }
  }

  // And the reverse: clicking a preview TAB activates its pane in the TREE
  // only, so the store's selection must follow or `$previewTarget` (⌘L quote
  // labels, the titlebar's has-preview state) keeps reporting the previous
  // tab. Same derivation `$focusedStoredSessionId` uses: the interacted zone's
  // active pane names the tab. Converges with `reveal` — re-selecting the id
  // the tree already fronts is a no-op in both directions.
  const follow = () => {
    const tree = $layoutTree.get()
    const groupId = $activeTreeGroup.get()

    // Do not copy this zone over an explicit open that lives in a different
    // group. A focus change after that open lifts the guard.
    if (
      explicitOpenBlocksZone(
        groupId,
        $previewTabs.get().map(tab => tab.id)
      )
    ) {
      return
    }

    const active = groupId && tree ? findGroup(tree, groupId)?.active : undefined

    if (!active?.startsWith(`${PREVIEW_TILE_PREFIX}:`)) {
      return
    }

    const tabId = active.slice(PREVIEW_TILE_PREFIX.length + 1) as RightRailTabId

    if (targetFor(tabId) && $rightRailActiveTabId.get() !== tabId) {
      selectRightRailTab(tabId)
    }
  }

  $layoutTree.listen(follow)
  $activeTreeGroup.listen(follow)

  // Below wide the page in the sheet is the one in view, however it got there: the shortcut and the
  // agent act on the selected tab, so it is that one.
  $narrowOverlayPaneIds.listen(([shown]) => {
    const tabId = shown?.startsWith(`${PREVIEW_TILE_PREFIX}:`) ? shown.slice(PREVIEW_TILE_PREFIX.length + 1) : null

    if (tabId && targetFor(tabId) && $rightRailActiveTabId.get() !== tabId) {
      selectRightRailTab(tabId as RightRailTabId)
    }
  })
}

/** Hidden sessions' live pages kept mounted at once. WHY a cap: every kept
 *  Browser is a whole renderer process (plus its page's memory) that keeps
 *  running while its session is off screen. Eight covers flipping between
 *  the handful of chats a user is actually working in; past that the
 *  longest-hidden one is unmounted and reloads from its saved address when
 *  its session returns (the tab itself is never closed). A page in use
 *  (`previewPageHeld`) is passed over, up to the held limit. */
const HIDDEN_LIVE_PREVIEW_LIMIT = 8
const HIDDEN_HELD_PREVIEW_LIMIT = 16

/** A page (live Browser guest or rendered HTML) whose body must survive
 *  being out of view; a text peek is cheap to re-render. Looked up in every
 *  profile's rail: switching to another bot's chat swaps the view onto that
 *  profile, and the page left behind is still an open, hidden tab. */
function keepsLiveBody(tabId: string): boolean {
  const target = previewTabInAnyProfile(tabId)?.target

  return target?.kind === 'url' || target?.kind === 'hosted' || target?.previewKind === 'html'
}

/** A tab whose session left the screen keeps its live body when it is a page
 *  still open in some profile's rail (`keepsLiveBody` reads them all) and not
 *  popped out (the pop-out window owns that guest). */
const retainHiddenPreview = (tabId: string) => keepsLiveBody(tabId) && !$poppedBrowserTabIds.get().has(tabId)

const watchPreviewTileMirror = paneMirror<{ id: string }>({
  // Only the FOCUSED session's tabs (plus pins) are in the tree — switching
  // sessions swaps the drawer without closing any tab. A hidden session's
  // live page leaves the tree but stays mounted (hidden, inert) so returning
  // to that session shows the same guest, not a reload; a popped-out
  // Browser's pane leaves the docked tree for good.
  source: $dockedVisiblePreviewTabs,
  retain: retainHiddenPreview,
  // Another chat came to the front, or the page went into its own window: the tab is still open.
  keepsPlace: tabId =>
    $portalShell.get() &&
    isPreviewTabOpen(tabId) &&
    keepsOwnSpot($layoutTree.get(), previewPaneId(tabId)),
  offscreenOpen: $offscreenPreviewOpen,
  retainLimit: HIDDEN_LIVE_PREVIEW_LIMIT,
  held: previewPageHeld,
  heldLimit: HIDDEN_HELD_PREVIEW_LIMIT,
  key: tab => tab.id,
  prefix: PREVIEW_TILE_PREFIX,
  // The FIRST preview still opens its own zone docked beside main (identical
  // to route tiles — NOT anchored to the file tree, so ⌘J can't take it
  // along). Every SUBSEQUENT preview stacks into that zone as a center tab:
  // without the anchor each opened file split a new zone off the right edge
  // (#93610), turning three file opens into three ever-narrower columns.
  dir: tab => (existingPreviewAnchor(tab.id) ? 'center' : 'right'),
  anchor: tab => existingPreviewAnchor(tab.id),
  before: tab => slotAfterOpener(tab.id),
  minWidth: '22rem',
  // A Browser stacked into the tool panel folds with it on a deep sash drag (the left
  // sidebar's mirror): hide the panel's tools first; alone in a zone of its own, the tile
  // hides itself — its rail tab still reveals it, and the fold writes no size so it comes
  // back at its width.
  dragCollapseBelow: 'var(--developer-tool-panel-collapse-width, 0px)',
  onDragCollapse: tabId => {
    const paneId = previewPaneId(tabId)

    if (!hideDeveloperToolPanel(paneId)) {
      setTreePaneHidden(paneId, true)
    }
  },
  // The redesign's tool panel shares one width across its tools (redesign/developer-tool-panel.ts).
  width: () => ($portalShell.get() ? DEVELOPER_TOOL_PANEL_WIDTH : undefined),
  // Below wide the redesign shows a side tool as a sheet over the full-width
  // chat (NarrowOverlays), never as a docked column: a preview that stayed in
  // the grid squeezed the chat to a 60px sliver at 900px. Classic keeps its
  // panes docked (a preview is `placement: main` there), so the flag is
  // portal-only.
  collapsible: () => ($portalShell.get() ? true : undefined),
  also: [$portalShell],
  title: previewTitle,
  tabLead: tabId => <PreviewTabLead tabId={tabId} />,
  tabTitle: tabId => {
    const kind = targetFor(tabId)?.kind

    return kind === 'url' ? (
      <BrowserTabLabel tabId={tabId} />
    ) : kind === 'hosted' ? (
      <HostedTabLabel tabId={tabId} />
    ) : undefined
  },
  tabTitleText: tabId => {
    const target = targetFor(tabId)

    if (!target) {
      return 'Preview'
    }

    return target.kind === 'url' ? browserTabLabel(target, $browserPages.get()[tabId]) : previewTitle(tabId)
  },
  // A file peek is one of a kind, but the preview zone's "+" is always a new
  // Browser: leaving it to "whatever else the zone holds" left a zone of only
  // file tabs with no "+" at all (#148954).
  newTab: () => newBrowserTab,
  // Pin/unpin rides the zone tab menu for every preview tab: pinned tabs are
  // the explicit cross-session workspace, everything else belongs to the
  // session that opened it (#73890).
  tabMenuPrefix: previewTabMenuPrefix,
  lifecycleKeepAlive: keepsLiveBody,
  // The body's own Close (an error state's way out) is the tab's ✕, verbatim.
  render: tabId => <PreviewTilePane onClose={() => closeTabPane(previewPaneId(tabId))} tabId={tabId} />,
  close: tabId => closePreviewTile(tabId, closeRightRailTab)
})

function closePreviewTile(tabId: string, close: (tabId: string) => void) {
  const paneId = previewPaneId(tabId)
  const wasInPanel = inDeveloperToolPanel(paneId)
  const lastDocked = $dockedVisiblePreviewTabs.get().length <= 1
  const pageOpenedSide = sideOpenedByPage()

  close(tabId)

  // A tab holding an unsaved draft stays open until the discard is confirmed.
  if (targetFor(tabId)) {
    return
  }

  forgetBrowserPage(tabId)
  forgetPreviewConsole(tabId)

  // A page opened into the side panel must leave a usable panel behind:
  // closing its last page fronts the pinned Overview rather than an empty
  // strip (a visible sibling tool stays put). A side the page itself opened has shut again instead,
  // and below wide the sheet picks its next tab.
  if (wasInPanel && lastDocked && !pageOpenedSide && !$narrowViewport.get() && !$developerToolShown.get()) {
    openOverviewPane()
    revealTreePane(OVERVIEW_PANE_ID)
  }
}

/** Mounted once at the shell root: "Discard unsaved changes?" for a preview
 *  tab whose close was held back because its spot editor has a draft. Cancel
 *  keeps the tab and the draft; Discard closes the tab and forgets it. */
export function PreviewDiscardConfirm() {
  const { t } = useI18n()
  const pending = useStore($pendingPreviewDiscards)
  const tabs = useStore($previewTabs)
  // A queued tab that closed some other way (its session was deleted) is skipped.
  const tab = pending.map(id => tabs.find(item => item.id === id)).find(Boolean)
  const tabId = tab?.id ?? null

  return (
    <DiscardChangesDialog
      label={tab?.target.label || t.preview.unsavedChanges}
      onClose={() => tabId && dequeuePreviewDiscard(tabId)}
      onDiscard={() => {
        if (tabId) {
          dequeuePreviewDiscard(tabId)
          closePreviewTile(tabId, discardDraftAndCloseTab)
        }
      }}
      open={tabId !== null}
    />
  )
}
