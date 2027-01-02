/**
 * Mirror a reactive list of "tiles" into layout-tree pane contributions:
 * register a pane per tile, refresh its title in place, and dispose panes whose
 * tile is gone. This is the shared bookkeeping — a keyed registry, a wanted-set
 * diff, a one-time pane closer — behind BOTH session tiles and route (page)
 * tiles; each supplies only what differs (key, title, render, close, edge).
 */

import type { ReadableAtom } from 'nanostores'
import type { ReactElement, ReactNode, PointerEvent as ReactPointerEvent } from 'react'

import { setTreePaneParked, startTreePaneBody, startTreePaneOffscreen } from '@/components/pane-shell/tree/parked-panes'
import { rememberPlace } from '@/components/pane-shell/tree/parked-places'
import type { TabActionsMenu } from '@/components/pane-shell/tree/renderer/track-model'
import {
  $layoutTree,
  adoptContributedPanes,
  registerPaneCloser,
  removeTreePane,
  treePanesWithPrefix
} from '@/components/pane-shell/tree/store'
import type { MenuKit } from '@/components/ui/actions-menu'
import { registry } from '@/contrib/registry'
import type { TileDock } from '@/store/session-states'

interface DockHint {
  before: null | string | undefined
  pane: string
  pos: TileDock
}

export interface PaneMirror<T> {
  /** Reactive source list. */
  source: ReadableAtom<T[]>
  /** Extra atoms whose changes should re-sync (e.g. titles living elsewhere). */
  also?: ReadableAtom<unknown>[]
  /** Stable key + pane-id seed for a tile. */
  key: (tile: T) => string
  /** Pane-id namespace — the id is `${prefix}:${key}`. */
  prefix: string
  /** Dock on adoption (default right; `center` = stack into anchor's zone). */
  dir?: (tile: T) => TileDock | undefined
  /** Pane to dock against (default `workspace`) — a drop's target zone. */
  anchor?: (tile: T) => string | undefined
  /** Center docks: the strip slot (stack before this pane id). */
  before?: (tile: T) => null | string | undefined
  minWidth: string
  /** A declared width (a fixed track), read on every sync: a change re-registers the tiles. */
  width?: () => string | undefined
  /** Chrome flag: the tile leaves the grid on a narrow viewport and is revealed as an edge
   *  overlay instead (see NarrowOverlays). Read on every sync like `width`. */
  collapsible?: (tile: T) => boolean | undefined
  /** Sash-fold chrome (see PaneChrome.dragCollapseBelow): the length under which a deep drag
   *  of the tile's zone seam folds it away. Static per mirror — folded into every pane's data. */
  dragCollapseBelow?: string
  /** How a deep sash drag folds the tile (see PaneChrome.onDragCollapse), bound to its key. */
  onDragCollapse?: (key: string) => void
  title: (key: string) => string
  /** Custom lead NODE for the tile's tab (rendered before the label). A live,
   *  self-subscribing component (e.g. a session's status dot) so the strip needn't
   *  re-sync on status/color change — only `title` drives re-registration. */
  tabLead?: (key: string) => ReactNode
  /** The SPOKEN twin of `tabLead` (see PaneChrome.tabDescription): the strip
   *  points the tab's `aria-describedby` at it, so it self-subscribes too. */
  tabDescription?: (key: string) => ReactNode
  /** Custom label NODE for the tile's tab, self-subscribing for the same reason
   *  as `tabLead` — a name that moves faster than re-registration (see
   *  PaneChrome.tabTitle). Falls back to `title`. */
  tabTitle?: (key: string) => ReactNode
  /** The plain-text twin of `tabTitle`, read when a menu lists the tab (see PaneChrome.tabTitleText).
   *  Absent, those readers fall back to `title`. */
  tabTitleText?: (key: string) => string
  /** Mint another tile of this kind — the strip's "+" (see PaneChrome.newTab).
   *  Per tile so a mirror can offer it for some of its tabs and not others. */
  newTab?: (key: string) => (() => void) | undefined
  render: (key: string) => ReactNode
  /** Stateful resources must survive the zone's inactive-tab cache eviction. */
  lifecycleKeepAlive?: (key: string) => boolean
  /** Extra rows at the top of the zone tab menu (see PaneChrome.tabMenuPrefix). */
  tabMenuPrefix?: (key: string) => ((kit: MenuKit) => ReactNode) | undefined
  /** Wrap the tile's TAB (domain context menu — session verbs). */
  tabWrap?: (key: string, tab: ReactElement) => ReactNode
  /** The same menu from a button (see PaneChrome.tabActions). */
  tabActions?: (key: string) => TabActionsMenu | undefined
  /** Override the tile's TAB drag (session drop language: stack/split/link).
   *  Returns whether it took the drag (see PaneChrome.tabDrag). */
  tabDrag?: (key: string, event: ReactPointerEvent<HTMLElement>, onTap: () => void) => boolean
  /** Wired as the pane's closer (tab Close). */
  close: (key: string) => void
  /** A tile that leaves the source but should keep its live body: its pane
   *  leaves the tree while its contribution stays registered (see
   *  parked-panes.ts), and it re-docks with the same body when it returns.
   *  Asked again on every sync, so a tile that stops qualifying is disposed. */
  retain?: (key: string) => boolean
  /** Asked as a tile leaves the source: true when it is only out of view (not closed) and its pane should
   *  come back to where the user put it. */
  keepsPlace?: (key: string) => boolean
  /** The latest tile opened while its owner is off screen: its body starts at
   *  once, retained like one that left the screen, instead of waiting for the
   *  tile to be shown. Only tiles `retain` accepts. */
  offscreenOpen?: ReadableAtom<null | T>
  /** Most retained tiles kept at once; the longest-retained is disposed
   *  first. Required with `retain`: every retained body costs memory. */
  retainLimit?: number
  /** True while a retained tile must not be let go for the limit (it holds work
   *  that a rebuild would lose). The next-longest retained one goes instead. */
  held?: (key: string) => boolean | Promise<boolean>
  /** Most retained tiles kept when `held` protects more than `retainLimit`: past
   *  it the longest-retained goes even if held. Required with `held`. */
  heldLimit?: number
}

function sameDock(a: DockHint, b: DockHint) {
  return a.before === b.before && a.pane === b.pane && a.pos === b.pos
}

/** Build a `watch*` fn: syncs once, then re-syncs on every source/also change.
 *  Module-level state lives in the returned closure, so call it once per app. */
export function paneMirror<T>(cfg: PaneMirror<T>): () => void {
  const registered = new Map<
    string,
    {
      collapsible?: boolean
      dispose: () => void
      dock: DockHint
      /** The component identity handed to the registry. Kept across
       *  chrome-only re-registers: `ContribRender` mounts it with
       *  `createElement(render)`, so a new arrow is a new component TYPE and
       *  remounts the whole pane body (webview reload, lost scroll/focus). */
      render: () => ReactNode
      title: string
      width?: string
    }
  >()
  // Retained tiles, oldest first (Set order = the order they were parked).
  const parked = new Set<string>()

  const paneId = (key: string) => `${cfg.prefix}:${key}`

  const dockFor = (tile: T): DockHint => ({
    before: cfg.before?.(tile),
    pane: cfg.anchor?.(tile) ?? 'workspace',
    pos: cfg.dir?.(tile) ?? 'right'
  })

  // The tile's tab hooks, bound to its key (absent when the mirror has none).
  const tabChrome = (key: string) => ({
    tabActions: cfg.tabActions ? () => cfg.tabActions!(key) : undefined,
    // returns boolean (handled) — see PaneChrome.tabDrag
    tabDrag: cfg.tabDrag
      ? (event: ReactPointerEvent<HTMLElement>, onTap: () => void) => cfg.tabDrag!(key, event, onTap)
      : undefined,
    tabDescription: cfg.tabDescription ? () => cfg.tabDescription!(key) : undefined,
    tabLead: cfg.tabLead ? () => cfg.tabLead!(key) : undefined,
    tabTitle: cfg.tabTitle ? () => cfg.tabTitle!(key) : undefined,
    tabTitleText: cfg.tabTitleText ? () => cfg.tabTitleText!(key) : undefined,
    tabWrap: cfg.tabWrap ? (tab: ReactElement) => cfg.tabWrap!(key, tab) : undefined
  })

  const dispose = (key: string) => {
    registered.get(key)?.dispose()
    registered.delete(key)
    parked.delete(key)
    setTreePaneParked(paneId(key), false)
    removeTreePane(paneId(key))
  }

  const disposeDownTo = (limit: number, spare?: (key: string) => boolean) => {
    for (const key of [...parked]) {
      if (parked.size <= limit) {
        return
      }

      if (!spare?.(key)) {
        dispose(key)
      }
    }
  }

  // A check that starts later knows more: it cancels the ones still waiting.
  let limitCheck = 0

  const disposeOverLimit = () => {
    const check = ++limitCheck
    const limit = cfg.retainLimit ?? 0
    const { held } = cfg

    if (!held) {
      disposeDownTo(limit)

      return
    }

    disposeDownTo(cfg.heldLimit ?? limit)

    if (parked.size <= limit) {
      return
    }

    const keys = [...parked]
    const asked = keys.map(key => held(key))

    const settle = (answers: readonly (boolean | Promise<boolean>)[]) => {
      if (check !== limitCheck) {
        return
      }

      const free = new Set(keys.filter((_, index) => answers[index] === false))

      disposeDownTo(limit, key => !free.has(key))
    }

    if (asked.every(answer => typeof answer === 'boolean')) {
      settle(asked)
    } else {
      // A live page answers later: a tile that docked again meanwhile has left
      // `parked`, and one parked since was not asked about, so both stay.
      void Promise.all(asked).then(settle)
    }
  }

  const register = (tile: T) => {
    const key = cfg.key(tile)
    const title = cfg.title(key)
    const width = cfg.width?.()
    const collapsible = cfg.collapsible?.(tile)
    const current = registered.get(key)
    const dock = dockFor(tile)

    // register() replaces same-id in place — safe for live title refreshes. A tile moved to
    // another edge re-registers too: its dock hint is where a layout reset re-docks it.
    if (
      current &&
      current.title === title &&
      current.width === width &&
      current.collapsible === collapsible &&
      sameDock(current.dock, dock)
    ) {
      return
    }

    // `cfg` is fixed for the life of this mirror, so the first wrapper is
    // stable; reusing it across title/width/dock refreshes keeps the pane
    // body mounted instead of remounting it under a new component type.
    const render = current?.render ?? (() => cfg.render(key))

    const disposeRegistration = registry.register({
      id: paneId(key),
      area: 'panes',
      title,
      data: {
        ...tabChrome(key),
        collapsible,
        dock,
        dragCollapseBelow: cfg.dragCollapseBelow,
        lifecycleKeepAlive: cfg.lifecycleKeepAlive?.(key),
        minWidth: cfg.minWidth,
        width,
        newTab: cfg.newTab?.(key),
        onDragCollapse: cfg.onDragCollapse?.bind(undefined, key),
        // Every mirrored tile is a full workspace surface docked beside main —
        // and closeable, which is what keeps its tab when it lands in a zone of
        // its own (see strip-visibility.ts).
        placement: 'main',
        tabMenuPrefix: cfg.tabMenuPrefix?.(key)
      },
      render
    })

    registered.set(key, { collapsible, dispose: disposeRegistration, dock, render, title, width })

    if (!current) {
      registerPaneCloser(paneId(key), () => cfg.close(key))
    }
  }

  const startOffscreen = (tile: null | T) => {
    const key = tile ? cfg.key(tile) : ''

    if (!tile || !cfg.retain?.(key)) {
      return
    }

    // Docked already: a pinned page shows in every chat. Leave it where it is,
    // but it may sit behind another tab, unloaded since the last restart.
    if (registered.has(key) && !parked.has(key)) {
      startTreePaneBody(paneId(key))

      return
    }

    // Parked before it registers, or adoption would dock it into the chat on
    // screen; and newest again, so the cap takes the longest-idle page first.
    parked.delete(key)
    parked.add(key)
    startTreePaneOffscreen(paneId(key))
    register(tile)
    disposeOverLimit()
  }

  const sync = () => {
    const tiles = cfg.source.get()
    const wanted = new Set(tiles.map(cfg.key))
    let unparked = false

    // A tile whose pane already left the tree (its id changed there first) goes before its
    // replacement registers, or adoption docks the old pane once more and the splits change size.
    const inTree = new Set(treePanesWithPrefix(`${cfg.prefix}:`))

    for (const key of [...registered.keys()]) {
      if (!wanted.has(key) && !inTree.has(paneId(key)) && !cfg.retain?.(key)) {
        dispose(key)
      }
    }

    for (const tile of tiles) {
      const key = cfg.key(tile)
      const current = registered.get(key)

      // Re-dock a returning tile where it fits now (its old anchor may have
      // left the tree), before the tiles leaving below go.
      if (current && parked.delete(key)) {
        Object.assign(current.dock, dockFor(tile))
        setTreePaneParked(paneId(key), false)
        unparked = true
      }

      register(tile)
    }

    if (unparked) {
      adoptContributedPanes()
    }

    // Read together, before the first one goes: tabs of one zone are each other's place.
    const tree = $layoutTree.get()

    for (const key of registered.keys()) {
      if (tree && !wanted.has(key) && inTree.has(paneId(key)) && cfg.keepsPlace?.(key)) {
        rememberPlace(tree, paneId(key))
      }
    }

    for (const key of [...registered.keys()]) {
      if (wanted.has(key)) {
        continue
      }

      if (cfg.retain?.(key)) {
        if (!parked.has(key)) {
          parked.add(key)
          setTreePaneParked(paneId(key), true)
          removeTreePane(paneId(key))
        }

        continue
      }

      dispose(key)
    }

    disposeOverLimit()

    // Prune tree panes the SHARED tree persisted for a tile we never registered
    // this session and that isn't wanted now — a profile switch reloads with the
    // other profile's tile panes still stacked in. (`registered` is empty after a
    // reload, so the loop above can't catch these.)
    for (const id of treePanesWithPrefix(`${cfg.prefix}:`)) {
      if (!wanted.has(id.slice(cfg.prefix.length + 1))) {
        removeTreePane(id)
      }
    }
  }

  return () => {
    sync()
    cfg.source.listen(sync)
    cfg.offscreenOpen?.listen(startOffscreen)
    cfg.also?.forEach(atom => atom.listen(sync))
  }
}
