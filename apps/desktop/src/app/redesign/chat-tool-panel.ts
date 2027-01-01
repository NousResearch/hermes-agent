import { atom, computed, type WritableAtom } from 'nanostores'

import { allPaneIds, type LayoutNode } from '@/components/pane-shell/tree/model'
import { $collapsedTreeSides, $hiddenTreePanes, $layoutTree, $narrowViewport } from '@/components/pane-shell/tree/store'
import { $routeCollapsedPanes, setPaneRouteCollapsed } from '@/components/pane-shell/tree/store-route-collapse'
import { persistentAtom } from '@/lib/persisted'
import { $fileBrowserOpen } from '@/store/layout'
import { $overviewOpen, OVERVIEW_PANE_ID } from '@/store/overview-pane'
import { currentSessionId } from '@/store/preview-ownership'
import { $reviewOpen } from '@/store/review'
import { $focusedStoredSessionId, TILE_PANE_PREFIX } from '@/store/session-focus'
import { $portalShell } from '@/store/shell-variant'
import { registerToolOpenState } from '@/store/tool-panel-panes'

import { $terminalTakeover } from '../right-sidebar/store'

import {
  evacuateToolsFromSessions,
  hideDeveloperToolPanel,
  isTool,
  moveHiddenPanel,
  pinnedSidebarPage
} from './developer-tool-panel'
/**
 * The redesign's right-hand panel belongs to the chat on screen (design review 2026-11-17): no page
 * shows it, and every chat comes back to the panel it had.
 *
 * - Off a chat the panel's panes are ROUTE-collapsed: off screen but mounted, so a running terminal or
 *   a loaded Browser page survives the visit, and nothing the user chose is rewritten.
 * - Which tools a chat had open is remembered per stored session. The tools' own open stores (one
 *   each, written by the rail, the keybinds, the agent) stay the authority for what is on screen now;
 *   this module records them for the focused chat and puts them back when focus returns to it.
 * - A chat with no entry yet (never visited here, or a new chat) starts with the layout last on
 *   screen, not closed (HADESK-447): a chat the user closed everything in keeps an empty entry.
 *   Browser tabs need no entry: each is already owned by its session (store/preview-ownership.ts).
 */

const TOOL_STORES = {
  overview: $overviewOpen,
  files: $fileBrowserOpen,
  review: $reviewOpen,
  terminal: $terminalTakeover
} satisfies Record<string, WritableAtom<boolean>>

export type ChatTool = keyof typeof TOOL_STORES

const CHAT_TOOLS = Object.keys(TOOL_STORES) as ChatTool[]

// The side-panel toggle reads the same stores for what it closes, so it can bring back a tool that was
// open while hidden (no folder) or only collapsed.
for (const tool of CHAT_TOOLS) {
  registerToolOpenState(tool, () => TOOL_STORES[tool].get())
}

/** Most chats are visited a few times and forgotten; the oldest entries make room. */
const MAX_REMEMBERED_CHATS = 256

const isChatTool = (value: unknown): value is ChatTool => CHAT_TOOLS.includes(value as ChatTool)

function decodePanels(raw: string): Record<string, ChatTool[]> {
  const value: unknown = JSON.parse(raw)

  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return {}
  }

  const entries = Object.entries(value)
    .map(([chat, tools]): [string, ChatTool[]] => [chat, Array.isArray(tools) ? tools.filter(isChatTool) : []])
    .filter(([chat]) => chat.length > 0)

  return Object.fromEntries(entries.slice(-MAX_REMEMBERED_CHATS))
}

/** Stored session id → the tools it had open, oldest first. A chat with nothing open has an empty
 *  entry; one with no entry was never recorded and borrows the last layout. Keyed by the stored id alone (unique across
 *  profiles and machines: a timestamp and a random suffix), so a profile rename keeps every entry and
 *  a deleted profile's entries age out under the bound. */
export const $chatToolPanels = persistentAtom<Record<string, ChatTool[]>>(
  'hermes.desktop.chatToolPanels.v1',
  {},
  {
    decode: decodePanels,
    encode: value => (Object.keys(value).length ? JSON.stringify(value) : null)
  }
)

function remember(chat: string, tools: readonly ChatTool[] | null): void {
  const saved = $chatToolPanels.get()
  const { [chat]: previous, ...rest } = saved
  const keys = Object.keys(saved)

  // Unchanged and already the newest: nothing to write.
  if (previous?.join() === tools?.join() && (!tools || keys[keys.length - 1] === chat)) {
    return
  }

  // Re-inserting moves the chat to the newest end, so the bound drops the least recently used. Null
  // drops the entry.
  const next = tools ? { ...rest, [chat]: [...tools] } : rest
  const nextKeys = Object.keys(next)

  $chatToolPanels.set(
    nextKeys.length > MAX_REMEMBERED_CHATS
      ? Object.fromEntries(nextKeys.slice(-MAX_REMEMBERED_CHATS).map(key => [key, next[key]]))
      : next
  )
}

const openTools = (): ChatTool[] => CHAT_TOOLS.filter(tool => TOOL_STORES[tool].get())

// A new chat has no stored id until its first send; what it opens before then is this window's alone.
// Null until it changes something: until then it shows the last layout.
let draftTools: ChatTool[] | null = null

// The tools last on screen in a chat: what a chat with no entry, or a new chat, starts with.
let lastTools: ChatTool[] = []

/** The draft on screen just became `storedSessionId` (its first send): the panel it opened is that
 *  conversation's, and the next new chat starts from the last layout again. Called beside the draft's
 *  other hand-overs. */
export function adoptDraftToolPanel(storedSessionId: string): void {
  if (!$portalShell.get()) {
    return
  }

  remember(storedSessionId, openTools())
  moveHiddenPanel(null, storedSessionId)
  draftTools = null
}

const isChatPaneId = (paneId?: string): boolean =>
  paneId === 'workspace' || Boolean(paneId?.startsWith(TILE_PANE_PREFIX))

/** Count chat panes currently visible side-by-side in the layout tree. When more than one chat
 *  pane is on screen at once, they share the window's right-hand tool panel: hovering or clicking
 *  between visible split panes must not open/close that panel and shift the split divider under
 *  the pointer (which causes a rapid open/close feedback loop and closes Terminal mid-reach). */
function visibleChatPaneCount(): number {
  const tree = $layoutTree.get()

  if (!tree) {
    return 0
  }

  const hidden = $hiddenTreePanes.get()
  const routeCollapsed = $routeCollapsedPanes.get()
  let count = 0

  const visit = (node: LayoutNode) => {
    if (node.type === 'split') {
      node.children.forEach(visit)

      return
    }

    if (node.minimized) {
      return
    }

    const active = node.active ?? node.panes[0]

    if (active && isChatPaneId(active) && !hidden.has(active) && !routeCollapsed.has(active)) {
      count += 1
    }
  }

  visit(tree)

  return count
}

/** Follow the focused chat: record its tools while it is focused, put them back when it returns.
 *  Redesign only; classic keeps one panel for the whole window. */
export function bindChatToolPanels(): () => void {
  // The chat the tool stores currently describe: undefined until the redesign is bound, null a draft.
  let shown: null | string | undefined
  let applying = false

  const record = () => {
    if (applying || shown === undefined) {
      return
    }

    lastTools = openTools()

    if (shown === null) {
      draftTools = lastTools
    } else {
      remember(shown, lastTools)
    }
  }

  const apply = (tools: readonly ChatTool[]) => {
    lastTools = [...tools]
    applying = true
    // The user pinned it to see it beside every chat, whatever tools the next one has open.
    const pinnedPage = pinnedSidebarPage()

    try {
      evacuateToolsFromSessions()

      for (const tool of CHAT_TOOLS) {
        if (TOOL_STORES[tool].get() !== tools.includes(tool)) {
          TOOL_STORES[tool].set(tools.includes(tool))
        }
      }

      // Nothing open: a plugin's tab holds the panel on screen no more than its tools do.
      if (tools.length === 0 && !pinnedPage?.inPanel) {
        hideDeveloperToolPanel(OVERVIEW_PANE_ID)
      }

      if (pinnedPage) {
        // Closing Files folds the whole side, and the page stands in it. That listener is still queued behind
        // the chat change this runs in, so unfold right after it, before anything paints.
        queueMicrotask(() => {
          const folded = $collapsedTreeSides.get()

          // Not `setTreeSideCollapsed`: that also brings back panes the user closed on that side.
          if (pinnedPage.side && folded.has(pinnedPage.side)) {
            $collapsedTreeSides.set(new Set([...folded].filter(side => side !== pinnedPage.side)))
          }
        })
      }
    } finally {
      applying = false
    }
  }

  const follow = () => {
    const chat = $focusedStoredSessionId.get()

    if (!$portalShell.get()) {
      shown = undefined

      return
    }

    if (shown === undefined) {
      // Binding (boot, or the switch from classic): the persisted stores already describe this chat. A
      // new chat's own layout starts unset: the stores it booted with are not a layout the user chose
      // there, so the next new chat still starts from the last one (HADESK-447).
      evacuateToolsFromSessions()
      shown = chat
      draftTools = null

      if (chat === null) {
        lastTools = openTools()
      } else {
        record()
      }

      return
    }

    if (chat === shown) {
      return
    }

    // Compression rotated the conversation onto a new stored id: same chat, its entry moves along.
    if (shown !== null && chat !== null && currentSessionId(shown) === currentSessionId(chat)) {
      remember(chat, $chatToolPanels.get()[shown] ?? null)
      remember(shown, null)
      moveHiddenPanel(shown, chat)
      shown = chat

      return
    }
    shown = chat

    if (visibleChatPaneCount() > 1) {
      return
    }

    const saved = chat === null ? draftTools : $chatToolPanels.get()[chat]
    const tools = saved ?? lastTools
    apply(tools)

    // A chat that borrowed the last layout keeps it from here on, whatever is shown elsewhere next. A
    // visit also makes the chat the newest entry, so the bound drops the least recently visited. A new
    // chat keeps only what the user changes there: one left untouched starts from the last layout again.
    if (chat !== null) {
      remember(chat, tools)
    }
  }
  const onViewportChange = (narrow: boolean) => {
    if (!narrow && $portalShell.get()) {
      evacuateToolsFromSessions()
    }
  }

  const stops = [
    $focusedStoredSessionId.subscribe(follow),
    $portalShell.listen(follow),
    $narrowViewport.listen(onViewportChange),
    ...CHAT_TOOLS.map(tool => TOOL_STORES[tool].listen(record))
  ]

  return () => stops.forEach(stop => stop())
}

/** True while the route shows something other than a chat (a page, or an overlay over one). */
const $chatToolsOffRoute = atom(false)

export function setChatToolsOffRoute(off: boolean): void {
  $chatToolsOffRoute.set(off)
}

const $toolPanesInTree = computed($layoutTree, tree => (tree ? allPaneIds(tree).filter(isTool) : []))

/** Route-collapse every tool pane while off a chat, including one that joins the tree meanwhile (an
 *  agent opening a Browser tab in the background); release them all on return. */
export function bindChatToolRouteCollapse(): () => void {
  const sync = () => {
    const off = $chatToolsOffRoute.get()
    const panes = new Set($toolPanesInTree.get())

    for (const id of $routeCollapsedPanes.get()) {
      if (isTool(id) && !(off && panes.has(id))) {
        setPaneRouteCollapsed(id, false)
      }
    }

    if (off) {
      panes.forEach(id => setPaneRouteCollapsed(id, true))
    }
  }

  const stops = [$chatToolsOffRoute.subscribe(sync), $toolPanesInTree.listen(sync)]

  return () => stops.forEach(stop => stop())
}
