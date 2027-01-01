// @vitest-environment jsdom
/** Every chat comes back with its side panel as it was left, whatever was open in it and however that was closed.
 *  The tabs are bound as in app/contrib/controller.tsx (Review is not here). Own file: the sides and the preview
 *  mirror have no unbind. */
import { atom } from 'nanostores'
import { afterAll, afterEach, beforeAll, expect, it, vi } from 'vitest'

vi.mock('../chat/right-rail/preview', () => ({ PreviewTilePane: () => null }))
vi.mock('../chat/right-rail/preview-console-store', () => ({ forgetPreviewConsole: () => undefined }))

import { closeFilesPane } from '@/app/contrib/close-files-pane'
import { bindLayoutSides } from '@/app/contrib/layout-sides'
import { closeFocusedTreeTab } from '@/components/pane-shell/tree/close-focused-tab'
import { allPaneIds, findGroupOfPane, group, split } from '@/components/pane-shell/tree/model'
import {
  $collapsedTreeSides,
  $hiddenTreePanes,
  $layoutTree,
  $narrowViewport,
  $userPlacedPanes,
  activateTreePane,
  bindPaneVisibility,
  bindToolPaneCollapse,
  closeTabPane,
  isPaneVisible,
  moveTreePane,
  noteActiveTreeGroup,
  revealTreePane,
  setTreePaneHidden,
  treeSideOfPane,
  watchContributedPanes
} from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import {
  $fileBrowserOpen,
  CHAT_SIDEBAR_PANE_ID,
  setFileBrowserOpen,
  setSidebarOpen,
  togglePanesFlipped
} from '@/store/layout'
import { $overviewOpen, closeOverviewPane, openOverviewPane, OVERVIEW_PANE_ID } from '@/store/overview-pane'
import { setPaneOpen } from '@/store/panes'
import { $previewTabs, openPreview, setPreviewTabPinned } from '@/store/preview'
import { $selectedStoredSessionId } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { watchPreviewTiles } from '../chat/preview-tile'
import { $terminalTakeover, setTerminalTakeover } from '../right-sidebar/store'
import { toggleTerminalPane } from '../right-sidebar/terminal/reveal-focus'

import { $chatToolPanels, bindChatToolPanels } from './chat-tool-panel'
import { $developerToolShown, toggleDeveloperToolPanel, toggleOverviewPane } from './developer-tool-panel'

const NOTES = 'plugin:notes'
const COLUMN = 'plugin:column'
const PANEL = [OVERVIEW_PANE_ID, 'files', 'terminal']
const PAGE = { kind: 'url', label: 'docs', source: 'https://example.com/', url: 'https://example.com/' } as const

const LAYOUTS = {
  alone: () => split('row', [group(['sessions']), group(['workspace']), group(PANEL)]),
  "with a plugin's tab": () => split('row', [group(['sessions']), group(['workspace']), group([...PANEL, NOTES])]),
  'above a plugin': () =>
    split('row', [group(['sessions']), group(['workspace']), split('column', [group(PANEL), group([NOTES])])]),
  "beside a plugin's own column": () =>
    split('row', [group(['sessions']), group(['workspace']), group(PANEL), group([COLUMN])]),
  'between the chat and the sessions': () =>
    split('row', [group(['workspace']), group([...PANEL, NOTES]), group(['sessions'])]),
  'under Files in a zone of its own': () =>
    split('row', [
      group(['sessions']),
      group(['workspace']),
      split('column', [group(['files']), group([OVERVIEW_PANE_ID, 'terminal'])])
    ])
}

const isPage = (id: string) => id.startsWith('preview-tile:')
const lastPage = () => `preview-tile:${$previewTabs.get().at(-1)!.id}`

/** The tabs the side panel offers, or none while it is off screen. */
const side = () =>
  allPaneIds($layoutTree.get()!).filter(
    id =>
      (PANEL.includes(id) || id === NOTES || isPage(id)) &&
      !$hiddenTreePanes.get().has(id) &&
      !$collapsedTreeSides.get().has(treeSideOfPane(id)!) &&
      !findGroupOfPane($layoutTree.get()!, id)!.minimized
  )

// What of it is the chat's: a plugin's tab is the window's.
const own = (ids: string[]) => ids.filter(id => id !== NOTES).sort()

/** Folded once nothing is left there: a plugin's tab would show the side again after a restart. */
const staysShut = () => {
  const here = treeSideOfPane(OVERVIEW_PANE_ID)!
  const left = allPaneIds($layoutTree.get()!).filter(
    id => treeSideOfPane(id) === here && !$hiddenTreePanes.get().has(id)
  )

  return left.length > 0 || $collapsedTreeSides.get().has(here)
}

/** What the next start finds: a value written too early can stay in storage after the store has the right one. */
const saved = () =>
  Object.entries(JSON.parse(localStorage.getItem('hermes.desktop.chatToolPanels.v1')!))
    .map(([chat, tools]) => `${chat}: ${tools}`)
    .sort()
    .join('; ')

/** Another chat comes on screen, and the sidebar button reads the side, as on every render. */
const visit = (chat: null | string) => {
  $selectedStoredSessionId.set(chat)
  $developerToolShown.get()
}

/** The sidebar button. */
const show = (shown: boolean) => {
  if ($developerToolShown.get() !== shown) {
    toggleDeveloperToolPanel()
  }
}

const OPEN = {
  Overview: () => show(true),
  Files: () => setFileBrowserOpen(true),
  Terminal: () => setTerminalTakeover(true),
  page: () => openPreview(PAGE)
}

type Tab = keyof typeof OPEN

const IDS: Record<Tab, () => string> = {
  Overview: () => OVERVIEW_PANE_ID,
  Files: () => 'files',
  Terminal: () => 'terminal',
  page: lastPage
}

const TABS = Object.keys(OPEN) as Tab[]
const COMBINATIONS = Array.from({ length: 2 ** TABS.length - 1 }, (_, n) =>
  TABS.filter((_tab, i) => (n + 1) & (1 << i))
)

const inFront = (id: string, close: () => unknown) => () => {
  const zone = findGroupOfPane($layoutTree.get()!, id)!
  activateTreePane(zone.id, id)
  noteActiveTreeGroup(zone.id)
  close()
}

const CLOSE: [how: string, tab: null | Tab, close: () => unknown][] = [
  ['left open', null, () => undefined],
  ['sidebar button', null, () => show(false)],
  ['× on Files', 'Files', () => closeTabPane('files')],
  ['⌘W on Files', 'Files', inFront('files', closeFocusedTreeTab)],
  ['× on Terminal', 'Terminal', inFront('terminal', () => closeTabPane('terminal'))],
  ["Terminal's key", 'Terminal', inFront('terminal', toggleTerminalPane)],
  ['⌘W on Overview', 'Overview', inFront(OVERVIEW_PANE_ID, closeFocusedTreeTab)],
  ["Overview's key", 'Overview', inFront(OVERVIEW_PANE_ID, toggleOverviewPane)],
  ['× on the page', 'page', () => closeTabPane(lastPage())]
]

const addPane = (id: string, placement: string) =>
  registry.register({
    area: 'panes',
    data: { placement, uncloseable: id === 'workspace' || id === OVERVIEW_PANE_ID },
    id,
    render: () => null
  })

const stops: (() => void)[] = []
const plugins: (() => void)[] = []
const removePlugins = () => plugins.splice(0).forEach(remove => remove())

/** A window with these chats, each with its side panel closed by the button; the last one is on screen. */
const start = (layout: ReturnType<typeof split>, ...chats: string[]) => {
  $shellChoice.set(true)
  $narrowViewport.set(false)
  visit('blank')
  $previewTabs.set([])
  $chatToolPanels.set({})
  removePlugins()
  // Files in a zone of its own: the user dragged it there.
  $userPlacedPanes.set(new Set(findGroupOfPane(layout, OVERVIEW_PANE_ID)!.panes.includes('files') ? [] : ['files']))
  $layoutTree.set(layout)
  plugins.push(...[NOTES, COLUMN].filter(id => allPaneIds(layout).includes(id)).map(id => addPane(id, 'right')))

  // A new chat starts as the last one: none is left open.
  for (const chat of ['blank', ...chats]) {
    visit(chat)
    show(true)
    show(false)
  }
}

beforeAll(() => {
  $shellChoice.set(true)
  stops.push(
    addPane('sessions', 'left'),
    addPane('workspace', 'main'),
    addPane(OVERVIEW_PANE_ID, 'right'),
    addPane('files', 'right'),
    addPane('terminal', 'bottom')
  )
  $layoutTree.set(split('row', [group(['sessions']), group(['workspace'])]))
  setSidebarOpen(true)
  bindLayoutSides()
  bindPaneVisibility('files', $fileBrowserOpen, closeFilesPane, () => setFileBrowserOpen(true))
  bindPaneVisibility(OVERVIEW_PANE_ID, $overviewOpen, closeOverviewPane, openOverviewPane)
  bindToolPaneCollapse(
    'terminal',
    $terminalTakeover,
    () => setTerminalTakeover(false),
    () => setTerminalTakeover(true),
    atom(false)
  )
  watchContributedPanes()
  watchPreviewTiles()
  stops.push(bindChatToolPanels())
})

afterEach(() => {
  removePlugins()
  $userPlacedPanes.set(new Set())
})

afterAll(() => {
  stops.forEach(stop => stop())
  $previewTabs.set([])
  $layoutTree.set(null)
  $selectedStoredSessionId.set(null)
  $shellChoice.set(null)
})

let round = 0

const CASES = Object.entries(LAYOUTS).flatMap(
  ([where, layout]) =>
    [
      [where, layout, false],
      [`${where}, the sides swapped`, layout, true]
    ] as const
)

it.each(CASES)('a chat comes back as it was left, its panel %s', (_where, layout, swapped) => {
  const panes = allPaneIds(layout())
  const wrong: string[] = []

  for (const open of COMBINATIONS) {
    for (const [how, tab, close] of CLOSE.filter(([, closes]) => !closes || open.includes(closes))) {
      round += 1
      const [closed, overview, chat] = [`closed ${round}`, `overview ${round}`, `chat ${round}`] as const
      start(layout(), closed, overview, chat)
      visit(overview)
      show(true)
      const withOverview = side()

      visit(chat)
      open.forEach(each => OPEN[each]())
      const opened = own(side())

      if (!open.every(each => opened.includes(IDS[each]()))) {
        wrong.push(`${open.join('+')}: [${opened}] opened`)
      }

      if (swapped) {
        togglePanesFlipped()
      }

      if (own(side()).join() !== opened.join()) {
        wrong.push(`${open.join('+')}: [${side()}] on screen after the swap`)
      }

      close()
      const left = own(side()).length > 0 ? side() : []
      const list = saved()

      const check = (at: null | string, wanted: string[]) => {
        visit(at)
        const column = !panes.includes(COLUMN) || isPaneVisible(COLUMN)

        if (side().join() !== wanted.join() || saved() !== list || !column) {
          wrong.push(
            `${open.join('+')}, ${how}, then ${at ?? 'a new chat'}: [${side()}], not [${wanted}]; saved ${saved()}`
          )
        }
      }

      // Files closes alone: the chat's other tabs stay.
      if (tab === 'Files' && own(left).join() !== opened.filter(id => id !== 'files').join()) {
        wrong.push(`${open.join('+')}, ${how}: [${left}] stays of [${opened}]`)
      }

      if ((how === 'sidebar button' || panes.includes(NOTES)) && !staysShut()) {
        wrong.push(`${open.join('+')}, ${how}: not folded`)
      }

      check(closed, [])
      check(chat, left)
      check(overview, withOverview)
      check(chat, left)
      check(null, own(left.filter(id => !isPage(id))).length > 0 ? left.filter(id => !isPage(id)) : [])
    }
  }

  expect(wrong).toEqual([])
})

it('keeps a pinned page in front in a chat with nothing else open, until the button hides it there', () => {
  start(LAYOUTS.alone(), 'plain', 'owner')
  OPEN.Files()
  OPEN.Terminal()
  OPEN.page()
  const page = lastPage()
  setPreviewTabPinned($previewTabs.get().at(-1)!.id, true)
  const left = side()

  visit('plain')
  expect(side()).toEqual([page])
  expect(isPaneVisible(page)).toBe(true)

  show(false)
  expect(side()).toEqual([])

  // Shown again in its own chat, it leaves the other one closed.
  visit('owner')
  revealTreePane(page)
  expect(side()).toEqual(left)
  visit('plain')
  expect(side()).toEqual([])
})

it('a page opened in a narrow window has its place once the window is wide again', () => {
  start(LAYOUTS.alone(), 'chat')
  $narrowViewport.set(true)
  OPEN.page()
  $narrowViewport.set(false)
  expect(side()).toContain(lastPage())
})

it("a plugin's tab left alone in the panel stays as the window gets narrow and wide", () => {
  start(LAYOUTS["with a plugin's tab"](), 'chat')
  OPEN.Overview()
  inFront(OVERVIEW_PANE_ID, closeFocusedTreeTab)()
  expect(side()).toEqual([NOTES])
  $narrowViewport.set(true)
  $narrowViewport.set(false)
  expect(side()).toEqual([NOTES])
})

it("a plugin's tab stays away in a chat with only Files, which the user put below it", () => {
  start(
    split('row', [
      group(['sessions']),
      split('column', [group(['workspace']), group(['files'])]),
      group([OVERVIEW_PANE_ID, 'terminal', NOTES])
    ]),
    'closed',
    'overview',
    'files'
  )
  OPEN.Files()
  visit('overview')
  OPEN.Overview()
  visit('closed')
  visit('files')
  expect(side()).toEqual(['files'])
})

it("a plugin's tab stays between two chats with only Files, in a zone of its own above it", () => {
  start(
    split('row', [
      group(['sessions']),
      group(['workspace']),
      split('column', [group(['files']), group([OVERVIEW_PANE_ID, 'terminal', NOTES])])
    ]),
    'one',
    'other'
  )
  OPEN.Files()
  visit('one')
  OPEN.Files()
  expect(side()).toEqual(['files', NOTES])
  visit('other')
  expect(side()).toEqual(['files', NOTES])
})

it("with Overview dragged below the chat, a chat with nothing open leaves a plugin's own column alone", () => {
  start(LAYOUTS["beside a plugin's own column"](), 'closed', 'chat')
  OPEN.Overview()
  moveTreePane(OVERVIEW_PANE_ID, { groupId: findGroupOfPane($layoutTree.get()!, 'workspace')!.id, pos: 'bottom' })
  setTreePaneHidden(COLUMN, true)
  visit('closed')
  setTreePaneHidden(COLUMN, false)
  expect(isPaneVisible(COLUMN)).toBe(true)
})

it('in the classic layout the side folds with Files, whatever else stands there', () => {
  start(LAYOUTS.alone(), 'chat')
  $shellChoice.set(false)
  $layoutTree.set(LAYOUTS.alone())
  OPEN.Terminal()
  OPEN.Files()
  expect(side()).toEqual(['files', 'terminal'])
  setFileBrowserOpen(false)
  expect(side()).toEqual([])
})

it('the sessions list closes beside an open side panel, and stays closed as the sides swap', () => {
  start(LAYOUTS.alone(), 'chat')
  OPEN.Overview()
  setPaneOpen(CHAT_SIDEBAR_PANE_ID, false)
  expect([...$collapsedTreeSides.get()]).toEqual(['left'])
  togglePanesFlipped()
  expect([...$collapsedTreeSides.get()]).toEqual(['right'])
  setSidebarOpen(true)
  expect([...$collapsedTreeSides.get()]).toEqual([])
})

it('a tab closed in the side panel stays closed', () => {
  start(LAYOUTS["with a plugin's tab"](), 'closed', 'chat')
  OPEN.Overview()
  closeTabPane(NOTES)
  visit('closed')
  visit('chat')
  expect(side()).toEqual([OVERVIEW_PANE_ID])
})
