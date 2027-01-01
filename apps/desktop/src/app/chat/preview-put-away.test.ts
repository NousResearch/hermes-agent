// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

vi.mock('./right-rail/preview', () => ({ PreviewTilePane: () => null }))
vi.mock('./right-rail/preview-console-store', () => ({ forgetPreviewConsole: () => undefined }))

let popoutClosed: (tabId: string) => void = () => undefined

beforeEach(() => {
  window.localStorage.clear()
  vi.resetModules()
  ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = {
    onBrowserPopoutClosed: (listener: typeof popoutClosed) => {
      popoutClosed = listener
    }
  }
})

afterEach(() => {
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
  vi.resetModules()
})

const SIDE = ['portal-overview', 'files', 'review', 'terminal']
const page = (url: string) => ({ kind: 'url', label: 'Page', source: url, url }) as const

async function setup(portal: boolean) {
  const preview = await import('@/store/preview')
  const session = await import('@/store/session')
  const tree = await import('@/components/pane-shell/tree/store')
  const model = await import('@/components/pane-shell/tree/model')
  const { registry } = await import('@/contrib/registry')
  const { $shellChoice } = await import('@/store/shell-variant')
  const { watchPreviewTiles } = await import('./preview-tile')

  $shellChoice.set(portal)
  registry.register({
    area: 'panes',
    data: { placement: 'main', uncloseable: true },
    id: 'workspace',
    render: () => null
  })

  if (portal) {
    for (const id of SIDE) {
      registry.register({ area: 'panes', data: { placement: 'right' }, id, render: () => null })
    }
  }

  tree.declareDefaultTree(
    portal
      ? model.split('row', [model.group(['workspace']), model.group(SIDE)])
      : model.group(['workspace'])
  )
  tree.watchContributedPanes()
  watchPreviewTiles()
  session.$selectedStoredSessionId.set('chat-1')

  return {
    browser: () => tree.treePanesWithPrefix('preview-tile:')[0]!,
    leaveAndReturn: () => {
      session.$selectedStoredSessionId.set('chat-2')
      session.$selectedStoredSessionId.set('chat-1')
    },
    model,
    preview,
    tree
  }
}

it('a Browser put away with its shortcut stays away when the user returns, until a page opens', async () => {
  const { browser, leaveAndReturn, preview, tree } = await setup(false)

  preview.openPreview(page('https://example.com/'))
  const pane = browser()
  expect(tree.isPaneVisible(pane)).toBe(true)

  preview.toggleBrowserTab()
  leaveAndReturn()
  expect(tree.isPaneVisible(pane)).toBe(false)

  preview.openPreview(page('https://example.com/new'))
  expect(tree.isPaneVisible(browser())).toBe(true)
})

it('a minimized preview column stays minimized when the user returns', async () => {
  const { browser, leaveAndReturn, model, preview, tree } = await setup(false)
  const zone = () => model.findGroupOfPane(tree.$layoutTree.get()!, browser())!

  preview.openPreview(page('https://example.com/'))
  tree.setTreeGroupMinimized(zone().id, true)
  leaveAndReturn()
  expect(zone().minimized).toBe(true)

  preview.openPreview(page('https://example.com/new'))
  expect(Boolean(zone().minimized)).toBe(false)
})

it('a minimized column with several tabs stays minimized when the user returns', async () => {
  const { browser, leaveAndReturn, model, preview, tree } = await setup(false)
  const zone = () => model.findGroupOfPane(tree.$layoutTree.get()!, browser())!

  preview.openPreview(page('https://example.com/'))
  preview.newBrowserTab()
  expect(zone().panes).toHaveLength(2)

  tree.setTreeGroupMinimized(zone().id, true)
  leaveAndReturn()
  expect([zone().panes.length, zone().minimized]).toEqual([2, true])
})

it('opening a file for a background chat leaves the current side closed until a foreground open', async () => {
  const { preview, tree } = await setup(true)
  const { localPreviewTarget } = await import('@/lib/local-preview')
  const note = localPreviewTarget('/vault/source.md')!

  preview.openPreview(note)
  tree.setTreeSideCollapsed('right', true)
  preview.openPreview(localPreviewTarget('/vault/target.md')!, 'chat-2')

  expect(preview.$previewTabs.get()).toHaveLength(2)
  expect(preview.$previewTarget.get()?.path).toBe(note.path)
  expect(tree.$collapsedTreeSides.get().has('right')).toBe(true)

  preview.openPreview(note)
  expect(tree.$collapsedTreeSides.get().has('right')).toBe(false)
})

it('closing the Browser shuts the side panel it opened, and leaves one that was open', async () => {
  const { preview, tree } = await setup(true)
  const shown = () => tree.isPaneVisible('portal-overview')
  const openAndClose = () => {
    preview.openPreview(page('https://example.com/'))
    preview.closeRightRailTab(preview.$previewTabs.get()[0]!.id)
  }

  SIDE.forEach(id => tree.setTreePaneHidden(id, true))
  openAndClose()
  expect(shown()).toBe(false)

  tree.revealTreePane('portal-overview')
  openAndClose()
  expect(shown()).toBe(true)
})

it('closing the Browser leaves a side panel the user hid and opened again', async () => {
  const { browser, preview, tree } = await setup(true)
  SIDE.forEach(id => tree.setTreePaneHidden(id, true))

  preview.openPreview(page('https://example.com/'))
  ;[...SIDE, browser()].forEach(id => tree.setTreePaneHidden(id, true))
  tree.revealTreePane('review')
  tree.setTreePaneHidden('portal-overview', false)
  preview.openPreview(page('https://example.com/again'))
  tree.setTreePaneHidden('review', true)
  preview.closeRightRailTab(preview.$previewTabs.get()[0]!.id)

  expect(tree.$hiddenTreePanes.get().has('portal-overview')).toBe(false)
})

it('closing the Browser leaves a plugin pane that stood alone in the side panel', async () => {
  const { preview, tree } = await setup(true)
  const { registry } = await import('@/contrib/registry')

  registry.register({
    area: 'panes',
    data: { dock: { pane: 'files', pos: 'center' }, placement: 'right' },
    id: 'notes',
    render: () => null
  })
  tree.revealTreePane('notes')
  SIDE.forEach(id => tree.setTreePaneHidden(id, true))

  preview.openPreview(page('https://example.com/'))
  preview.closeRightRailTab(preview.$previewTabs.get()[0]!.id)

  expect(tree.isPaneVisible('notes')).toBe(true)
  expect(SIDE.some(id => tree.isPaneVisible(id))).toBe(false)
  expect(tree.$hiddenTreePanes.get().has('portal-overview')).toBe(true)
})

it('Pop in brings the page back in front', async () => {
  const { browser, preview, tree } = await setup(true)

  preview.openPreview(page('https://example.com/'))
  const id = preview.$previewTabs.get()[0]!.id
  preview.markBrowserTabPopped(id, true)
  expect(browser()).toBeUndefined()
  // Popping out moved the selection on.
  const { selectRightRailTab } = await import('@/store/layout')
  selectRightRailTab(null)
  tree.revealTreePane('portal-overview')

  popoutClosed(id)
  expect(tree.isPaneVisible(browser())).toBe(true)
})
