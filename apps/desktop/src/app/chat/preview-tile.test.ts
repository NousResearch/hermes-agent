// @vitest-environment jsdom
import { afterEach, beforeAll, beforeEach, describe, expect, it, onTestFinished, vi } from 'vitest'

vi.mock('./right-rail/preview', () => ({
  PreviewTilePane: () => null
}))

vi.mock('./right-rail/preview-console-store', () => ({
  forgetPreviewConsole: () => undefined
}))

import { registry } from '@/contrib/registry'
import { noteBrowserPage } from '@/store/browser-pages'
import { $previewTabs, closeRightRail, openPreview } from '@/store/preview'
import { $shellChoice } from '@/store/shell-variant'

import { browserTabExternalUrl, browserTabLabel, watchPreviewTiles } from './preview-tile'

beforeAll(() => {
  watchPreviewTiles()
})

afterEach(() => {
  closeRightRail()
})

describe('browserTabLabel', () => {
  const target = { kind: 'url', label: 'Browser', source: 'about:blank', url: 'about:blank' } as const

  it('names the tab after the page', () => {
    expect(browserTabLabel(target, { title: 'Hacker News', url: 'https://news.ycombinator.com/' })).toBe('Hacker News')
  })

  // Chromium hands back the address as the title when the page never set one,
  // which is a worse tab label than the host it came from.
  it('falls back to the host when the page has no title of its own', () => {
    expect(browserTabLabel(target, { title: '', url: 'https://www.example.com/a/b' })).toBe('example.com')
    expect(browserTabLabel(target, { title: 'https://example.com/a', url: 'https://example.com/a' })).toBe(
      'example.com'
    )
  })

  it('falls back to the surface when there is no page and no host', () => {
    expect(browserTabLabel(target)).toBe('Browser')
    expect(browserTabLabel(target, { title: '', url: 'about:blank' })).toBe('Browser')
  })

  // A tab restored from storage has reported nothing yet, so its target is all
  // there is to name it by.
  it('names an unreported tab from its target', () => {
    expect(browserTabLabel({ ...target, url: 'https://github.com/nous' })).toBe('github.com')
  })
})

describe('browserTabExternalUrl', () => {
  const openBrowser = (url: string) => {
    openPreview({ kind: 'url', label: 'Browser', source: url, url })

    return $previewTabs.get().find(tab => tab.target.kind === 'url')!.id
  }

  it('hands the live page to the OS browser, not the address the tab was opened with', () => {
    const tabId = openBrowser('https://example.com')

    noteBrowserPage(tabId, { title: 'Hacker News', url: 'https://news.ycombinator.com/' })

    expect(browserTabExternalUrl(tabId)).toBe('https://news.ycombinator.com/')
  })

  it('falls back to the target when the tab has not reported a page yet', () => {
    expect(browserTabExternalUrl(openBrowser('https://github.com/nous'))).toBe('https://github.com/nous')
  })

  it('refuses about:blank and other non-pages', () => {
    expect(browserTabExternalUrl(openBrowser('about:blank'))).toBeNull()
  })

  it('is null for a file peek', () => {
    openPreview(fileTarget('/tmp/a.ts'))

    expect(browserTabExternalUrl('file:/tmp/a.ts')).toBeNull()
  })
})

type DockData =
  | { collapsible?: boolean; dock?: { pane?: string; pos?: string }; lifecycleKeepAlive?: boolean }
  | undefined

function paneDataOf(paneId: string) {
  return registry.getArea('panes').find(entry => entry.id === paneId)?.data as DockData
}

function dockOf(paneId: string) {
  return paneDataOf(paneId)?.dock
}

const fileTarget = (path: string) =>
  ({ kind: 'file', label: path.split('/').at(-1) ?? path, path, source: path, url: path }) as const

// The zone reads this flag off the registered pane to offer Hide (kept-mounted,
// inert body) instead of Minimize — so it has to come through the mirror, not
// just be declared on the tile.
describe('preview tiles keep a live page alive across Hide', () => {
  it('registers a Browser tab with lifecycleKeepAlive while a text peek stays evictable', () => {
    openPreview({ kind: 'url', label: 'Browser', source: 'https://example.com', url: 'https://example.com' })
    openPreview(fileTarget('/tmp/a.ts'))

    const browserId = $previewTabs.get().find(tab => tab.target.kind === 'url')!.id

    expect(paneDataOf(`preview-tile:${browserId}`)?.lifecycleKeepAlive).toBe(true)
    expect(paneDataOf('preview-tile:file:/tmp/a.ts')?.lifecycleKeepAlive).toBeFalsy()
  })
})

// A zone holding only file peeks had no "+" at all: the strip asks each tab
// what it mints, and a file tab declined (#148954).
describe('a file preview tab offers the strip "+"', () => {
  it('mints a new Browser from a file-only preview zone', () => {
    openPreview(fileTarget('/tmp/only.ts'))

    const newTab = (paneDataOf('preview-tile:file:/tmp/only.ts') as { newTab?: () => void } | undefined)?.newTab

    expect(newTab).toBeTypeOf('function')
    newTab!()
    expect($previewTabs.get().filter(tab => tab.target.kind === 'url')).toHaveLength(1)
  })
})

describe('preview tiles are narrow sheets in the redesign', () => {
  // Below wide a docked preview column crushed the chat; the redesign routes
  // preview panes through NarrowOverlays instead, which needs `collapsible`.
  it('registers as collapsible in the portal shell and never in classic', () => {
    onTestFinished(() => $shellChoice.set(null))

    $shellChoice.set(false)
    openPreview(fileTarget('/tmp/classic.ts'))

    expect(paneDataOf('preview-tile:file:/tmp/classic.ts')?.collapsible).toBeUndefined()

    $shellChoice.set(true)

    expect(paneDataOf('preview-tile:file:/tmp/classic.ts')?.collapsible).toBe(true)
  })
})

describe('preview tiles stack, not split (#93610)', () => {
  it('docks the first preview right and stacks the second as a center tab in the same zone', () => {
    openPreview(fileTarget('/tmp/a.ts'))

    const first = dockOf('preview-tile:file:/tmp/a.ts')

    expect(first?.pos).toBe('right')

    openPreview(fileTarget('/tmp/b.ts'))

    const second = dockOf('preview-tile:file:/tmp/b.ts')

    expect(second?.pos).toBe('center')
    expect(second?.pane).toBe('preview-tile:file:/tmp/a.ts')

    // The first pane's registration is untouched — one preview zone, two tabs.
    expect(dockOf('preview-tile:file:/tmp/a.ts')?.pos).toBe('right')
  })

  it('lets a lone preview open its own right-docked zone again after all tabs closed', () => {
    openPreview(fileTarget('/tmp/a.ts'))
    openPreview(fileTarget('/tmp/b.ts'))
    closeRightRail()

    openPreview(fileTarget('/tmp/c.ts'))

    expect(dockOf('preview-tile:file:/tmp/c.ts')?.pos).toBe('right')
  })
})

// ---------------------------------------------------------------------------
// Session-scoped rail (#73890): only the FOCUSED session's tabs (plus pins)
// become panes, so switching sessions swaps the drawer, and pinning a tab
// surfaces it in every session.
// ---------------------------------------------------------------------------

describe('preview tiles mirror the visible session tabs', () => {
  beforeEach(() => {
    window.localStorage.clear()
    vi.resetModules()
  })

  afterEach(() => {
    vi.resetModules()
  })

  async function setup() {
    const preview = await import('@/store/preview')
    const session = await import('@/store/session')
    const tree = await import('@/components/pane-shell/tree/store')
    const model = await import('@/components/pane-shell/tree/model')
    const { registry } = await import('@/contrib/registry')
    const { watchPreviewTiles } = await import('./preview-tile')

    registry.register({
      area: 'panes',
      data: { placement: 'main', uncloseable: true },
      id: 'workspace',
      render: () => null,
      title: 'workspace'
    })
    tree.declareDefaultTree(model.group(['workspace'], { active: 'workspace', id: 'grp-main' }))
    // The app root wires registry changes into the tree; mirror it here.
    tree.watchContributedPanes()
    watchPreviewTiles()

    return { model, preview, session, tree }
  }

  it('docks a redesigned browser into the prepared tool panel, including after a session switch', async () => {
    const { preview, session, tree, model } = await setup()
    const { registry } = await import('@/contrib/registry')
    const { $shellChoice } = await import('@/store/shell-variant')
    const { prepareDeveloperToolPanel } = await import('../redesign/developer-tool-panel')
    $shellChoice.set(true)

    for (const id of ['files', 'review', 'terminal']) {
      registry.register({ area: 'panes', id, data: { placement: 'right' }, render: () => null })
    }

    tree.$layoutTree.set(model.split('row', [model.group(['workspace']), model.group(['files', 'review', 'terminal'])]))
    prepareDeveloperToolPanel('terminal')
    session.$selectedStoredSessionId.set('sess-1')
    preview.openBrowserTab()
    const browser = tree.treePanesWithPrefix('preview-tile:')[0]
    expect(browser).toBeTruthy()
    expect(model.findGroupOfPane(tree.$layoutTree.get()!, browser)?.id)
      .toBe(model.findGroupOfPane(tree.$layoutTree.get()!, 'files')?.id)
    session.$selectedStoredSessionId.set('sess-2')
    session.$selectedStoredSessionId.set('sess-1')
    expect(model.findGroupOfPane(tree.$layoutTree.get()!, browser)?.id)
      .toBe(model.findGroupOfPane(tree.$layoutTree.get()!, 'files')?.id)
  })

  const htmlTarget = (path: string) =>
    ({
      kind: 'file',
      label: path.split('/').at(-1) ?? path,
      path,
      previewKind: 'html',
      source: path,
      url: `file://${path}`
    }) as const

  it('keeps classic previews out of the right panel', async () => {
    const { preview, session, tree, model } = await setup()
    const { $shellChoice } = await import('@/store/shell-variant')
    $shellChoice.set(false)
    session.$selectedStoredSessionId.set('sess-1')

    preview.openPreview(fileTarget('/work/classic.html'))

    const pane = tree.treePanesWithPrefix('preview-tile:')[0]

    expect(pane).toBeTruthy()
    expect(model.findGroupOfPane(tree.$layoutTree.get()!, pane!)?.panes).toEqual([pane])
  })

  it('returns the side panel to Overview when its last page closes', async () => {
    const { preview, session, tree, model } = await setup()
    const { registry } = await import('@/contrib/registry')
    const { $shellChoice } = await import('@/store/shell-variant')
    const { setTreePaneHidden } = await import('@/components/pane-shell/tree/store')
    $shellChoice.set(true)

    registry.register({
      area: 'panes',
      data: { placement: 'right', uncloseable: true },
      id: 'portal-overview',
      render: () => null
    })
    registry.register({ area: 'panes', data: { placement: 'right' }, id: 'files', render: () => null })
    tree.$layoutTree.set(
      model.split('row', [
        model.group(['workspace']),
        model.group(['portal-overview', 'files'], { active: 'files' })
      ])
    )
    tree.setTreePaneHidden('portal-overview', true)
    tree.setTreePaneHidden('files', true)
    session.$selectedStoredSessionId.set('sess-1')

    preview.openPreview(fileTarget('/work/last.html'))
    const pane = tree.treePanesWithPrefix('preview-tile:')[0]!
    tree.closeTabPane(pane)

    expect(tree.treePanesWithPrefix('preview-tile:')).toHaveLength(0)
    expect(tree.$hiddenTreePanes.get().has('portal-overview')).toBe(false)
  })

  it('keeps pages as sibling side-panel tabs: switch one, close one', async () => {
    const { preview, session, tree, model } = await setup()
    const { registry } = await import('@/contrib/registry')
    const { $shellChoice } = await import('@/store/shell-variant')
    const layout = await import('@/store/layout')
    $shellChoice.set(true)

    for (const id of ['files', 'review', 'terminal']) {
      registry.register({ area: 'panes', data: { placement: 'right' }, id, render: () => null })
    }

    tree.$layoutTree.set(
      model.split('row', [
        model.group(['workspace']),
        model.group(['files', 'review', 'terminal'], { active: 'files' })
      ])
    )
    session.$selectedStoredSessionId.set('sess-1')

    preview.openPreview(fileTarget('/work/a.html'))
    preview.openPreview(fileTarget('/work/b.html'))

    const panes = tree.treePanesWithPrefix('preview-tile:')

    expect(panes).toHaveLength(2)
    expect(new Set(panes.map(id => model.findGroupOfPane(tree.$layoutTree.get()!, id)?.id)).size).toBe(1)

    // Picking a page's tab fronts that page in the panel.
    layout.selectRightRailTab(preview.$previewTabs.get()[1]!.id)
    const group = model.findGroupOfPane(tree.$layoutTree.get()!, panes[1]!)

    expect(model.findGroup(tree.$layoutTree.get()!, group!.id)?.active).toBe(panes[1])

    // Closing one page's ✕ leaves its sibling open.
    tree.closeTabPane(panes[1]!)

    expect(tree.treePanesWithPrefix('preview-tile:')).toEqual([panes[0]])
    expect(preview.$previewTabs.get()).toHaveLength(1)
  })

  it('renders only the focused session previews, pinning spans sessions', async () => {
    const { preview, session, tree } = await setup()

    session.$selectedStoredSessionId.set('sess-1')
    preview.openPreview(htmlTarget('/work/a.html'))

    expect(tree.treePanesWithPrefix('preview-tile:')).toHaveLength(1)

    // Switching sessions hides the pane (the tab stays open in the store).
    session.$selectedStoredSessionId.set('sess-2')
    expect(tree.treePanesWithPrefix('preview-tile:')).toHaveLength(0)
    expect(preview.$previewTabs.get()).toHaveLength(1)

    // Pinning makes it visible again in the new session.
    preview.setPreviewTabPinned(preview.$previewTabs.get()[0]!.id, true)
    expect(tree.treePanesWithPrefix('preview-tile:')).toHaveLength(1)

    // And closing the tab removes the pane for good.
    preview.closeRightRailTab(preview.$previewTabs.get()[0]!.id)
    expect(tree.treePanesWithPrefix('preview-tile:')).toHaveLength(0)
  })

  it('fronts the tab a session last had in front when switching back to it', async () => {
    const { preview, session } = await setup()
    const layout = await import('@/store/layout')

    session.$selectedStoredSessionId.set('sess-1')
    preview.openPreview(htmlTarget('/work/a.html'))
    preview.openPreview(htmlTarget('/work/b.html'))
    const bId = layout.$rightRailActiveTabId.get()

    preview.openPreview(htmlTarget('/work/a.html'))
    layout.selectRightRailTab(bId)

    session.$selectedStoredSessionId.set('sess-2')
    preview.openPreview(htmlTarget('/work/c.html'))

    session.$selectedStoredSessionId.set('sess-1')
    expect(layout.$rightRailActiveTabId.get()).toBe(bId)
  })

  const browserTarget = (url: string) => ({ kind: 'url', label: url, source: url, url }) as const

  it('unmounts only the longest-hidden live page past the cap, and reopens it on return', async () => {
    const { preview, session, tree } = await setup()
    const { registry } = await import('@/contrib/registry')
    const contribution = (id: string) => registry.getArea('panes').find(pane => pane.id === `preview-tile:${id}`)
    const ids: string[] = []

    for (let index = 0; index < 10; index++) {
      session.$selectedStoredSessionId.set(`sess-cap-${index}`)
      preview.openPreview(browserTarget(`https://cap-${index}.example`))
      ids.push(preview.$previewTabs.get().at(-1)!.id)
    }

    // Nine hidden, eight kept: the first session's page was let go.
    expect(contribution(ids[0]!)).toBeUndefined()
    ids.slice(1).forEach(id => expect(contribution(id)).toBeDefined())
    expect(preview.$previewTabs.get()).toHaveLength(10)

    session.$selectedStoredSessionId.set('sess-cap-0')
    expect(contribution(ids[0]!)).toBeDefined()
    expect(tree.treePanesWithPrefix('preview-tile:')).toEqual([`preview-tile:${ids[0]}`])
  })

  it('starts a page opened for a chat off screen without showing it, and docks it on return', async () => {
    const { preview, session, tree } = await setup()
    const { registry } = await import('@/contrib/registry')
    const { $offscreenStartPanes, isTreePaneParked } = await import('@/components/pane-shell/tree/parked-panes')

    session.$selectedStoredSessionId.set('sess-front')
    preview.openPreview(browserTarget('https://bg.example'), 'sess-back')
    const pane = `preview-tile:${preview.$previewTabs.get()[0]!.id}`

    expect(registry.getArea('panes').some(entry => entry.id === pane)).toBe(true)
    expect($offscreenStartPanes.get().has(pane)).toBe(true)
    expect(tree.treePanesWithPrefix('preview-tile:')).toEqual([])

    session.$selectedStoredSessionId.set('sess-back')
    expect(tree.treePanesWithPrefix('preview-tile:')).toEqual([pane])
    expect(isTreePaneParked(pane)).toBe(false)
    expect($offscreenStartPanes.get().has(pane)).toBe(false)
  })

  it('leaves Files in front while a chat off screen opens, reopens and closes its page', async () => {
    const { model, preview, session, tree } = await setup()
    const { registry } = await import('@/contrib/registry')
    registry.register({ area: 'panes', id: 'files', data: { placement: 'right' }, render: () => null })

    session.$selectedStoredSessionId.set('sess-front')
    preview.openPreview(browserTarget('https://front.example'))
    const page = tree.treePanesWithPrefix('preview-tile:')[0]!
    tree.$layoutTree.set(
      model.split('row', [
        model.group(['workspace']),
        model.group(['files', page], { active: 'files', id: 'grp-right' })
      ])
    )
    const front = () => model.findGroup(tree.$layoutTree.get()!, 'grp-right')?.active

    preview.openPreview(browserTarget('https://bg.example'), 'sess-back', 'rt-back')
    expect(front()).toBe('files')
    preview.openPreview(browserTarget('https://bg.example/2'), 'sess-back', 'rt-back')
    expect(front()).toBe('files')
    preview.closeAgentPreview({ profile: null, runtimeId: 'rt-back', sessionId: 'sess-back' }, [])
    expect(preview.$previewTabs.get().map(tab => tab.sessionId)).toEqual(['sess-front'])
    expect(front()).toBe('files')
  })

  it('navigates a pinned page of a chat off screen without revealing it or opening the side panel', async () => {
    const { preview, session, tree } = await setup()
    const { $rightRailActiveTabId, fileBrowserSide } = await import('@/store/layout')
    const { $shellChoice } = await import('@/store/shell-variant')
    $shellChoice.set(true)

    session.$selectedStoredSessionId.set('sess-back')
    preview.openPreview(browserTarget('https://pin.example'))
    const pin = preview.$previewTabs.get()[0]!.id
    preview.setPreviewTabPinned(pin, true)
    session.$selectedStoredSessionId.set('sess-front')
    preview.openPreview(fileTarget('/work/front.ts'))
    const selected = $rightRailActiveTabId.get()
    expect(selected).not.toBe(pin)
    const revealed = preview.$previewReveal.get()
    tree.setTreeSideCollapsed(fileBrowserSide(), true)

    preview.openPreview(browserTarget('https://pin.example/next'), 'sess-back', 'rt-back')
    expect(preview.$previewTabs.get().find(tab => tab.id === pin)?.target.url).toBe('https://pin.example/next')
    expect($rightRailActiveTabId.get()).toBe(selected)
    expect(preview.$previewReveal.get()).toBe(revealed)
    expect(tree.$collapsedTreeSides.get().has(fileBrowserSide())).toBe(true)
  })

  it('starts a pinned page nobody has looked at since a restart, right where it is docked', async () => {
    const { model, preview, session, tree } = await setup()
    const { registry } = await import('@/contrib/registry')
    const { $offscreenStartPanes, isTreePaneParked } = await import('@/components/pane-shell/tree/parked-panes')
    registry.register({ area: 'panes', id: 'files', data: { placement: 'right' }, render: () => null })

    session.$selectedStoredSessionId.set('sess-back')
    preview.openPreview(browserTarget('https://pin.example'))
    const tab = preview.$previewTabs.get()[0]!
    preview.setPreviewTabPinned(tab.id, true)
    session.$selectedStoredSessionId.set('sess-front')
    const pane = `preview-tile:${tab.id}`
    tree.$layoutTree.set(
      model.split('row', [
        model.group(['workspace']),
        model.group(['files', pane], { active: 'files', id: 'grp-right' })
      ])
    )

    preview.openPreview(browserTarget('https://pin.example/next'), 'sess-back', 'rt-back')
    expect($offscreenStartPanes.get().has(pane)).toBe(true)
    expect(isTreePaneParked(pane)).toBe(false)
    expect(model.findGroup(tree.$layoutTree.get()!, 'grp-right')?.active).toBe('files')
  })

  it('navigates the Browser a chat off screen last had in front, not its newest one', async () => {
    const { preview, session } = await setup()
    const { selectRightRailTab } = await import('@/store/layout')

    session.$selectedStoredSessionId.set('sess-back')
    preview.openPreview(browserTarget('https://one.example'))
    preview.newBrowserTab()
    const [one, two] = preview.$previewTabs.get().map(tab => tab.id)
    selectRightRailTab(one!)
    session.$selectedStoredSessionId.set('sess-front')

    preview.openPreview(browserTarget('https://one.example/next'), 'sess-back', 'rt-back')
    const urlOf = (id?: string) => preview.$previewTabs.get().find(tab => tab.id === id)?.target.url
    expect([urlOf(one), urlOf(two)]).toEqual(['https://one.example/next', 'about:blank'])
  })

  it('brings a session back with its previews beside the chat, not stacked over it', async () => {
    const { model, preview, session, tree } = await setup()

    session.$selectedStoredSessionId.set('sess-1')
    preview.openPreview(browserTarget('https://a.example'))
    preview.openPreview(htmlTarget('/work/a.html'))

    session.$selectedStoredSessionId.set('sess-2')
    session.$selectedStoredSessionId.set('sess-1')

    const layout = tree.$layoutTree.get()!
    const chat = model.findGroupOfPane(layout, 'workspace')
    const previews = tree.treePanesWithPrefix('preview-tile:')

    expect(previews).toHaveLength(2)
    expect(chat?.panes).toEqual(['workspace'])
    expect(new Set(previews.map(id => model.findGroupOfPane(layout, id)?.id)).size).toBe(1)
  })

  it('retargets an open file preview tab on rename without stealing focus away from Files', async () => {
    const { model, preview, session, tree } = await setup()
    const { registry } = await import('@/contrib/registry')
    registry.register({ area: 'panes', id: 'files', data: { placement: 'right' }, render: () => null })

    session.$selectedStoredSessionId.set('sess-1')
    preview.openPreview({
      kind: 'file',
      label: 'notes.txt',
      language: 'text',
      path: '/work/notes.txt',
      previewKind: 'text',
      source: '/work/notes.txt',
      url: 'file:///work/notes.txt'
    })

    const previewPane = tree.treePanesWithPrefix('preview-tile:')[0]
    expect(previewPane).toBeTruthy()
    tree.$layoutTree.set(model.split('row', [model.group(['workspace']), model.group(['files', previewPane], { active: 'files', id: 'grp-right' })]))

    preview.retargetPreviewTabsForRename('/work/notes.txt', '/work/renamed.txt')

    const rightGroup = model.findGroup(tree.$layoutTree.get()!, 'grp-right')
    expect(rightGroup?.active).toBe('files')
    expect(preview.$previewTabs.get()[0]?.target.path).toBe('/work/renamed.txt')
    expect(preview.$previewTabs.get()[0]?.target.label).toBe('renamed.txt')
  })

  it.each(['plugin-workspace:hq', 'route-tile:/dashboard'])(
    'leaves a zone fronting %s alone when a file opens from Files in the wide redesign',
    async front => {
      const { model, preview, session, tree } = await setup()
      const { registry } = await import('@/contrib/registry')
      const { $shellChoice } = await import('@/store/shell-variant')
      $shellChoice.set(true)

      for (const id of ['files', 'review', 'terminal']) {
        registry.register({ area: 'panes', data: { placement: 'right' }, id, render: () => null })
      }

      registry.register({ area: 'panes', data: { placement: 'main' }, id: front, render: () => null })

      tree.$layoutTree.set(
        model.split('row', [
          model.group(['workspace', front], { active: 'workspace', id: 'grp-main' }),
          model.group(['files', 'review', 'terminal'], { active: 'files', id: 'grp-right' })
        ])
      )
      session.$selectedStoredSessionId.set('sess-1')
      // Work in the chat, switch its zone to the plugin or page tab, then click into Files.
      tree.$activeTreeGroup.set('grp-main')
      tree.activateTreePane('grp-main', front)
      tree.$activeTreeGroup.set('grp-right')

      preview.openPreview(fileTarget('/work/paper.pdf'))

      expect(tree.treePanesWithPrefix('preview-tile:')).toHaveLength(1)
      expect(model.findGroup(tree.$layoutTree.get()!, 'grp-main')?.active).toBe(front)
    }
  )
})
