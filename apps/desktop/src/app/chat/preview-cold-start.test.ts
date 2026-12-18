// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { BASIC_TREE, DEFAULT_TREE, FOCUS_TREE } from '@/app/contrib/layout-presets'

// Cold-start is the layout a real boot hydrates: the preset tree as written,
// pinned Overview hidden, and the tool panes resting closed. A preview opened
// here must consolidate into the ONE root-row side panel — never a lone tab,
// a second right column, or a tab inside the workspace's own column.
const fileTarget = (path: string) =>
  ({ kind: 'file', label: path.split('/').at(-1) ?? path, path, source: path, url: path }) as const

const TOOLS = ['files', 'review', 'terminal'] as const

beforeEach(() => {
  window.localStorage.clear()
  vi.resetModules()
})

afterEach(() => {
  vi.resetModules()
})

async function coldStart(preset: typeof DEFAULT_TREE, hidden: readonly string[]) {
  const preview = await import('@/store/preview')
  const session = await import('@/store/session')
  const tree = await import('@/components/pane-shell/tree/store')
  const model = await import('@/components/pane-shell/tree/model')
  const { registry } = await import('@/contrib/registry')
  const { $shellChoice } = await import('@/store/shell-variant')
  const { watchPreviewTiles } = await import('./preview-tile')

  registry.register({
    area: 'panes',
    data: { placement: 'main', uncloseable: true },
    id: 'workspace',
    render: () => null,
    title: 'workspace'
  })
  registry.register({
    area: 'panes',
    data: { dock: { pane: 'workspace', pos: 'right' }, placement: 'right', uncloseable: true },
    id: 'portal-overview',
    render: () => null,
    title: 'Overview'
  })
  for (const id of TOOLS) {
    registry.register({ area: 'panes', data: { placement: 'right' }, id, render: () => null, title: id })
  }

  tree.$layoutTree.set(preset)
  for (const id of hidden) {
    tree.setTreePaneHidden(id, true)
  }
  // Real boot: contributed panes hydrate into the declared preset (Overview
  // docks right of the chat), then live adoption watches later registrations.
  tree.hydrateContributedPanes()
  tree.watchContributedPanes()
  tree.$narrowViewport.set(false)
  $shellChoice.set(true)
  session.$selectedStoredSessionId.set('sess-cold')
  watchPreviewTiles()

  return { model, preview, tree }
}

describe('cold-start preview docking', () => {
  it('reopens a moved Browser in place and sends a new file preview to Overview', async () => {
    const { preview, tree, model } = await coldStart(DEFAULT_TREE, ['portal-overview', ...TOOLS])
    preview.openBrowserTab()
    const browser = tree.treePanesWithPrefix('preview-tile:')[0]!
    const main = model.findGroupOfPane(tree.$layoutTree.get()!, 'workspace')!
    tree.moveTreePane(browser, { groupId: main.id, pos: 'left' })
    const moved = model.findGroupOfPane(tree.$layoutTree.get()!, browser)!
    const panel = await import('../redesign/developer-tool-panel')
    panel.toggleDeveloperToolPanel()
    expect(panel.$developerToolShown.get()).toBe(false)
    expect(tree.isPaneVisible(browser)).toBe(true)

    preview.toggleBrowserTab()
    expect(model.findGroupOfPane(tree.$layoutTree.get()!, browser)?.minimized).toBe(true)
    preview.toggleBrowserTab()
    expect(tree.isPaneVisible(browser)).toBe(true)
    expect(panel.$developerToolShown.get()).toBe(false)
    const { registry } = await import('@/contrib/registry')
    const browserPane = registry.getArea('panes').find(pane => pane.id === browser)!
    ;(browserPane.data as { newTab(): void }).newTab()
    const browsers = tree.treePanesWithPrefix('preview-tile:')
    expect(browsers).toHaveLength(2)
    expect(model.findGroupOfPane(tree.$layoutTree.get()!, browser)?.panes).toEqual(browsers)

    preview.openPreview(fileTarget('/cold/next.html'))
    const file = tree.treePanesWithPrefix('preview-tile:').find(id => !browsers.includes(id))!
    const root = tree.$layoutTree.get()!
    expect(model.findGroupOfPane(root, file)?.panes).toContain('portal-overview')
    expect(model.findGroupOfPane(root, browser)?.id).toBe(moved.id)
    expect(tree.isPaneVisible(browsers[1]!)).toBe(true)
  })

  it('consolidates Engineer DEFAULT_TREE (Files closed) into one right panel with Overview', async () => {
    const { preview, tree, model } = await coldStart(DEFAULT_TREE, ['portal-overview', ...TOOLS])
    tree.setTreeSideCollapsed('right', true)
    preview.openPreview(fileTarget('/cold/default.html'))

    const root = tree.$layoutTree.get()!
    const pane = tree.treePanesWithPrefix('preview-tile:')[0]!

    expect(model.findGroupOfPane(root, pane)).toBeTruthy()
    expect(model.findGroupOfPane(root, 'portal-overview')).toBeTruthy()
    expect(tree.$hiddenTreePanes.get().has('portal-overview')).toBe(false)
    expect(tree.$collapsedTreeSides.get().has('right')).toBe(false)

    const panel = model.findGroupOfPane(root, pane)!
    expect(panel.panes).toContain('portal-overview')
    expect(panel.panes).not.toContain('workspace')
    expect(panel.id).not.toBe(model.findGroupOfPane(root, 'workspace')?.id)

    // ONE root-row side column beside the chat, not a second right split.
    expect(root.type).toBe('split')
    const row = root as Extract<typeof root, { type: 'split' }>
    const hosting = row.children.filter(child => model.allPaneIds(child).includes(pane))

    expect(hosting).toHaveLength(1)
    expect(row.children).toHaveLength(3)
    expect(row.children.at(-1)).toBe(hosting[0])
    expect(model.allPaneIds(hosting[0]!).sort()).toEqual(
      ['portal-overview', pane, 'files', 'review', 'terminal'].sort()
    )
  })

  it('keeps an open Files tab in that same Engineer panel', async () => {
    const { preview, tree, model } = await coldStart(DEFAULT_TREE, ['portal-overview', 'review', 'terminal'])
    preview.openPreview(fileTarget('/cold/default-files.html'))

    const root = tree.$layoutTree.get()!
    const pane = tree.treePanesWithPrefix('preview-tile:')[0]!
    const panel = model.findGroupOfPane(root, pane)!

    expect(panel.panes).toEqual(expect.arrayContaining(['portal-overview', 'files', pane]))
    expect(tree.$hiddenTreePanes.get().has('files')).toBe(false)
    expect(panel.panes).not.toContain('workspace')
  })

  it('opens previews beside the chat when its bottom terminal precedes the ungrouped side tools', async () => {
    const { preview, tree, model } = await coldStart(DEFAULT_TREE, ['portal-overview', 'files', 'review'])
    const workspace = model.findGroupOfPane(tree.$layoutTree.get()!, 'workspace')!
    tree.moveTreePane('terminal', { groupId: workspace.id, pos: 'bottom' })
    const band = model.findGroupOfPane(tree.$layoutTree.get()!, 'terminal')!

    preview.openPreview(fileTarget('/cold/bottom-dock.html'))

    const root = tree.$layoutTree.get()!
    const pane = tree.treePanesWithPrefix('preview-tile:')[0]!
    expect(model.findGroupOfPane(root, pane)?.panes).toContain('portal-overview')
    expect(model.findGroupOfPane(root, 'terminal')?.id).toBe(band.id)
    expect(tree.isPaneVisible('terminal')).toBe(true)
  })

  it('places a Simple BASIC_TREE preview in the root-row panel, not inside the chat column', async () => {
    const { preview, tree, model } = await coldStart(BASIC_TREE, ['portal-overview', ...TOOLS])
    preview.openPreview(fileTarget('/cold/basic.html'))

    const root = tree.$layoutTree.get()!
    const pane = tree.treePanesWithPrefix('preview-tile:')[0]!
    const panel = model.findGroupOfPane(root, pane)!
    const workspace = model.findGroupOfPane(root, 'workspace')!

    expect(panel.panes).toContain('portal-overview')
    expect(panel.panes).not.toContain('workspace')
    expect(workspace.panes).not.toContain(pane)
    expect(tree.$hiddenTreePanes.get().has('portal-overview')).toBe(false)

    expect(root.type).toBe('split')
    const row = root as Extract<typeof root, { type: 'split' }>
    const hosting = row.children.filter(child => model.allPaneIds(child).includes(pane))

    expect(hosting).toHaveLength(1)
    expect(model.allPaneIds(hosting[0]!)).not.toContain('workspace')
    expect(row.children.at(-1)).toBe(hosting[0])
  })

  it('wraps the chat in a root row when sessions is dismissed and no row holds it', async () => {
    const { preview, tree, model } = await coldStart(DEFAULT_TREE, ['portal-overview', ...TOOLS])
    tree.dismissTreePane('sessions')
    preview.openPreview(fileTarget('/cold/no-sessions.html'))

    const root = tree.$layoutTree.get()!
    const pane = tree.treePanesWithPrefix('preview-tile:')[0]!

    expect(root.type).toBe('split')
    const row = root as Extract<typeof root, { type: 'split' }>

    expect(row.orientation).toBe('row')
    expect(row.children).toHaveLength(2)
    expect(model.allPaneIds(row.children[0]!)).toContain('workspace')
    expect(model.allPaneIds(row.children[1]!)).toContain(pane)
    expect(model.findGroupOfPane(root, pane)!.panes).toContain('portal-overview')
  })

  it('never docks a FOCUS_TREE preview into the workspace chat tab group', async () => {
    const { preview, tree, model } = await coldStart(FOCUS_TREE, ['portal-overview', 'files', 'review'])
    preview.openPreview(fileTarget('/cold/focus.html'))

    const root = tree.$layoutTree.get()!
    const pane = tree.treePanesWithPrefix('preview-tile:')[0]!
    const workspace = model.findGroupOfPane(root, 'workspace')!

    expect(workspace.panes).not.toContain(pane)
    expect(workspace.panes).not.toContain('portal-overview')

    const panel = model.findGroupOfPane(root, pane)!
    expect(panel.panes).toContain('portal-overview')
    expect(panel.id).not.toBe(workspace.id)
  })
})
