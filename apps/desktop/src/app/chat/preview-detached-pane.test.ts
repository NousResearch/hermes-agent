// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { BASIC_TREE, DEFAULT_TREE } from '@/app/contrib/layout-presets'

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

async function bootPortal(preset: typeof DEFAULT_TREE, hidden: readonly string[], detached: boolean) {
  const preview = await import('@/store/preview')
  const session = await import('@/store/session')
  const tree = await import('@/components/pane-shell/tree/store')
  const model = await import('@/components/pane-shell/tree/model')
  const { registry } = await import('@/contrib/registry')
  const { $shellChoice } = await import('@/store/shell-variant')
  const { setPortalDetachedPreview } = await import('@/store/portal-detached-preview')
  const devPanel = await import('@/app/redesign/developer-tool-panel')
  const panes = await import('@/store/panes')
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
  tree.hydrateContributedPanes()
  tree.watchContributedPanes()
  tree.$narrowViewport.set(false)
  $shellChoice.set(true)
  setPortalDetachedPreview(detached)
  session.$selectedStoredSessionId.set('sess-detached')
  watchPreviewTiles()

  return { devPanel, model, panes, preview, registry, tree }
}

describe('detached preview pane setting in Portal redesign', () => {
  it('opens previews in their own pane separate from Overview/Files and does not open Overview', async () => {
    const { devPanel, model, preview, registry, tree } = await bootPortal(
      DEFAULT_TREE,
      ['portal-overview', ...TOOLS],
      true
    )
    tree.setTreeSideCollapsed('right', true)
    preview.openPreview(fileTarget('/docs/spec.md'))

    const root = tree.$layoutTree.get()!
    const pane = tree.treePanesWithPrefix('preview-tile:')[0]!
    const previewGroup = model.findGroupOfPane(root, pane)!
    const overviewGroup = model.findGroupOfPane(root, 'portal-overview')!

    expect(devPanel.portalPreviewHostPane()).toBeNull()
    expect(previewGroup).toBeTruthy()
    expect(previewGroup.id).not.toBe(overviewGroup.id)
    expect(previewGroup.panes).toEqual([pane])
    expect(tree.$hiddenTreePanes.get().has('portal-overview')).toBe(true)

    // Detached preview does not inherit the shared side-panel width.
    const contrib = registry.getArea('panes').find(c => c.id === pane)
    expect((contrib?.data as { width?: string } | undefined)?.width).toBeUndefined()
  })

  it('stacks subsequent previews into the detached preview pane instead of the side panel', async () => {
    const { model, preview, tree } = await bootPortal(DEFAULT_TREE, ['portal-overview', 'review', 'terminal'], true)
    preview.openPreview(fileTarget('/docs/one.md'))
    preview.openPreview(fileTarget('/docs/two.md'))

    const root = tree.$layoutTree.get()!
    const panes = tree.treePanesWithPrefix('preview-tile:')
    expect(panes).toHaveLength(2)

    const firstGroup = model.findGroupOfPane(root, panes[0]!)!
    const secondGroup = model.findGroupOfPane(root, panes[1]!)!
    const filesGroup = model.findGroupOfPane(root, 'files')!

    expect(firstGroup.id).toBe(secondGroup.id)
    expect(firstGroup.id).not.toBe(filesGroup.id)
    expect(firstGroup.panes).toEqual(expect.arrayContaining(panes))
    expect(firstGroup.panes).not.toContain('files')
  })

  it('collapses the detached preview pane when its last tab closes without opening Overview', async () => {
    const { model, preview, tree } = await bootPortal(DEFAULT_TREE, ['portal-overview', ...TOOLS], true)
    preview.openPreview(fileTarget('/docs/spec.md'))

    const pane = tree.treePanesWithPrefix('preview-tile:')[0]!
    expect(model.findGroupOfPane(tree.$layoutTree.get()!, pane)).toBeTruthy()

    tree.closeTabPane(pane)

    const root = tree.$layoutTree.get()!
    expect(model.findGroupOfPane(root, pane)).toBeNull()
    expect(tree.$hiddenTreePanes.get().has('portal-overview')).toBe(true)
  })

  it('keeps detached preview width overrides independent from the shared side-panel width', async () => {
    const { devPanel, panes, preview, tree } = await bootPortal(DEFAULT_TREE, ['portal-overview', ...TOOLS], true)
    const stopWidth = devPanel.installDeveloperToolPanelWidth()

    try {
      devPanel.$developerToolPanelWidth.set(320)
      preview.openPreview(fileTarget('/docs/wide-report.html'))
      const pane = tree.treePanesWithPrefix('preview-tile:')[0]!

      panes.setPaneWidthOverride(pane, 640)

      expect(devPanel.$developerToolPanelWidth.get()).toBe(320)
      expect(panes.$paneStates.get()[pane]?.widthOverride).toBe(640)
    } finally {
      stopWidth()
    }
  })

  it('opens detached previews cleanly in Simple BASIC_TREE without disturbing workspace or Overview', async () => {
    const { model, preview, tree } = await bootPortal(BASIC_TREE, ['portal-overview', ...TOOLS], true)
    preview.openPreview(fileTarget('/docs/simple.md'))

    const root = tree.$layoutTree.get()!
    const pane = tree.treePanesWithPrefix('preview-tile:')[0]!
    const previewGroup = model.findGroupOfPane(root, pane)!
    const workspaceGroup = model.findGroupOfPane(root, 'workspace')!

    expect(previewGroup.id).not.toBe(workspaceGroup.id)
    expect(previewGroup.panes).toEqual([pane])
    expect(tree.$hiddenTreePanes.get().has('portal-overview')).toBe(true)
  })
})
