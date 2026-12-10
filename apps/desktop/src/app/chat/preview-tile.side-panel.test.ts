// @vitest-environment jsdom
/**
 * The Simple "Side panel" presets gather every preview into ONE right-hand panel: a browser page,
 * an artifact or a file peek opens as a tab of the panel that holds files and review, never as a
 * new column split off the chat. Presets without a `previewHost` keep the classic behavior (the
 * first preview opens its own zone beside main), which preview-tile.test.ts pins.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('./right-rail/preview', () => ({
  PreviewTilePane: () => null
}))

vi.mock('./right-rail/preview-console-store', () => ({
  forgetPreviewConsole: () => undefined
}))

const browserTarget = (url: string) => ({ kind: 'url', label: 'Browser', source: url, url }) as const

const fileTarget = (path: string) =>
  ({ kind: 'file', label: path.split('/').at(-1) ?? path, path, source: path, url: path }) as const

beforeEach(() => {
  window.localStorage.clear()
  vi.resetModules()
})

afterEach(() => {
  vi.resetModules()
})

async function setup(presetId: string) {
  const preview = await import('@/store/preview')
  const session = await import('@/store/session')
  const tree = await import('@/components/pane-shell/tree/store')
  const model = await import('@/components/pane-shell/tree/model')
  const presets = await import('@/components/pane-shell/tree/presets')
  const { registerLayoutPresets } = await import('@/app/contrib/layout-presets')
  const { registry } = await import('@/contrib/registry')
  const { $shellChoice } = await import('@/store/shell-variant')
  const { watchPreviewTiles } = await import('./preview-tile')

  $shellChoice.set(false)

  for (const [id, placement] of [
    ['workspace', 'main'],
    ['sessions', 'left'],
    ['terminal', 'bottom'],
    ['files', 'right'],
    ['review', 'right']
  ] as const) {
    registry.register({ area: 'panes', data: { placement }, id, render: () => null, title: id })
  }

  registerLayoutPresets()
  tree.declareDefaultTree(model.group(['workspace'], { active: 'workspace', id: 'grp-main' }))
  tree.watchContributedPanes()
  watchPreviewTiles()
  session.$selectedStoredSessionId.set('sess-1')

  const layout = registry.getArea(presets.LAYOUTS_AREA).find(entry => entry.id === presetId)

  presets.applyLayoutPreset(presetId, layout!.data as Parameters<typeof presets.applyLayoutPreset>[1])

  const groupOf = (paneId: string) => model.findGroupOfPane(tree.$layoutTree.get()!, paneId)

  return { groupOf, model, preview, presets, tree }
}

describe('Side panel presets', () => {
  it('are on the Simple shelf, as a mirrored pair, with the tooling resting', async () => {
    const { presets } = await setup('side-panel-right')

    expect(presets.layoutPresetTier('side-panel-right')).toBe('simple')
    expect(presets.layoutPresetTier('side-panel-left')).toBe('simple')
    expect([...presets.layoutPresetResting('side-panel-right')].sort()).toEqual(['files', 'review', 'terminal'])
  })

  it('opens a browser page as a tab of the side panel and shows it', async () => {
    const { groupOf, preview, tree } = await setup('side-panel-right')

    preview.openPreview(browserTarget('https://example.com/'))

    const pane = tree.treePanesWithPrefix('preview-tile:')[0]!

    expect(groupOf(pane)?.id).toBe('grp-side-panel')
    expect(groupOf(pane)?.panes).toEqual(expect.arrayContaining(['files', 'review', pane]))
    expect(tree.isPaneVisible(pane)).toBe(true)
  })

  it('stacks every later preview into the same panel', async () => {
    const { groupOf, preview, tree } = await setup('side-panel-left')

    preview.openPreview(fileTarget('/work/a.ts'))
    preview.openPreview({ kind: 'artifact', label: 'Chart', source: 'artifact-1', url: 'artifact-1' })
    preview.openPreview(browserTarget('https://example.com/'))

    const panes = tree.treePanesWithPrefix('preview-tile:')

    expect(panes).toHaveLength(3)
    expect(new Set(panes.map(pane => groupOf(pane)?.id))).toEqual(new Set(['grp-side-panel']))
  })

  it('leaves Sidebar left alone: its first preview still opens its own zone', async () => {
    const { groupOf, preview, tree } = await setup('sidebar-left')

    preview.openPreview(browserTarget('https://example.com/'))

    const pane = tree.treePanesWithPrefix('preview-tile:')[0]!

    expect(groupOf(pane)?.panes).toEqual([pane])
  })
})
