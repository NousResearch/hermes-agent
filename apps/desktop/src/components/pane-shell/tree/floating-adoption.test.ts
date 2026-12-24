// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// A `placement: 'floating'` pane must never enter the layout tree. Adoption is
// what turns a contribution into a track (and therefore into something that
// steals width from a zone), so this exercises the real `adoptContributedPanes`
// path via `watchContributedPanes` rather than asserting on the filter itself.

describe('floating panes stay out of the layout tree', () => {
  beforeEach(() => {
    window.localStorage.clear()
    vi.resetModules()
  })

  afterEach(() => {
    vi.resetModules()
  })

  async function setup() {
    const tree = await import('@/components/pane-shell/tree/store')
    const model = await import('@/components/pane-shell/tree/model')
    const { registry } = await import('@/contrib/registry')

    registry.register({
      id: 'workspace',
      area: 'panes',
      title: 'chat',
      data: { placement: 'main' },
      render: () => null
    })

    tree.declareDefaultTree(model.group(['workspace'], { id: 'grp-main' }))

    return { model, registry, tree }
  }

  it('does not adopt a floating pane, while still adopting a docked one', async () => {
    const { model, registry, tree } = await setup()

    registry.register({
      id: 'hud',
      area: 'panes',
      title: 'HUD',
      data: { placement: 'floating', anchor: 'top-right', width: '240px' },
      render: () => null
    })
    registry.register({
      id: 'files',
      area: 'panes',
      title: 'Files',
      data: { placement: 'right' },
      render: () => null
    })

    tree.watchContributedPanes()

    const ids = model.allPaneIds(tree.$layoutTree.get()!)

    expect(ids).not.toContain('hud')
    // Control: a normal placement DOES get adopted through the same pass, so
    // the exclusion is specific to 'floating', not a broken adoption run.
    expect(ids).toContain('files')
  })
})
