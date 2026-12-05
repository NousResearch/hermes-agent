/**
 * "All chats use this layout" — the layout editor's checkbox.
 *
 * The default is per SCOPE: Advanced and Simple (and the classic and redesigned
 * shells) each keep their own arrangement, so switching mode or shell is how a
 * chat came back to a different layout. With the box checked one arrangement is
 * in force everywhere: a scope switch re-applies it instead of restoring that
 * scope's own tree, and a preset picked in the editor re-pins it.
 */

import { beforeEach, expect, it, vi } from 'vitest'

import type { LayoutNode } from './model'

beforeEach(() => {
  window.localStorage.clear()
  // Pins the classic shell, whose layout keeps the keys asserted here.
  window.localStorage.setItem('hermes.desktop.agentShell.v1', 'false')
  vi.resetModules()
})

async function boot() {
  const mode = await import('@/store/interface-mode')
  const panes = await import('@/store/panes')
  const layout = await import('@/store/layout')
  const tree = await import('./store')
  const model = await import('./model')
  const lock = await import('./layout-lock')
  const { registry } = await import('@/contrib/registry')
  const presets = await import('./presets')
  const { registerLayoutPresets, DEFAULT_TREE, BASIC_TREE } = await import('@/app/contrib/layout-presets')
  const terminal = await import('@/app/right-sidebar/store')
  const { bindLayoutSides } = await import('@/app/contrib/layout-sides')

  for (const [id, placement] of [
    ['sessions', 'left'],
    ['workspace', 'main'],
    ['files', 'right'],
    ['review', 'right'],
    ['terminal', 'bottom']
  ] as const) {
    registry.register({ id, area: 'panes', data: { placement }, render: () => null })
  }

  registerLayoutPresets()
  tree.declareDefaultTree(DEFAULT_TREE, BASIC_TREE)
  tree.watchContributedPanes()
  bindLayoutSides()
  tree.bindPaneVisibility(
    'files',
    layout.$fileBrowserOpen,
    () => layout.setFileBrowserOpen(false),
    () => layout.setFileBrowserOpen(true)
  )
  tree.bindToolPaneCollapse(
    'terminal',
    terminal.$terminalTakeover,
    () => terminal.setTerminalTakeover(false),
    () => terminal.setTerminalTakeover(true),
    mode.$showsAdvancedChrome
  )

  const apply = (id: string) => {
    const preset = registry.getArea('layouts').find(p => p.id === id)!

    presets.applyLayoutPreset(id, preset.data as LayoutNode)
  }

  // The lock re-applies on a microtask (a scope restore holds its write guard
  // while it publishes), so every scope switch is followed by a drain.
  const settle = async () => {
    await Promise.resolve()
    await Promise.resolve()
  }

  lock.bindLayoutLock()
  await settle()

  return { apply, layout, lock, mode, model, registry, presets, settle, tree }
}

it('a mode switch is per scope by default, so a chat can come back to another layout', async () => {
  const { apply, mode, tree } = await boot()

  mode.setInterfaceMode('advanced')
  apply('focus')

  mode.setInterfaceMode('simple')

  // Simple kept (and restored) its own arrangement — the behaviour the checkbox changes.
  expect(tree.$activePresetId.get()).toBe('sidebar-left')
})

it('pins the arrangement on screen and keeps it through a mode switch', async () => {
  const { apply, lock, mode, settle, tree } = await boot()

  mode.setInterfaceMode('advanced')
  apply('focus')

  const pinned = structuredClone(tree.$layoutTree.get())
  expect(lock.lockLayoutToCurrent()).toBe(true)
  expect(lock.$layoutLock.get()).toMatchObject({ enabled: true, presetId: 'focus' })

  mode.setInterfaceMode('simple')
  await settle()

  expect(tree.$activePresetId.get()).toBe('focus')
  expect(tree.$layoutTree.get()).toEqual(pinned)
})

it('re-pins when another preset is picked while the box is checked', async () => {
  const { apply, lock, mode, settle, tree } = await boot()

  mode.setInterfaceMode('advanced')
  lock.lockLayoutToCurrent()
  apply('quad')

  expect(lock.$layoutLock.get()).toMatchObject({ enabled: true, presetId: 'quad' })

  mode.setInterfaceMode('simple')
  await settle()

  expect(tree.$activePresetId.get()).toBe('quad')
})

it('is still off after unlock: each scope arranges itself again', async () => {
  const { apply, lock, mode, settle, tree } = await boot()

  mode.setInterfaceMode('advanced')
  apply('focus')
  lock.lockLayoutToCurrent()

  mode.setInterfaceMode('simple')
  await settle()
  expect(tree.$activePresetId.get()).toBe('focus')

  lock.disableLayoutLock()
  expect(lock.$layoutLock.get().enabled).toBe(false)

  // Simple can be arranged on its own again without touching Advanced.
  apply('sidebar-right')
  mode.setInterfaceMode('advanced')
  await settle()

  expect(tree.$activePresetId.get()).toBe('focus')

  mode.setInterfaceMode('simple')
  await settle()
  expect(tree.$activePresetId.get()).toBe('sidebar-right')
})

it('opens the next window on the pinned arrangement', async () => {
  let app = await boot()

  app.mode.setInterfaceMode('advanced')
  app.apply('quad')
  app.lock.lockLayoutToCurrent()
  const pinned = structuredClone(app.tree.$layoutTree.get())

  vi.resetModules()
  app = await boot()

  expect(app.tree.$activePresetId.get()).toBe('quad')
  expect(app.tree.$layoutTree.get()).toEqual(pinned)
})

it('ignores a stored record it cannot use instead of taking the window down', async () => {
  window.localStorage.setItem('hermes.desktop.layoutLock.v1', '{"enabled":true,"tree":{"type":"nope"}}')

  const { lock } = await boot()

  expect(lock.$layoutLock.get()).toEqual({
    dismissed: [],
    enabled: false,
    hidden: [],
    presetId: null,
    resting: [],
    tree: null
  })
})

it('restores the pinned visibility even when the tree already matches', async () => {
  const { apply, lock, mode, tree } = await boot()

  mode.setInterfaceMode('advanced')
  apply('default')
  tree.setTreePaneHidden('files', true)
  lock.lockLayoutToCurrent()

  // A window (or a scope) that never made that choice carries the same tree and
  // preset but nothing hidden — the pin has to put the pane away again.
  tree.setTreePaneHidden('files', false)
  expect(lock.applyLockedLayout()).toBe(true)
  expect(tree.$hiddenTreePanes.get().has('files')).toBe(true)
})

it('never writes a live tile id into the pinned record', async () => {
  const { lock, model, tree } = await boot()
  const liveId = 'session-tile:stored-1'

  tree.$layoutTree.set(model.split('row', [model.group(['workspace', liveId]), model.group(['files'])]))
  tree.setTreePaneHidden(liveId, true)
  expect(lock.lockLayoutToCurrent()).toBe(true)

  const record = lock.$layoutLock.get()
  expect(model.allPaneIds(record.tree!)).not.toContain(liveId)
  expect(record.resting).not.toContain(liveId)
  expect(record.hidden).not.toContain(liveId)
})

it('follows a pin and an unlock made in another window', async () => {
  const { lock, mode, registry, settle, tree } = await boot()

  mode.setInterfaceMode('advanced')
  const quad = registry.getArea('layouts').find(preset => preset.id === 'quad')!.data as LayoutNode

  // Another window pins Quad: the key is a shared preference, so this window
  // hears the storage event and follows.
  window.localStorage.setItem(
    'hermes.desktop.layoutLock.v1',
    JSON.stringify({ dismissed: [], enabled: true, hidden: [], presetId: 'quad', resting: [], tree: quad })
  )
  window.dispatchEvent(new StorageEvent('storage', { key: 'hermes.desktop.layoutLock.v1' }))
  expect(lock.$layoutLock.get().enabled).toBe(true)

  await settle()
  expect(tree.$activePresetId.get()).toBe('quad')

  // …and its unlock reaches this window too, which then keeps what it shows.
  window.localStorage.removeItem('hermes.desktop.layoutLock.v1')
  window.dispatchEvent(new StorageEvent('storage', { key: 'hermes.desktop.layoutLock.v1' }))
  expect(lock.$layoutLock.get().enabled).toBe(false)
})
