// @vitest-environment jsdom
/**
 * "Show terminal" off removes the terminal for real: no pane contribution, no ⌘K row, and no
 * layout slot, even when a preset or a persisted arrangement names it. Pane adoption only adopts
 * registered panes, so it can't bring it back either. A runInTerminal summon is the one
 * session-only exception, and it never outlives a restart.
 */

import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PALETTE_AREA } from '@/app/command-palette/contrib'
import type { Contribution } from '@/contrib/types'

const ENABLED_KEY = 'hermes.desktop.terminalEnabled.v1'

const terminalPane = (): Contribution => ({
  area: 'panes',
  data: { placement: 'bottom', lifecycleKeepAlive: true },
  id: 'terminal',
  render: () => null,
  title: 'terminal'
})

async function load() {
  const store = await import('@/app/right-sidebar/store')
  const model = await import('@/components/pane-shell/tree/model')
  const tree = await import('@/components/pane-shell/tree/store')
  const { registry } = await import('@/contrib/registry')
  const { bindTerminalAvailability } = await import('./availability')
  const { toggleTerminalPane } = await import('./reveal-focus')

  registry.register({
    area: 'panes',
    data: { placement: 'main', uncloseable: true },
    id: 'workspace',
    render: () => null,
    title: 'workspace'
  })

  const presetTree = () =>
    model.split('column', [
      model.group(['workspace'], { active: 'workspace', id: 'grp-main' }),
      model.group(['terminal'], { active: 'terminal', id: 'grp-terminal' })
    ])

  tree.$layoutTree.set(presetTree())

  const dispose = bindTerminalAvailability(terminalPane, atom(false))

  const paneIds = () => model.allPaneIds(tree.$layoutTree.get()!)
  const registered = () => registry.getArea('panes').some(c => c.id === 'terminal')
  const paletteRow = () => registry.getArea(PALETTE_AREA).some(c => c.id === 'view.showTerminal')

  return { ...store, ...tree, dispose, paletteRow, paneIds, presetTree, registered, toggleTerminalPane }
}

let dispose: (() => void) | undefined

beforeEach(() => {
  window.localStorage.clear()
  vi.resetModules()
})

afterEach(() => {
  dispose?.()
  dispose = undefined
})

describe('Show terminal', () => {
  it('is on by default and writes nothing for an untouched install', async () => {
    const t = await load()

    dispose = t.dispose
    expect(t.$terminalEnabled.get()).toBe(true)
    expect(t.$terminalAvailable.get()).toBe(true)
    expect(t.registered()).toBe(true)
    expect(t.paletteRow()).toBe(true)
    expect(t.paneIds()).toContain('terminal')
    expect(window.localStorage.getItem(ENABLED_KEY)).toBeNull()
  })

  it('off removes the pane, its palette row and its layout slot', async () => {
    const t = await load()

    dispose = t.dispose
    t.setTerminalEnabled(false)

    expect(t.registered()).toBe(false)
    expect(t.paletteRow()).toBe(false)
    expect(t.paneIds()).not.toContain('terminal')
    expect(t.paneIds()).toContain('workspace')
  })

  it('off keeps a preset tree that names the terminal from carving out its slot', async () => {
    const t = await load()

    dispose = t.dispose
    t.setTerminalEnabled(false)
    t.$layoutTree.set(t.presetTree())

    expect(t.paneIds()).not.toContain('terminal')
  })

  it('off is not undone by pane adoption, the takeover flag, or the toggle', async () => {
    const t = await load()

    dispose = t.dispose
    t.setTerminalEnabled(false)
    t.adoptContributedPanes()
    t.setTerminalTakeover(true)
    t.toggleTerminalPane()

    expect(t.paneIds()).not.toContain('terminal')
    expect(t.isPaneVisible('terminal')).toBe(false)
  })

  it('on again brings the pane and palette row back', async () => {
    const t = await load()

    dispose = t.dispose
    t.setTerminalEnabled(false)
    t.setTerminalEnabled(true)
    t.adoptContributedPanes()

    expect(t.registered()).toBe(true)
    expect(t.paletteRow()).toBe(true)
    expect(t.paneIds()).toContain('terminal')
  })

  it('runInTerminal summons it for the session only', async () => {
    const t = await load()

    dispose = t.dispose
    t.setTerminalEnabled(false)
    t.runInTerminal('hermes auth logout')

    expect(t.$terminalAvailable.get()).toBe(true)
    expect(t.registered()).toBe(true)
    expect(t.$terminalInjection.get()).toBe('hermes auth logout')
    expect(window.localStorage.getItem(ENABLED_KEY)).toBe('false')

    t.dispose()
    dispose = undefined
    vi.resetModules()

    const reloaded = await load()

    dispose = reloaded.dispose
    expect(reloaded.$terminalEnabled.get()).toBe(false)
    expect(reloaded.$terminalAvailable.get()).toBe(false)
    expect(reloaded.registered()).toBe(false)
  })

  it('turning the setting off again ends a summon', async () => {
    const t = await load()

    dispose = t.dispose
    t.setTerminalEnabled(false)
    t.runInTerminal('echo hi')
    t.setTerminalEnabled(false)

    expect(t.$terminalAvailable.get()).toBe(false)
    expect(t.paneIds()).not.toContain('terminal')
  })
})
