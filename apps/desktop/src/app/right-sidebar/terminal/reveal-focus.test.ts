// @vitest-environment jsdom
import { renderHook } from '@testing-library/react'
import { createElement, type ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('@/themes/context', () => ({
  useTheme: () => ({ resolvedMode: 'dark' as const, setMode: () => undefined })
}))

import { PALETTE_AREA, type PaletteContribution } from '@/app/command-palette/contrib'
import { useKeybinds } from '@/app/hooks/use-keybinds'
import { $terminalCollapsedRail, $terminalTakeover, setTerminalTakeover } from '@/app/right-sidebar/store'
import { installTerminalStripFocus, terminalPaletteToggle } from '@/app/right-sidebar/terminal/reveal-focus'
import { useStatusbarItems } from '@/app/shell/hooks/use-statusbar-items'
import { group, split } from '@/components/pane-shell/tree/model'
import {
  $hiddenTreePanes,
  $layoutTree,
  bindToolPaneCollapse,
  collapseTreePane,
  isPaneVisible,
  revealTreePane,
  setPaneCollapsed
} from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { setInterfaceMode } from '@/store/interface-mode'
import { $shellChoice } from '@/store/shell-variant'

import { $activeTerminalId, $terminals } from './terminals'

// Ctrl+`, the ⌘K row, and the statusbar pill reveal the terminal. That reveal
// must make the on-screen xterm the keyboard target, and the claim has to
// survive the composer taking focus back on the next frame. Hiding must not.

const wrapper = ({ children }: { children: ReactNode }) => createElement(MemoryRouter, null, children)

let unmountKeybinds: (() => void) | undefined

// The contrib controller owns this wiring in the app, but importing it pulls
// the whole app graph (every pane, bundled plugin, HUD) into a hook: minutes of
// cold transform under the parallel ui run, which blew the 30s hook timeout in
// CI. Wire the terminal slice here through the same production functions and
// the same palette row the controller registers.
// The arrangement is scoped per shell, so a test that flips the shell seeds the scope it lands in.
function seedLayout() {
  $layoutTree.set(
    split('column', [
      group(['workspace'], { active: 'workspace', id: 'grp-main' }),
      group(['terminal'], { active: 'terminal', id: 'grp-terminal' })
    ])
  )
}

beforeAll(() => {
  registry.registerMany([
    {
      area: 'panes',
      data: { placement: 'main', uncloseable: true },
      id: 'workspace',
      render: () => null,
      title: 'workspace'
    },
    {
      area: 'panes',
      data: { placement: 'bottom', lifecycleKeepAlive: true },
      id: 'terminal',
      render: () => null,
      title: 'terminal'
    },
    terminalPaletteToggle
  ])
  seedLayout()
  bindToolPaneCollapse(
    'terminal',
    $terminalTakeover,
    () => setTerminalTakeover(false),
    () => setTerminalTakeover(true),
    $terminalCollapsedRail
  )
  installTerminalStripFocus()
})

beforeEach(() => {
  // Testing Library unmounts renderHook trees after each test, so the keybind
  // listener has to be installed again or later presses never dispatch.
  unmountKeybinds = renderHook(
    () =>
      useKeybinds({
        requestGateway: vi.fn(),
        archiveSelectedSession: () => undefined,
        openNewSessionTab: () => undefined,
        startFreshSession: () => undefined,
        toggleCommandCenter: () => undefined,
        toggleSelectedPin: () => undefined
      }),
    { wrapper }
  ).unmount
})

afterAll(() => {
  unmountKeybinds?.()
})

afterEach(() => {
  vi.unstubAllGlobals()
  document.body.replaceChildren()
  setTerminalTakeover(false)
  setPaneCollapsed('terminal', true)
})

function installRaf() {
  const frames: FrameRequestCallback[] = []
  let nextId = 1

  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
    frames.push(callback)

    return nextId++
  })
  vi.stubGlobal('cancelAnimationFrame', () => undefined)

  return () => frames.splice(0).forEach(callback => callback(0))
}

function mountTerminal(visible: boolean): HTMLTextAreaElement {
  const host = document.createElement('div')

  host.dataset.terminal = ''
  host.dataset.interactiveTerminal = ''

  if (!visible) {
    host.className = 'invisible pointer-events-none'
  }

  const textarea = document.createElement('textarea')

  textarea.className = 'xterm-helper-textarea'
  host.append(textarea)
  document.body.append(host)

  return textarea
}

// A surface that shares only the [data-terminal] marker with the PTY — the
// read-only agent mirror and the bot remote screen both look like this. It is
// a keyboard owner of its own, never the terminal pane's focus target.
function mountSharedTerminalSurface(): HTMLTextAreaElement {
  const host = document.createElement('div')

  host.dataset.terminal = ''

  const textarea = document.createElement('textarea')

  textarea.className = 'xterm-helper-textarea'
  host.append(textarea)
  document.body.append(host)

  return textarea
}

function mountComposer(): HTMLTextAreaElement {
  const composer = document.createElement('textarea')

  composer.dataset.composer = ''
  document.body.append(composer)

  return composer
}

function pressShowTerminal() {
  window.dispatchEvent(
    new KeyboardEvent('keydown', {
      bubbles: true,
      cancelable: true,
      code: 'Backquote',
      ctrlKey: true,
      key: '`'
    })
  )
}

function paletteRun() {
  const row = registry.getArea(PALETTE_AREA).find(item => item.id === 'view.showTerminal')
  const run = (row?.data as PaletteContribution | undefined)?.run

  if (!run) {
    throw new Error('palette toggle view.showTerminal is not registered')
  }

  run()
}

function statusbarSelect() {
  const { result } = renderHook(
    () =>
      useStatusbarItems({
        agentsOpen: false,
        changeSessionCwd: async () => {},
        chatOpen: true,
        commandCenterOpen: false,
        extraLeftItems: [],
        extraRightItems: [],
        freshDraftReady: false,
        gatewayState: 'ready',
        inferenceStatus: null,
        openAgents: () => undefined,
        openCommandCenterSection: () => undefined,
        requestGateway: async () => undefined as never,
        statusSnapshot: null,
        toggleCommandCenter: () => undefined
      }),
    { wrapper }
  )

  const terminal = result.current.statusbarItems.find(item => item.id === 'terminal')

  if (!terminal?.onSelect) {
    throw new Error('statusbar terminal toggle is not registered')
  }

  terminal.onSelect({ shiftKey: false })
}

function hideTerminal() {
  setTerminalTakeover(false)
  setPaneCollapsed('terminal', true)

  if (isPaneVisible('terminal')) {
    collapseTreePane('terminal')
  }
}

function showTerminalPane() {
  setTerminalTakeover(true)

  if (!isPaneVisible('terminal')) {
    revealTreePane('terminal')
  }
}

describe('terminal reveal keyboard focus', () => {
  it('takes focus from the keybind on reveal and keeps it when the composer steals it', () => {
    const frame = installRaf()

    hideTerminal()
    expect(isPaneVisible('terminal')).toBe(false)

    const hidden = mountTerminal(false)
    const visible = mountTerminal(true)
    const composer = mountComposer()

    composer.focus()
    pressShowTerminal()
    frame()

    expect(document.activeElement).toBe(visible)
    expect(document.activeElement).not.toBe(hidden)
    expect(document.activeElement).not.toBe(composer)

    composer.focus()
    expect(document.activeElement).toBe(composer)

    frame()
    expect(document.activeElement).toBe(visible)
  })

  it('returns focus to the terminal on every later reveal from the keybind', () => {
    const frame = installRaf()
    const visible = mountTerminal(true)
    const composer = mountComposer()

    hideTerminal()
    expect(isPaneVisible('terminal')).toBe(false)
    composer.focus()
    pressShowTerminal()
    frame()
    expect(document.activeElement).toBe(visible)

    showTerminalPane()
    expect(isPaneVisible('terminal')).toBe(true)
    composer.focus()
    pressShowTerminal()
    frame()
    frame()
    frame()
    expect(document.activeElement).toBe(composer)
    expect(isPaneVisible('terminal')).toBe(false)

    pressShowTerminal()
    frame()
    expect(document.activeElement).toBe(visible)
  })

  it('does not keep refocusing once the terminal already holds the keyboard', () => {
    const frame = installRaf()
    const visible = mountTerminal(true)
    const focusSpy = vi.spyOn(visible, 'focus')

    hideTerminal()
    expect(isPaneVisible('terminal')).toBe(false)
    pressShowTerminal()
    frame()
    frame()
    frame()

    expect(focusSpy).toHaveBeenCalledTimes(1)
  })

  it('takes focus from the palette toggle on reveal and re-asserts if the composer steals it', () => {
    const frame = installRaf()
    const visible = mountTerminal(true)
    const composer = mountComposer()

    hideTerminal()
    expect(isPaneVisible('terminal')).toBe(false)
    composer.focus()
    paletteRun()
    frame()

    expect(document.activeElement).toBe(visible)

    composer.focus()
    frame()
    expect(document.activeElement).toBe(visible)
  })

  it('does not move focus onto the terminal when the palette toggle hides it', () => {
    const frame = installRaf()
    const visible = mountTerminal(true)
    const composer = mountComposer()

    showTerminalPane()
    expect(isPaneVisible('terminal')).toBe(true)
    composer.focus()
    paletteRun()
    frame()
    frame()
    frame()

    expect(document.activeElement).toBe(composer)
    expect(document.activeElement).not.toBe(visible)
    expect(isPaneVisible('terminal')).toBe(false)
  })

  it('takes focus from the statusbar toggle on reveal', () => {
    const frame = installRaf()
    const visible = mountTerminal(true)
    const composer = mountComposer()

    hideTerminal()
    composer.focus()
    statusbarSelect()
    frame()

    expect(document.activeElement).toBe(visible)

    composer.focus()
    frame()
    expect(document.activeElement).toBe(visible)
  })

  // The pane-shell tab strip activates panes directly, never through
  // toggleTerminalPane: a tap on the Terminal tab while the pane is already
  // visible is a reveal the toggle paths never hear about, and the composer
  // keeps the keyboard unless the strip path claims it back.
  it('takes focus when the pane-strip Terminal tab is tapped with the pane visible', () => {
    const frame = installRaf()
    const visible = mountTerminal(true)
    const composer = mountComposer()

    showTerminalPane()
    expect(isPaneVisible('terminal')).toBe(true)
    composer.focus()

    const tab = document.createElement('button')

    tab.dataset.treeTab = 'terminal'
    document.body.append(tab)
    tab.dispatchEvent(new MouseEvent('pointerdown', { bubbles: true, cancelable: true }))
    frame()

    expect(document.activeElement).toBe(visible)

    // The composer steals the next frame; the re-assert takes it back.
    composer.focus()
    frame()
    expect(document.activeElement).toBe(visible)
  })

  it('does not move focus when another pane\u2019s strip tab is tapped', () => {
    const frame = installRaf()
    const visible = mountTerminal(true)
    const composer = mountComposer()

    showTerminalPane()
    composer.focus()

    const tab = document.createElement('button')

    tab.dataset.treeTab = 'workspace'
    document.body.append(tab)
    tab.dispatchEvent(new MouseEvent('pointerdown', { bubbles: true, cancelable: true }))
    frame()
    frame()
    frame()

    expect(document.activeElement).toBe(composer)
    expect(document.activeElement).not.toBe(visible)
  })

  it('does not pull focus onto a pane the strip tap left hidden', () => {
    const frame = installRaf()
    const visible = mountTerminal(true)
    const composer = mountComposer()

    hideTerminal()
    expect(isPaneVisible('terminal')).toBe(false)
    composer.focus()

    const tab = document.createElement('button')

    tab.dataset.treeTab = 'terminal'
    document.body.append(tab)
    tab.dispatchEvent(new MouseEvent('pointerdown', { bubbles: true, cancelable: true }))
    frame()
    frame()
    frame()

    expect(document.activeElement).toBe(composer)
    expect(document.activeElement).not.toBe(visible)
  })
})

it.each([false, true])('hides the closed terminal rail only in the redesign (%s), preserving shells on reopen', redesigned => {
  installRaf()
  setInterfaceMode('advanced')
  $shellChoice.set(redesigned)
  seedLayout()
  const terminal = { id: 'retained-shell', kind: 'user' as const, title: 'Shell', cwd: '/tmp', auto: true }
  $terminals.set([terminal])
  $activeTerminalId.set(terminal.id)

  try {
    showTerminalPane()
    paletteRun()
    expect(isPaneVisible('terminal')).toBe(false)
    expect($hiddenTreePanes.get().has('terminal')).toBe(redesigned)
    paletteRun()
    expect(isPaneVisible('terminal')).toBe(true)
    expect($hiddenTreePanes.get().has('terminal')).toBe(false)
    expect($terminals.get()).toEqual([terminal])
    expect($activeTerminalId.get()).toBe(terminal.id)
  } finally {
    $terminals.set([])
    $activeTerminalId.set(null)
    $shellChoice.set(null)
  }
})

// The terminal pane keeps its xterm mounted while panes and tabs move around it,
// so the keyboard can land on the document body with no click behind it — and
// the next keystroke then becomes a chat draft through type-to-focus. Two-way:
// the guard claims the keyboard only when nothing else owns it.
describe('terminal focus drift guard', () => {
  const tick = () => new Promise<void>(resolve => window.setTimeout(resolve, 0))
  const pointerDown = (target: Element) =>
    target.dispatchEvent(new MouseEvent('pointerdown', { bubbles: true, cancelable: true }))

  it('gives the keyboard back when it falls to the page with no click behind it', async () => {
    const frame = installRaf()
    const visible = mountTerminal(true)

    showTerminalPane()
    visible.focus()
    expect(document.activeElement).toBe(visible)

    // A remount or a pane move drops the kept terminal's focus to <body>.
    visible.blur()
    expect(document.activeElement).toBe(document.body)

    await tick()
    frame()

    expect(document.activeElement).toBe(visible)
  })

  it('leaves the keyboard alone after a click outside the terminal', async () => {
    const frame = installRaf()
    const visible = mountTerminal(true)
    const composer = mountComposer()

    showTerminalPane()
    visible.focus()

    pointerDown(composer)
    composer.focus()
    await tick()
    frame()
    frame()

    expect(document.activeElement).toBe(composer)
  })

  it('does not claim the keyboard for a pane that is not on screen', async () => {
    const frame = installRaf()
    const visible = mountTerminal(true)
    const composer = mountComposer()

    showTerminalPane()
    visible.focus()
    hideTerminal()
    composer.focus()
    await tick()
    frame()
    frame()

    expect(document.activeElement).toBe(composer)
  })

  it('takes the keyboard when the terminal surface itself is clicked', () => {
    const frame = installRaf()
    const visible = mountTerminal(true)
    const host = visible.parentElement as HTMLElement
    const composer = mountComposer()

    showTerminalPane()
    composer.focus()
    pointerDown(host)
    frame()

    expect(document.activeElement).toBe(visible)
  })

  it('leaves a control inside the terminal pane its own focus', () => {
    const frame = installRaf()
    const visible = mountTerminal(true)
    const host = visible.parentElement as HTMLElement
    const composer = mountComposer()

    showTerminalPane()
    composer.focus()

    const button = document.createElement('button')

    host.append(button)
    pointerDown(button)
    frame()
    frame()

    expect(document.activeElement).toBe(composer)
  })

  it('does not take the keyboard when a shared-marker surface is clicked', () => {
    const frame = installRaf()
    const visible = mountTerminal(true)
    const shared = mountSharedTerminalSurface()
    const composer = mountComposer()

    showTerminalPane()
    composer.focus()
    pointerDown(shared.parentElement as HTMLElement)
    frame()
    frame()

    expect(document.activeElement).toBe(composer)
    expect(document.activeElement).not.toBe(visible)
    expect(document.activeElement).not.toBe(shared)
  })

  it('does not reclaim the keyboard when focus leaves a shared-marker surface', async () => {
    const frame = installRaf()
    const visible = mountTerminal(true)
    const shared = mountSharedTerminalSurface()

    showTerminalPane()
    shared.focus()
    expect(document.activeElement).toBe(shared)

    shared.blur()
    expect(document.activeElement).toBe(document.body)

    await tick()
    frame()

    expect(document.activeElement).toBe(document.body)
    expect(document.activeElement).not.toBe(visible)
  })
})
