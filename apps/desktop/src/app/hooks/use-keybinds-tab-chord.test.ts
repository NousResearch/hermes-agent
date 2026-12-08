// @vitest-environment jsdom
import { renderHook } from '@testing-library/react'
import { createElement, type ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('@/themes/context', () => ({
  useTheme: () => ({ resolvedMode: 'dark' as const, setMode: () => undefined })
}))

vi.mock('@/app/right-sidebar/terminal/terminals', () => ({
  closeActiveTerminal: vi.fn(),
  createTerminal: vi.fn(),
  cycleTerminal: vi.fn()
}))

import { useKeybinds } from '@/app/hooks/use-keybinds'
import { cycleTerminal } from '@/app/right-sidebar/terminal/terminals'
import { group } from '@/components/pane-shell/tree/model'
import { $layoutTree } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'

const wrapper = ({ children }: { children: ReactNode }) => createElement(MemoryRouter, null, children)
const cycle = vi.mocked(cycleTerminal)

let unmountKeybinds: (() => void) | undefined

const pressTerminalCycle = (target: EventTarget, key = 'ArrowDown') => {
  const event = new KeyboardEvent('keydown', {
    bubbles: true,
    cancelable: true,
    code: key,
    ctrlKey: true,
    key,
    shiftKey: true
  })

  target.dispatchEvent(event)

  return event
}

const mountTabStrip = (orientation: 'horizontal' | 'vertical' | null) => {
  const strip = document.createElement('div')

  strip.setAttribute('role', 'tablist')

  if (orientation) {
    strip.setAttribute('aria-orientation', orientation)
  }

  const tab = document.createElement('div')

  tab.setAttribute('role', 'tab')
  tab.tabIndex = 0
  strip.append(tab)
  document.body.append(strip)
  tab.focus()

  return { strip, tab }
}

beforeAll(() => {
  registry.register({
    area: 'panes',
    data: { placement: 'bottom' },
    id: 'terminal',
    render: () => null,
    title: 'terminal'
  })
})

beforeEach(() => {
  cycle.mockClear()
  $layoutTree.set(group(['terminal'], { active: 'terminal', id: 'term' }))
  unmountKeybinds = renderHook(
    () =>
      useKeybinds({
        archiveSelectedSession: () => undefined,
        openNewSessionTab: () => undefined,
        requestGateway: <T>() => Promise.resolve(undefined as T),
        startFreshSession: () => undefined,
        toggleCommandCenter: () => undefined,
        toggleSelectedPin: () => undefined
      }),
    { wrapper }
  ).unmount
})

afterEach(() => {
  unmountKeybinds?.()
  document.body.innerHTML = ''
  $layoutTree.set(null)
})

describe('terminal cycle chords over a vertical tab rail', () => {
  it('yields Ctrl+Shift+Down to the focused vertical tab strip', () => {
    const { tab } = mountTabStrip('vertical')
    const event = pressTerminalCycle(tab)

    expect(cycle).not.toHaveBeenCalled()
    expect(event.defaultPrevented).toBe(false)
  })

  it('still cycles the terminal over a horizontal or unlabelled strip', () => {
    const horizontal = mountTabStrip('horizontal')
    const first = pressTerminalCycle(horizontal.tab)

    expect(cycle).toHaveBeenCalledWith(1)
    expect(first.defaultPrevented).toBe(true)

    cycle.mockClear()
    document.body.innerHTML = ''
    const unlabelled = mountTabStrip(null)
    pressTerminalCycle(unlabelled.tab)

    expect(cycle).toHaveBeenCalledWith(1)
  })

  it('still cycles the terminal with focus outside a tab strip', () => {
    pressTerminalCycle(document.body)

    expect(cycle).toHaveBeenCalledWith(1)
  })
})
