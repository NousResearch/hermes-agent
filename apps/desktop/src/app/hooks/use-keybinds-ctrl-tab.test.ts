// @vitest-environment jsdom
import { renderHook } from '@testing-library/react'
import { createElement, type ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('@/themes/context', () => ({
  useTheme: () => ({ resolvedMode: 'dark' as const, setMode: () => undefined })
}))

const openSession = vi.hoisted(() => vi.fn())

vi.mock('@/app/open-session', async importOriginal => ({
  ...(await importOriginal<object>()),
  openSession
}))

import { useKeybinds } from '@/app/hooks/use-keybinds'
import { findGroup, group, split } from '@/components/pane-shell/tree/model'
import { $activeTreeGroup, $hoveredTreeGroup, $layoutTree } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { $selectedStoredSessionId, $sessions } from '@/store/session'
import { $switcherOpen, closeSwitcher } from '@/store/session-switcher'
import type { SessionInfo } from '@/types/hermes'

// ⌃Tab targets the hovered zone's tab strip, else steps recent sessions. Once
// the first tap has started a session switch (Ctrl still held, HUD not yet up)
// the chord belongs to the switcher: drifting the pointer over a panel before
// the next tap used to re-target that tap to the panel's strip, cycling
// Overview → Files and stranding the switch on the first session.

const wrapper = ({ children }: { children: ReactNode }) => createElement(MemoryRouter, null, children)

let unmountKeybinds: (() => void) | undefined

function ctrlTab() {
  window.dispatchEvent(
    new KeyboardEvent('keydown', { bubbles: true, cancelable: true, code: 'Tab', ctrlKey: true, key: 'Tab' })
  )
  window.dispatchEvent(new KeyboardEvent('keyup', { bubbles: true, code: 'Tab', ctrlKey: true, key: 'Tab' }))
}

function releaseCtrl() {
  window.dispatchEvent(new KeyboardEvent('keyup', { bubbles: true, code: 'ControlLeft', key: 'Control' }))
}

const activeOf = (id: string) => findGroup($layoutTree.get()!, id)?.active

beforeAll(() => {
  const placements = { files: 'right', overview: 'right', workspace: 'main' }

  for (const [id, placement] of Object.entries(placements)) {
    registry.register({ area: 'panes', data: { placement }, id, render: () => null, title: id })
  }
})

beforeEach(() => {
  openSession.mockClear()
  $sessions.set(['A', 'B', 'C'].map(id => ({ id }) as SessionInfo))
  $selectedStoredSessionId.set('A')
  $layoutTree.set(
    split('row', [
      group(['workspace'], { active: 'workspace', id: 'main' }),
      group(['overview', 'files'], { active: 'overview', id: 'right' })
    ])
  )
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
  closeSwitcher()
  $layoutTree.set(null)
  $activeTreeGroup.set(null)
  $hoveredTreeGroup.set(null)
  $sessions.set([])
  $selectedStoredSessionId.set(null)
})

describe('⌃Tab mid session switch', () => {
  it('keeps stepping sessions when the pointer moves onto a panel between taps', () => {
    $hoveredTreeGroup.set('main')
    ctrlTab()

    expect(openSession).toHaveBeenCalledOnce()
    expect(openSession.mock.calls[0]![0]).toBe('B')

    // Ctrl still held; the pointer drifts over the right side panel.
    $hoveredTreeGroup.set('right')
    ctrlTab()

    expect(activeOf('right')).toBe('overview')
    expect($switcherOpen.get()).toBe(true)

    releaseCtrl()

    expect(openSession).toHaveBeenCalledTimes(2)
    expect(openSession.mock.calls[1]![0]).toBe('C')
    expect($switcherOpen.get()).toBe(false)
  })

  it('still targets the hovered panel on a fresh first tap', () => {
    $hoveredTreeGroup.set('right')
    ctrlTab()

    expect(activeOf('right')).toBe('files')
    expect(openSession).not.toHaveBeenCalled()
    expect($switcherOpen.get()).toBe(false)
  })
})
