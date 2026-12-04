import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, expect, it } from 'vitest'

import { PORTAL_CHAT_BAR_HEIGHT } from '@/app/shell/titlebar'
import { PANE_TOGGLE_REVEAL_EVENT } from '@/components/pane-shell'
import { group } from '@/components/pane-shell/tree/model'
import { TreeGroup } from '@/components/pane-shell/tree/renderer/tree-group'
import { provideZoneHeader } from '@/components/pane-shell/tree/renderer/zone-header-provider'
import { registry } from '@/contrib/registry'
import { setInterfaceMode } from '@/store/interface-mode'
import { CHAT_SIDEBAR_PANE_ID } from '@/store/layout'
import { $shellChoice } from '@/store/shell-variant'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { $widthClass } from './breakpoints'
import { usePortalZoneHeader } from './portal-conversation-header'

// The contrib controller installs this at boot; TreeGroup alone draws only the shared strip.
beforeAll(() => provideZoneHeader(usePortalZoneHeader))

const panes = () => {
  const disposers = [
    registry.register({
      area: 'panes',
      id: 'workspace',
      title: 'My chat',
      data: { placement: 'main', newTab: () => {} },
      render: () => null
    }),
    registry.register({
      area: 'panes',
      id: 'test-tool',
      title: 'Tool',
      data: { placement: 'main' },
      render: () => null
    })
  ]

  return () => act(() => disposers.forEach(dispose => dispose()))
}

afterEach(() => {
  cleanup()
  $widthClass.set('wide')
  $shellChoice.set(null)
  setInterfaceMode('advanced')
})

function renderZone(node = group(['workspace'], { id: 'main' })) {
  stubMenuDomApis()
  stubResizeObserver()

  return render(
    <MemoryRouter>
      <TreeGroup node={node} parentAxis="column" topEdge />
    </MemoryRouter>
  )
}

const header = (container: HTMLElement) => container.querySelector<HTMLElement>('[data-panel-header]')

it('Engineer mode: the chat bar is a 48px in-flow row with the chat tab strip, no "+" button, and top-right controls', () => {
  const dispose = panes()
  $shellChoice.set(true)
  setInterfaceMode('advanced')

  try {
    const { container } = renderZone()

    expect(header(container)?.style.height).toBe(`${PORTAL_CHAT_BAR_HEIGHT}px`)
    // The lone chat tab now lives in the bar (the band pill is gone).
    expect(screen.getByRole('tab', { name: /My chat/ })).toBeTruthy()
    expect(container.querySelector('[data-slot="portal-chat-bar-tools"]')).not.toBeNull()
    expect(screen.queryByRole('button', { name: /New (session )?tab/ })).toBeNull()
  } finally {
    dispose()
  }
})

it('Simple mode: hides the 48px chat bar and keeps only the floating right-sidebar toggle', () => {
  const dispose = panes()
  $shellChoice.set(true)
  setInterfaceMode('simple')

  try {
    const { container } = renderZone()

    expect(header(container)).toBeNull()
    expect(screen.queryByRole('tab', { name: /My chat/ })).toBeNull()
    expect(container.querySelector('[data-slot="portal-chat-bar-tools"]')).toBeNull()
    expect(container.querySelector('[data-slot="portal-simple-panel-toggle"]')).not.toBeNull()
  } finally {
    dispose()
  }
})

it('Simple mode at wide widths: only the right-sidebar toggle, no nav toggle', () => {
  const dispose = panes()
  $shellChoice.set(true)
  setInterfaceMode('simple')

  try {
    const { container } = renderZone()

    expect(container.querySelector('[data-slot="portal-simple-panel-toggle"]')).not.toBeNull()
    expect(container.querySelector('[data-slot="portal-simple-nav-toggle"]')).toBeNull()
  } finally {
    dispose()
  }
})

it('Simple mode below wide: the nav toggle opens the left sheet (HADESK-318)', () => {
  const dispose = panes()
  $shellChoice.set(true)
  $widthClass.set('medium')
  setInterfaceMode('simple')
  const reveals: Array<{ id: string; mode?: string }> = []
  const onReveal = (event: Event) => reveals.push((event as CustomEvent<{ id: string; mode?: string }>).detail)
  window.addEventListener(PANE_TOGGLE_REVEAL_EVENT, onReveal)

  try {
    const { container } = renderZone()
    const nav = container.querySelector<HTMLButtonElement>('[data-slot="portal-simple-nav-toggle"]')

    expect(nav).not.toBeNull()
    expect(nav?.className).toContain('portal-simple-panel-toggle-left')
    expect(container.querySelector('[data-slot="portal-simple-panel-toggle"]')).not.toBeNull()

    fireEvent.click(nav!)
    expect(reveals).toEqual([{ id: CHAT_SIDEBAR_PANE_ID, mode: 'open' }])
  } finally {
    window.removeEventListener(PANE_TOGGLE_REVEAL_EVENT, onReveal)
    dispose()
  }
})

it('a second side-panel tab opens its own tab row in Simple mode', () => {
  const dispose = panes()
  $shellChoice.set(true)
  setInterfaceMode('simple')

  try {
    // A tool zone (not a chat column): its strip is the side panel's own tab row.
    const { container } = renderZone(group(['test-tool', 'workspace'], { id: 'tools', active: 'test-tool' }))

    expect(header(container)?.style.height).toBe(`${PORTAL_CHAT_BAR_HEIGHT}px`)
    expect(screen.getByRole('tab', { name: /Tool/ })).toBeTruthy()
  } finally {
    dispose()
  }
})

it('switches between Simple and Engineer bar controls without remounting the zone', () => {
  const dispose = panes()
  $shellChoice.set(true)

  try {
    renderZone()
    act(() => setInterfaceMode('simple'))
    expect(document.querySelector('[data-slot="portal-chat-bar-tools"]')).toBeNull()
    expect(document.querySelector('[data-slot="portal-simple-panel-toggle"]')).not.toBeNull()
    act(() => setInterfaceMode('advanced'))
    expect(document.querySelector('[data-slot="portal-chat-bar-tools"]')).not.toBeNull()
    expect(document.querySelector('[data-slot="portal-side-panel-toggle"]')).not.toBeNull()
  } finally {
    dispose()
  }
})

it('hides the tab bar in Simple mode for plugin-workspace group chat tabs and restores the 48px chat bar in Engineer mode', () => {
  const groupPaneId = 'plugin-workspace:hermes-bots:group:design-team'
  const dispose = panes()

  const disposeGroup = registry.register({
    area: 'panes',
    data: { placement: 'main' },
    id: groupPaneId,
    render: () => <div data-testid="group-room" />,
    title: 'Design Team'
  })

  $shellChoice.set(true)

  try {
    act(() => setInterfaceMode('simple'))
    const { container, rerender } = renderZone(group(['workspace', groupPaneId], { active: groupPaneId, id: 'main' }))
    expect(header(container)).toBeNull()
    expect(container.querySelector('[data-zone-tabstrip]')).toBeNull()
    expect(container.querySelector('[data-slot="portal-simple-panel-toggle"]')).not.toBeNull()

    act(() => setInterfaceMode('advanced'))
    rerender(
      <MemoryRouter>
        <TreeGroup
          node={group(['workspace', groupPaneId], { active: groupPaneId, id: 'main' })}
          parentAxis="column"
          topEdge
        />
      </MemoryRouter>
    )
    expect(header(container)?.style.height).toBe(`${PORTAL_CHAT_BAR_HEIGHT}px`)
    expect(container.querySelector('[data-zone-tabstrip]')).not.toBeNull()
  } finally {
    disposeGroup()
    dispose()
  }
})
