import { act, cleanup, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, expect, it } from 'vitest'

import { PORTAL_CHAT_BAR_HEIGHT } from '@/app/shell/titlebar'
import { group } from '@/components/pane-shell/tree/model'
import { TreeGroup } from '@/components/pane-shell/tree/renderer/tree-group'
import { provideZoneHeader } from '@/components/pane-shell/tree/renderer/zone-header-provider'
import { registry } from '@/contrib/registry'
import { setInterfaceMode } from '@/store/interface-mode'
import { $shellChoice } from '@/store/shell-variant'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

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
    registry.register({ area: 'panes', id: 'test-tool', title: 'Tool', data: { placement: 'main' }, render: () => null })
  ]

  return () => act(() => disposers.forEach(dispose => dispose()))
}

afterEach(() => {
  cleanup()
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

it('Engineer mode: the chat bar is a 48px in-flow row with the chat tab strip, "+" button, and no band pill', () => {
  const dispose = panes()
  $shellChoice.set(true)
  setInterfaceMode('advanced')

  try {
    const { container } = renderZone()

    expect(header(container)?.style.height).toBe(`${PORTAL_CHAT_BAR_HEIGHT}px`)
    // The lone chat tab now lives in the bar (the band pill is gone).
    expect(screen.getByRole('tab', { name: /My chat/ })).toBeTruthy()
    expect(container.querySelector('[data-slot="portal-chat-bar-tools"]')).not.toBeNull()
    // Engineer mode keeps "+" beside the tabs to open another tab in the strip.
    expect(screen.getByRole('button', { name: /New (session )?tab/ })).toBeTruthy()
  } finally {
    dispose()
  }
})

it('Simple mode: keeps the 48px chat bar with tabs, "+" button, and top-right controls', () => {
  const dispose = panes()
  $shellChoice.set(true)
  setInterfaceMode('simple')

  try {
    const { container } = renderZone()

    expect(header(container)?.style.height).toBe(`${PORTAL_CHAT_BAR_HEIGHT}px`)
    expect(screen.getByRole('tab', { name: /My chat/ })).toBeTruthy()
    expect(screen.getByRole('button', { name: /New (session )?tab/ })).toBeTruthy()
    expect(container.querySelector('[data-slot="portal-chat-bar-tools"]')).not.toBeNull()
    expect(screen.getByRole('button', { name: 'Agent settings' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'View' })).toBeTruthy()
    expect(container.querySelector('[data-slot="portal-side-panel-toggle"]')).toBeNull()
  } finally {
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
    expect(document.querySelector('[data-slot="portal-chat-bar-tools"]')).not.toBeNull()
    expect(document.querySelector('[data-slot="portal-side-panel-toggle"]')).toBeNull()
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
        <TreeGroup node={group(['workspace', groupPaneId], { active: groupPaneId, id: 'main' })} parentAxis="column" topEdge />
      </MemoryRouter>
    )
    expect(header(container)?.style.height).toBe(`${PORTAL_CHAT_BAR_HEIGHT}px`)
    expect(container.querySelector('[data-zone-tabstrip]')).not.toBeNull()
  } finally {
    disposeGroup()
    dispose()
  }
})
