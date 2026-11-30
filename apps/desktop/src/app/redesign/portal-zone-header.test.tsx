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

it('Default mode: no chat bar and no pinned label row — only the floating chat chrome', () => {
  const dispose = panes()
  $shellChoice.set(true)
  setInterfaceMode('simple')

  try {
    const { container } = renderZone()

    // No chat bar and no empty header strip: the conversation starts flush at the frame's top edge.
    expect(header(container)).toBeNull()
    expect(screen.queryByRole('tab', { name: /My chat/ })).toBeNull()
    expect(container.querySelector('[data-slot="portal-chat-bar-tools"]')).toBeNull()
    expect(container.querySelector('[data-slot="portal-conversation-header"]')).not.toBeNull()
    expect(container.querySelector('.portal-chat-status-pill')).toBeNull()
  } finally {
    dispose()
  }
})

it('a second side-panel tab opens its own tab row in Default mode, without a "+"', () => {
  const dispose = panes()
  $shellChoice.set(true)
  setInterfaceMode('simple')

  try {
    // A tool zone (not a chat column): its strip is the side panel's own tab row.
    const { container } = renderZone(group(['test-tool', 'workspace'], { id: 'tools', active: 'test-tool' }))

    expect(header(container)?.style.height).toBe(`${PORTAL_CHAT_BAR_HEIGHT}px`)
    expect(screen.getByRole('tab', { name: /Tool/ })).toBeTruthy()
    expect(screen.queryByRole('button', { name: /New (session )?tab/ })).toBeNull()
  } finally {
    dispose()
  }
})

it('switches the conversation chrome between modes without remounting the zone', () => {
  const dispose = panes()
  $shellChoice.set(true)

  try {
    renderZone()
    act(() => setInterfaceMode('simple'))
    expect(document.querySelector('[data-slot="portal-conversation-header"]')).not.toBeNull()
    act(() => setInterfaceMode('advanced'))
    expect(document.querySelector('[data-slot="portal-chat-bar-tools"]')).not.toBeNull()
  } finally {
    dispose()
  }
})
