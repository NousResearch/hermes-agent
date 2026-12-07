// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { createPluginContext } from '@/contrib/plugin'

import { SettingsOwnerContext, useSettingsOwner } from '../settings/profile-scope'

import { AgentSectionPluginPages } from './settings-editor'

const disposers: (() => void)[] = []

afterEach(() => {
  cleanup()
  disposers.splice(0).forEach(dispose => dispose())
})

function OwnerProbe() {
  const owner = useSettingsOwner()

  return <p>imports into {owner?.profile ?? 'nobody'}</p>
}

function registerPage(pluginId: string, page: { id: string; section?: string; title: string }) {
  createPluginContext(pluginId, dispose => disposers.push(dispose)).registerSettingsPage({
    ...page,
    render: () => <OwnerProbe />
  })
}

it("shows a page filed under Memory & Context in an agent's settings, acting on that agent", () => {
  registerPage('chat-import', { id: 'import', section: 'memory', title: 'Chat import' })
  registerPage('weather', { id: 'main', title: 'Weather' })

  render(
    <SettingsOwnerContext.Provider value={{ connectionId: 'local', profile: 'emma' }}>
      <AgentSectionPluginPages configSection="memory" />
    </SettingsOwnerContext.Provider>
  )

  expect(screen.getByRole('heading', { name: 'Chat import' })).toBeTruthy()
  expect(screen.getByText('imports into emma')).toBeTruthy()
  expect(screen.queryByRole('heading', { name: 'Weather' })).toBeNull()
})

it('keeps a page filed under Memory & Context off the other sections', () => {
  registerPage('chat-import', { id: 'import', section: 'memory', title: 'Chat import' })

  const { container } = render(
    <SettingsOwnerContext.Provider value={{ profile: 'emma' }}>
      <AgentSectionPluginPages configSection="voice" />
    </SettingsOwnerContext.Provider>
  )

  expect(container.textContent).toBe('')
})
