import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import type { AgentPluginActivity, AgentPluginRow } from '@/store/agent-plugins'

import { pluginMayBeUnused, PluginUnusedControl } from './plugin-activity'

const row = (state: AgentPluginActivity['state'], extra: Partial<AgentPluginRow> = {}): AgentPluginRow => ({
  activity: { components: [], last_used: null, observed_since: 0, state, window_days: 30 },
  description: '',
  name: 'weather',
  source: 'user',
  status: 'enabled',
  version: '1.0.0',
  ...extra
})

describe('plugin activity', () => {
  it('marks only an idle verdict; unknown, required and hook-active plugins are never surfaced', () => {
    expect(pluginMayBeUnused(row('idle'))).toBe(true)
    expect(pluginMayBeUnused(row('unknown'))).toBe(false)
    expect(pluginMayBeUnused(row('required'))).toBe(false)
    expect(pluginMayBeUnused(row('active'))).toBe(false)
    expect(pluginMayBeUnused(row('idle', { status: 'disabled' }))).toBe(false)
    expect(pluginMayBeUnused({ ...row('idle'), activity: undefined })).toBe(false)
  })

  it('reviews dependencies and disables only on explicit confirm', async () => {
    const onDisable = vi.fn()
    render(<PluginUnusedControl agent={row('idle', { tools: ['weather_now'] })} onDisable={onDisable} />)
    fireEvent.click(screen.getByTestId('plugin-unused-marker'))
    expect(onDisable).not.toHaveBeenCalled()
    expect((await screen.findByTestId('plugin-disable-review')).textContent).toContain('weather_now')
    fireEvent.click(screen.getByRole('button', { name: 'Turn off' }))
    expect(onDisable).toHaveBeenCalledTimes(1)
  })

  it('never says nothing depends on it when the backend did not report its tools', async () => {
    const { unmount } = render(<PluginUnusedControl agent={row('idle')} onDisable={vi.fn()} />)
    fireEvent.click(screen.getByTestId('plugin-unused-marker'))
    expect(await screen.findByTestId('plugin-disable-tools-unknown')).toBeTruthy()
    expect(screen.queryByText('No tools, servers or settings are listed for this plugin.')).toBeNull()
    unmount()

    render(<PluginUnusedControl agent={row('idle', { tools: [] })} onDisable={vi.fn()} />)
    fireEvent.click(screen.getByTestId('plugin-unused-marker'))
    expect(await screen.findByText('No tools, servers or settings are listed for this plugin.')).toBeTruthy()
    expect(screen.queryByTestId('plugin-disable-tools-unknown')).toBeNull()
  })
})
