import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { queryClient } from '@/lib/query-client'
import type { ToolsetInfo } from '@/types/hermes'

import { ActionsCollection } from './collection-page'

const row = (name: string, label: string, enabled: boolean): ToolsetInfo => ({
  configured: true,
  description: '',
  enabled,
  label,
  name,
  tools: [`${name}_tool`]
})

// What a backend that still lists them sends: the context engine and the Discord adapter's toolsets.
const BACKEND_ROWS = [
  row('web', 'Web Search', true),
  row('tts', 'Text-to-Speech', false),
  row('context_engine', 'Context Engine', false),
  row('discord', 'Discord (read/participate)', false),
  row('discord_admin', 'Discord Server Admin', false)
]

const setToolsetEnabled = vi.fn(async (name: string, enabled: boolean) => ({ enabled, name, ok: true }))

vi.mock('@/api/toolsets', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getToolsets: vi.fn(async () => BACKEND_ROWS),
  setToolsetEnabled: (name: string, enabled: boolean) => setToolsetEnabled(name, enabled)
}))
vi.mock('../settings/config-settings', () => ({ ConfigSettings: () => null }))
vi.mock('./settings-editor', () => ({ AgentToolKeys: () => null }))

afterEach(() => {
  cleanup()
  queryClient.clear()
  setToolsetEnabled.mockClear()
})

describe('Agent › Actions', () => {
  it('never lists the context engine or the Discord toolsets, and Turn all on leaves them alone', async () => {
    render(
      <QueryClientProvider client={queryClient}>
        <MemoryRouter>
          <ActionsCollection owner={{ connectionId: 'local', profile: 'default' }} />
        </MemoryRouter>
      </QueryClientProvider>
    )

    await screen.findByText('Text-to-Speech')
    expect(screen.queryByText('Context Engine')).toBeNull()
    expect(screen.queryByText(/^Discord/)).toBeNull()
    expect(screen.getAllByRole('switch')).toHaveLength(2)

    fireEvent.click(screen.getByRole('button', { name: 'Turn all on' }))

    await waitFor(() => expect(setToolsetEnabled).toHaveBeenCalled())
    expect(setToolsetEnabled.mock.calls.map(([name]) => name)).toEqual(['tts'])
  })
})
