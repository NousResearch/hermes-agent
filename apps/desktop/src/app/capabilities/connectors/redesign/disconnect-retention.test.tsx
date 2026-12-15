// @vitest-environment jsdom
import type { ConnectorRetentionResult } from '@hermes/shared'
import { JsonRpcGatewayError } from '@hermes/shared'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { queryClient } from '@/lib/query-client'

import { DisconnectRetention } from './disconnect-retention'

const retention = vi.hoisted(() => ({ read: vi.fn<() => Promise<ConnectorRetentionResult>>() }))

vi.mock('../data/rpc', () => ({ connectorRetention: () => retention.read() }))

const view = (onOpenMemory?: () => void) =>
  render(
    <MemoryRouter>
      <I18nProvider>
        <DisconnectRetention appName="Gmail" onOpenMemory={onOpenMemory} scope="work" slug="gmail" />
      </I18nProvider>
    </MemoryRouter>
  )

describe('DisconnectRetention', () => {
  afterEach(() => {
    cleanup()
    queryClient.clear()
  })

  it('counts the conversations it knows and marks memory, the provider and plugins unknown', async () => {
    retention.read.mockResolvedValue({ conversations: 3, memory_provider: 'honcho', plugins: ['recall-notes'] })
    const openMemory = vi.fn()
    view(openMemory)

    const list = await screen.findByRole('list')
    const items = within(list).getAllByRole('listitem')

    expect(items[0].textContent).toContain('3 conversations used Gmail.')
    expect(items[0].textContent).not.toContain('Unknown')
    expect(items.slice(1).map(item => item.textContent)).toEqual([
      expect.stringMatching(/^Memory \(MEMORY\.md, USER\.md\) keeps anything it learned from Gmail\..*Unknown$/),
      expect.stringMatching(/^honcho keeps what it stored on its side\..*Unknown$/),
      expect.stringMatching(/^The recall-notes plugin sees conversations.*Unknown$/)
    ])
    fireEvent.click(screen.getByRole('button', { name: 'Review memory' }))
    expect(openMemory).toHaveBeenCalledOnce()
  })

  it('says none only for a measured zero, marks an unmeasured count unknown, and stays silent against an older backend', async () => {
    retention.read.mockResolvedValue({ conversations: 0, memory_provider: null, plugins: [] })
    view()
    expect(await screen.findByText('No conversations with this agent used Gmail.')).toBeTruthy()
    expect(screen.getAllByRole('listitem')).toHaveLength(2)
    cleanup()
    queryClient.clear()

    retention.read.mockResolvedValue({ conversations: null, memory_provider: null, plugins: [] })
    view()
    const unknown = await screen.findByText(/no conversation history yet, so whether any chat used Gmail is unknown/)
    expect(unknown.closest('li')?.textContent).toMatch(/Unknown$/)
    expect(screen.queryByText('No conversations with this agent used Gmail.')).toBeNull()
    cleanup()
    queryClient.clear()

    retention.read.mockRejectedValue(new JsonRpcGatewayError('unknown method: connectors.retention', { code: -32601 }))
    view()
    await waitFor(() => expect(screen.queryByTestId('disconnect-retention')).toBeNull())
  })
})
