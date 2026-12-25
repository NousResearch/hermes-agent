import type { ToolCallMessagePartProps } from '@assistant-ui/react'
import type { ConnectionOperationTarget } from '@hermes/shared'
import { act, cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { SessionViewProvider } from '@/app/chat/session-view'
import { resetCards, SESSION_ID, sessionView, show } from '@/components/assistant-ui/cards/connect-card-harness'
import { MESSAGE_PARTS_COMPONENTS } from '@/components/assistant-ui/thread/message-parts'
import { I18nProvider } from '@/i18n'

vi.mock('@/components/assistant-ui/tool/fallback', async original => ({
  ...(await original<object>()),
  ToolFallback: ({ toolName }: { toolName: string }) => <p>{toolName} row</p>
}))

const app = (name: string): ConnectionOperationTarget => ({
  action: 'connect',
  connect_url: `https://connect.example/${name}`,
  kind: 'connector',
  name,
  state: 'initiated'
})

function renderRow(part: ToolCallMessagePartProps) {
  const Fallback = MESSAGE_PARTS_COMPONENTS.tools.Fallback

  show({ targets: [app('gmail'), app('notion')] })

  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <SessionViewProvider value={sessionView(SESSION_ID, 'stored-1')}>
        <Fallback {...part} />
      </SessionViewProvider>
    </I18nProvider>
  )
}

function props(): ToolCallMessagePartProps {
  const args = { action: 'connect', connectors: ['gmail', 'notion'] }

  return {
    addResult: vi.fn(),
    args,
    argsText: JSON.stringify(args),
    isError: false,
    respondToApproval: vi.fn(),
    result: undefined,
    resume: vi.fn(),
    status: { type: 'running' },
    toolCallId: 'call-1',
    toolName: 'manage_connections',
    type: 'tool-call'
  }
}

afterEach(() => {
  cleanup()
  resetCards()
  vi.clearAllMocks()
})

describe('manage_connections routing outside guided onboarding', () => {
  it('renders the card on the row whose call opened it', () => {
    renderRow(props())
    expect(screen.getAllByRole('button', { name: 'Connect' })).toHaveLength(2)
    expect(screen.queryByText(/running manage connections/i)).toBeNull()

    // A row waiting on one decision carries no empty circle and no catalog type badge.
    for (const row of window.document.querySelectorAll('[data-connector-row]')) {
      expect(row.querySelector('[role="status"] svg')).toBeNull()
    }
    expect(screen.queryByText('Plugin')).toBeNull()
    expect(screen.queryByText('Skill')).toBeNull()
  })

  it('keeps the row of a finished catalog search when an install that reused its call id ends', () => {
    const args = { action: 'search', query: 'notes' }

    renderRow({ ...props(), args, argsText: JSON.stringify(args), result: { results: [] }, toolName: 'manage_catalog' })
    act(() => show({ seq: 2, settled: true, targets: [{ ...app('notes'), kind: 'plugin', state: 'connected' }] }))
    expect(screen.getByText('manage_catalog row')).toBeTruthy()
  })
})
