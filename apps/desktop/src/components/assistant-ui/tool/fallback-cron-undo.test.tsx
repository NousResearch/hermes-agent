// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react'
import type { ComponentProps } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

vi.mock('@assistant-ui/react', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  useAuiState: (select: (state: unknown) => unknown) =>
    select({ message: { id: 'msg-1', status: { type: 'complete' } }, thread: { isRunning: false } })
}))

const { ToolFallback } = await import('./fallback')

const SAVED = {
  success: true,
  job_id: '0a1b2c3d4e5f',
  name: 'Call the bank',
  message: "Cron job 'Call the bank' created.",
  tell_user: 'Scheduled "Call the bank" (once, Tue Dec 08 09:00 PST). Undo: /cron remove 0a1b2c3d4e5f',
  undo: { job_id: '0a1b2c3d4e5f' }
}

function renderRow(props: Record<string, unknown>) {
  render(
    <ToolFallback
      {...({ args: { action: 'create' }, result: SAVED, toolCallId: 'call-1', ...props } as unknown as ComponentProps<
        typeof ToolFallback
      >)}
    />
  )
}

afterEach(cleanup)

describe('a cron job saved without a card, on the row Desktop paints', () => {
  it('offers Undo when the tool_call bridge ran it (display title, real name in innerToolName)', () => {
    // ConnectorExecution passes the gateway's label as toolName and the called tool as innerToolName.
    renderRow({ innerToolName: 'cronjob_manage', toolName: 'Scheduling create' })
    expect(screen.getByRole('button', { name: 'Undo' })).toBeTruthy()
  })

  it('offers Undo on a direct call and titles it like the bridged row', () => {
    renderRow({ toolName: 'cronjob_manage' })
    expect(screen.getByRole('button', { name: 'Undo' })).toBeTruthy()
    expect(screen.queryByText('Cronjob Manage')).toBeNull()
    // The cron verb (classic "Scheduling", redesign "Setting up") + the action, as the gateway labels a bridged call.
    expect(screen.getByText(/^(Scheduling|Setting up) create$/)).toBeTruthy()
  })

  it('offers nothing for a bridged call to another tool carrying the same result', () => {
    renderRow({ innerToolName: 'web_extract', toolName: 'Reading example.com' })
    expect(screen.queryByRole('button', { name: 'Undo' })).toBeNull()
  })
})
